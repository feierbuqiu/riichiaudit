"""The network input, computed on the fly from packed events.

A batch of hands (kyoku) is loaded from the pack files written by ``riichiaudit.reader.pack``; what each player can
see at each moment and what the opponents really hold are then computed on the device.

A "moment" is when a player has drawn and not yet discarded; it is named by the event the player makes next (the
discard), and the player sees only the public events before it.
"""

from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
import torch

RED = torch.arange(37)
RED[34:] = torch.tensor([4, 13, 22])
SHIFT = torch.tensor([3 * (k % 9) if k < 27 else 3 * (k - 27) for k in range(34)])
WORD = torch.tensor([k // 9 if k < 27 else 3 for k in range(34)])
BYTE = ("s", "k", "t", "f", "src", "pre", "inn", "red", "sh", "nm", "no", "wall")


class Store:
    """Some pack files read into memory.

    keep: a boolean array over game numbers choosing games.  cache: the chosen data is also saved under this name in
    ``cache_dir`` and read from there next time.  The arrays are sized first and filled by several threads, so the whole
    of a large collection is never held twice.
    """

    def __init__(self, directory, pieces=None, keep=None, limit=None, cache=None, threads=6, cache_dir=None):
        directory = Path(directory)
        cache_dir = Path(cache_dir) if cache_dir else directory.parent / "cache"
        hold = cache_dir / ("%s.npz" % cache) if cache else None
        if hold is not None and hold.exists():
            with np.load(hold) as z:
                self.K, self.E, self.W = ({c[2:]: z[c] for c in z.files if c[0] == h} for h in "KEW")
        else:
            if pieces is None:
                files = sorted(directory.glob("part-*.npz"))
            else:
                files = [directory / ("part-%04d.npz" % p) for p in pieces]
            files = files[:limit] if limit else files
            if not files:
                raise FileNotFoundError(f"no pack files (part-*.npz) in {directory}")
            pool = ThreadPoolExecutor(threads)

            def count(f):
                with np.load(f) as z:
                    gid, ne, ten = z["K_gid"], z["K_ne"].astype(np.int64), z["E_sh"] == 0
                    m = np.ones(len(gid), bool) if keep is None else keep[gid]
                    q = np.repeat(np.arange(len(gid)), ne)
                    kinds = {c: (z[c].dtype, z[c].shape[1:]) for c in (z.files if f == files[0] else ())}
                    return m, ne[m], np.bincount(q[ten], minlength=len(gid))[m], kinds

            got = list(pool.map(count, files))
            kind = got[0][3]
            size = {"K": np.r_[0, np.cumsum([g[0].sum() for g in got])],
                    "E": np.r_[0, np.cumsum([g[1].sum() for g in got])],
                    "W": np.r_[0, np.cumsum([g[2].sum() for g in got])]}
            space = {c: np.empty((int(size[c[0]][-1]),) + sh, dt) for c, (dt, sh) in kind.items()
                     if c not in ("K_e0", "K_t0")}

            def fill(i):
                m = got[i][0]
                if not m.any():
                    return
                with np.load(files[i]) as z:
                    me = np.repeat(m, z["K_ne"].astype(np.int64))
                    pick = {"K": m, "E": me, "W": me[z["E_sh"] == 0]}
                    for c, v in space.items():
                        v[size[c[0]][i]:size[c[0]][i + 1]] = z[c][pick[c[0]]]

            list(pool.map(fill, range(len(files))))
            self.K, self.E, self.W = ({c[2:]: v for c, v in space.items() if c[0] == h} for h in "KEW")

            def starts(v):
                return np.r_[0, np.cumsum(v)[:-1]].astype(np.int64)

            self.K["e0"] = starts(np.concatenate([g[1] for g in got]))
            self.K["t0"] = starts(np.concatenate([g[2] for g in got]))
            if hold is not None:
                hold.parent.mkdir(exist_ok=True)
                tmp = hold.with_name(hold.stem + ".tmp.npz")
                np.savez(tmp, **{h + "_" + c: v for h, d in zip("KEW", (self.K, self.E, self.W))
                                 for c, v in d.items()})
                tmp.replace(hold)
        self.n = len(self.K["gid"])
        self.moment = (self.E["k"] == 0) & (self.E["pre"] <= 1)
        self.kyoku = np.repeat(np.arange(self.n, dtype=np.int32), self.K["ne"].astype(np.int64))

    def load(self, b):
        """A batch of hands (numbers ``b``), padded to the same length, as numpy arrays."""
        ne = self.K["ne"][b].astype(np.int64)
        L = int(ne.max())
        e0 = self.K["e0"][b]
        ix = np.minimum(e0[:, None] + np.arange(L), len(self.kyoku) - 1)
        live = np.arange(L) < ne[:, None]
        out = {"live": live}
        for c in BYTE:
            out[c] = np.where(live, self.E[c][ix], 0 if c != "sh" else 9)
        out["k"] = np.where(live, out["k"], 9)
        out["hand4"] = np.where(live[..., None], self.E["hand"][ix], 0).astype(np.int64)
        ten = live & (out["sh"] == 0)
        rank = np.cumsum(ten, 1) - 1
        tix = np.minimum(self.K["t0"][b][:, None] + np.maximum(rank, 0), max(len(self.W["w"]) - 1, 0))
        for c in ("w", "y"):       # a collection without any tenpai hand has no waits at all
            out[c] = np.where(ten, self.W[c][tix], 0).astype(np.int64) if len(self.W[c]) else np.zeros((len(b), L), int)
        for c in ("rw", "rn", "dealer", "honba", "kyotaku", "dind", "room", "scores", "decl", "d_hand", "d_w", "d_y",
                  "d_sh"):
            out["K_" + c] = self.K[c][b].astype(np.int64)
        return out


def unpack(h):
    """[..., 4] 32-bit words -> [..., 34] tile counts."""
    return h[..., WORD.to(h.device)] >> SHIFT.to(h.device) & 7


def mask34(x):
    return torch.stack([x >> k & 1 for k in range(34)], -1)


def swap(x, p):
    """Exchange man, pin and sou within each hand (used in training).  p: [B, 3], suit i becomes suit p[:, i].
    The rules treat the three suits alike (all green excepted); what is seen and what is true change together."""
    y = dict(x)
    B, dev = len(p), p.device
    tab = torch.arange(256, device=dev).repeat(B, 1)
    n = torch.arange(27, device=dev)
    tab[:, :27] = p[:, n // 9] * 9 + n % 9
    tab[:, 34:37] = 34 + p

    def mapped(v):
        return tab.gather(1, v.long().reshape(B, -1)).view(v.shape).to(v.dtype)

    for c in ("t", "inn", "K_dind"):
        y[c] = mapped(x[c])
    for c in ("hand4", "K_d_hand"):
        order = torch.cat([p, torch.full((B, 1), 3, device=dev)], 1)[:, None].expand(x[c].shape)
        y[c] = torch.empty_like(x[c]).scatter_(2, order, x[c])
    for c in ("w", "y", "K_d_w", "K_d_y"):
        y[c] = (x[c] >> 27 << 27) + sum((x[c] >> 9 * i & 511) << 9 * p[:, i:i + 1] for i in range(3))
    r = x["red"].long()
    y["red"] = sum((r >> i & 1) << p[:, i:i + 1] for i in range(3)).to(x["red"].dtype)
    return y


def dora_of(ind):
    """The dora kind shown by an indicator (37 tile codes)."""
    ind = RED.to(ind.device)[ind]
    return torch.where(ind < 27, ind // 9 * 9 + (ind % 9 + 1) % 9,
                       torch.where(ind < 31, 27 + (ind - 26) % 4, 31 + (ind - 30) % 3))


def make(x, bi, te, relative_events=True):
    """Questions for the moments (hand bi, event te) of a batch ``x`` from Store.load, already on the device.  Event te
    is the discard the player is about to make.  With ``relative_events`` the events are also written the way ``live``
    takes them (seats relative to the player, padded with 255)."""
    dev = x["s"].device
    red = RED.to(dev)
    s, k, t, f = (x[c].long() for c in ("s", "k", "t", "f"))
    B, L = s.shape
    k34 = red[t]
    one = torch.zeros(B, L, 34, dtype=torch.int16, device=dev)
    d = k == 0

    def add(m, tile, v):
        one.scatter_add_(2, tile.clamp(0, 33)[..., None], (m * v)[..., None].to(torch.int16))

    add(d & (f & 64 == 0), k34, 1)
    base = k34 - (f >> 4 & 3)
    for i in range(3):
        add(k == 1, base + i, 1)
    add(k == 2, k34, 3)
    add((k == 3) | (k == 4), k34, 4)
    add(k == 5, k34, 1)

    def before(v):
        return torch.cat([torch.zeros_like(v[:, :1]), v.cumsum(1).to(v.dtype)], 1)

    vis = before(one)
    who = torch.zeros(B, L, 4, 34, dtype=torch.int16, device=dev)
    flat = (s * 34 + k34)[..., None]
    river = who.view(B, L, -1).scatter(2, flat, d[..., None].to(torch.int16))
    past = torch.zeros_like(river).scatter(2, flat, ((k == 0) | (k == 5))[..., None].to(torch.int16))
    river, past = before(river).view(B, L + 1, 4, 34), before(past).view(B, L + 1, 4, 34)
    idx = torch.arange(L, device=dev)
    seats = torch.arange(4, device=dev)
    own = torch.where(d[..., None] & (s[..., None] == seats), idx[None, :, None], -1)
    # last[b, t, seat]: the event of this seat's last discard before event t
    last = torch.cat([torch.full((B, 1, 4), -1, device=dev), own.cummax(1).values], 1)
    changed = (d & (f & 1 == 0)) | ((k >= 1) & (k <= 5))
    turn = torch.where((changed[..., None]) & (s[..., None] == seats), idx[None, :, None], -1)
    # moved[b, t, seat]: the event of this seat's last change of hand (a hand discard, chi, pon or kan)
    moved = torch.cat([torch.full((B, 1, 4), -1, device=dev), turn.cummax(1).values], 1)
    o = s[bi, te]
    opp = (o[:, None] + torch.arange(1, 4, device=dev)) % 4
    b3 = bi[:, None].expand(-1, 3)
    t3 = te[:, None].expand(-1, 3)
    li = last[b3, t3, opp]
    decl = x["K_decl"][b3, opp]
    ri = decl < t3
    lo = torch.where(ri, decl, li)
    passed = past[bi, te][:, None].sum(2) - past[b3, lo + 1].sum(2) - (past[b3, t3, opp] - past[b3, lo + 1, opp])
    gen = (river[b3, t3, opp] > 0) | (passed > 0)          # their own discards, or what others discarded since
    hc = moved[b3, t3, opp]
    # discarded by others since this seat last changed their hand and not claimed
    still = (past[bi, te][:, None].sum(2) - past[b3, hc + 1].sum(2)
             - (past[b3, t3, opp] - past[b3, hc + 1, opp])) > 0
    none = li < 0
    lj = li.clamp(min=0)
    W = torch.where(none, x["K_d_w"][b3, opp], x["w"][b3, lj])
    Y = torch.where(none, x["K_d_y"][b3, opp], x["y"][b3, lj])
    wall = x["wall"][bi, te].long()
    Y = torch.where(ri | (wall[:, None] <= 0), W, Y)
    sh = torch.where(none, x["K_d_sh"][b3, opp], x["sh"][b3, lj].long())
    wb = mask34(W).bool()
    fur = (wb & gen).any(-1)
    hers = torch.where(none[..., None], unpack(x["K_d_hand"][b3, opp]), unpack(x["hand4"][b3, lj]))
    mine = unpack(x["hand4"][bi, te])
    cut = t[bi, te]
    hand = mine.scatter_add(1, red[cut][:, None], torch.ones_like(cut)[:, None])
    rb = x["red"][bi, te].long() | torch.where(cut >= 34, 1 << (cut - 34).clamp(min=0), 0)
    dind = x["K_dind"][bi]
    see = vis[bi, te].long() + hand
    see.scatter_add_(1, red[dind][:, None], torch.ones_like(dind)[:, None])
    bits3 = torch.tensor([1, 2, 4], device=dev)
    out = dict(
        obs=o, opp=opp, bi=bi, te=te, ntok=te, hand=hand, vis=see,
        gen=(gen.long() * bits3[None, :, None]).sum(1), still=(still.long() * bits3[None, :, None]).sum(1),
        ost=ri.long() | (torch.where(none, 0, x["no"][b3, lj].long()).clamp(max=4) << 1),
        ond=river[b3, t3, opp].sum(-1).long().clamp(max=40),
        scores=x["K_scores"][bi[:, None], (o[:, None] + torch.arange(4, device=dev)) % 4], dora=dora_of(dind),
        misc=torch.stack([x["inn"][bi, te].long(), rb, x["K_rw"][bi], x["K_rn"][bi], x["K_honba"][bi],
                          x["K_kyotaku"][bi], (x["K_dealer"][bi] - o) % 4, wall, dind, x["K_room"][bi],
                          x["nm"][bi, te].long(), torch.zeros_like(o)], 1),
        T=(sh == 0).long(), W=W, R=torch.where(fur, 0, Y), sh=sh, hers=hers, genb=gen)
    if relative_events:
        n = int(te.max()) if len(te) else 0
        n = max(n, 1)

        def rel(v):
            return (v - o[:, None]) % 4

        ss, kk, tt, ff, src = (v[bi, :n] for v in (s, k, t, f, x["src"].long()))
        tok = torch.stack([rel(ss) + 4 * kk, tt, ff | torch.where(kk > 0, rel(src) << 2, 0)], -1)
        out["tok"] = torch.where((idx[None, :n] < te[:, None])[..., None], tok, 255)
    return out
