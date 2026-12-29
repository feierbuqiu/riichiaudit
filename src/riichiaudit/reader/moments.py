"""Which moments of the packed games are asked.

Training: in every hand of a batch, moments are drawn for each of the four players among their own discards (also
the discard after a claim and the last one), with weight 1 when somebody else is in riichi or has claimed a tile and
0.35 otherwise.  The choice depends on public facts only, so it does not change the share of any answer.  Validation
and test: moments of the selection games drawn with equal chance, once, and kept in a file, so that different models
answer the same questions.
"""

from __future__ import annotations

import hashlib
import zipfile
from pathlib import Path

import numpy as np
import torch

from riichiaudit.reader import feed as F


def roles(packs: Path):
    """(role, room, name) per game number; role 0 training, 1 selection, 2 test."""
    with np.load(Path(packs) / "games.npz") as z:
        return z["role"], z["room"], z["names"]


def contents(packs: Path) -> str:
    """A digest of the packed games.  The files keep a checksum of every array, so that no array needs to be read."""
    digest = hashlib.sha256()
    for path in (Path(packs) / "games.npz", *sorted(Path(packs).glob("part-*.npz"))):
        with zipfile.ZipFile(path) as z:
            digest.update(repr((path.name, [(m.filename, m.CRC, m.file_size) for m in z.infolist()])).encode())
    return digest.hexdigest()


def fraction(packs: Path, frac: float) -> np.ndarray:
    """The training games of a smaller run: the same ones for the same fraction (a fixed number per game below it)."""
    role = roles(packs)[0]
    return (np.random.default_rng(20261221).random(len(role)) < frac) & (role == 0)


def choose(x: dict, per_player: int, gen: torch.Generator, quiet: float = 0.35):
    """Training: event numbers [hands, 4, per_player] and which of them count, from a batch of ``Store.load``."""
    s, k = x["s"].long(), x["k"].long()
    n, length = s.shape
    dev = s.device
    ix = torch.arange(length, device=dev)
    eligible = x["live"].bool() & (k == 0)
    four = torch.arange(4, device=dev)
    opened = ((s[..., None] == four) & ((k >= 1) & (k <= 3))[..., None]).cumsum(1) > 0
    riichi = x["K_decl"][:, None] < ix[None, :, None]
    contested = ((opened | riichi) & (s[..., None] != four)).any(-1)
    u = torch.rand((n, length), device=dev, generator=gen).clamp(1e-9, 1)
    key = torch.log(u) / torch.where(contested, 1.0, quiet)
    own = eligible[:, None] & (s[:, None] == four[None, :, None]) & (ix <= x["K_decl"][:, :, None])
    key = torch.where(own, key[:, None], -torch.inf)
    value, t = key.topk(min(per_player, length), -1)
    return t, torch.isfinite(value)


def draw(store: F.Store, packs: Path, n: int, seed: int) -> dict:
    """``n`` moments of the hands in ``store``, each with the same chance.  After its own riichi a player has no choice,
    so those moments are left out."""
    _, _, names = roles(packs)
    te = np.arange(len(store.kyoku)) - store.K["e0"][store.kyoku]
    m = np.flatnonzero(store.moment & (store.E["wall"] > 0) & (te <= store.K["decl"][store.kyoku, store.E["s"]]))
    m = np.sort(np.random.default_rng(seed).choice(m, min(n, len(m)), replace=False))
    q = store.kyoku[m]
    g = store.K["gid"][q]
    half = np.array([hashlib.sha256(b"reading-model|half|" + str(names[i]).encode()).digest()[0] & 1
                     for i in np.unique(g)])[np.unique(g, return_inverse=True)[1]]
    return {"gid": g, "kidx": store.K["kidx"][q], "seat": store.E["s"][m],
            "te": (m - store.K["e0"][q]).astype(np.int16), "half": half.astype(np.int8),
            "all_moments": int(store.moment.sum())}


def validation_set(packs: Path, run: Path, n: int = 240000, seed: int = 20261225) -> dict:
    """Moments of the selection games, drawn once and kept in ``run/validation.npz``.  Games are split by a hash into
    two halves: the first picks the training step (and fits a calibration), the second is scored once.  The file belongs
    to these packed games, this number of moments and this seed; with others it is refused."""
    path = Path(run) / "validation.npz"
    made_for = f"{contents(packs)} {n} {seed}"
    if not path.exists():
        store = F.Store(packs, keep=roles(packs)[0] == 1)
        np.savez(path, **draw(store, packs, n, seed), made_for=made_for)
    with np.load(path) as z:
        if "made_for" not in z.files or str(z["made_for"]) != made_for:
            raise ValueError(f"{path} was drawn from other games or with other settings; use another --run folder")
        return {k: z[k] for k in z.files if k != "made_for"}


def grid(store: F.Store, questions: dict, per: int = 96):
    """The questions in batches: (hand numbers, event numbers [hands, 4, m], which count, question number of each)."""
    kid = {(int(g), int(k)): i for i, (g, k) in enumerate(zip(store.K["gid"], store.K["kidx"]))}
    q = np.array([kid[int(g), int(k)] for g, k in zip(questions["gid"], questions["kidx"])])
    o = np.argsort(q * 4 + questions["seat"], kind="stable")
    q, seat, te = q[o], questions["seat"][o], questions["te"][o]
    u, inv = np.unique(q, return_inverse=True)
    order = np.argsort(store.K["ne"][u], kind="stable")
    rank = np.empty(len(u), int)
    rank[order] = np.arange(len(u))
    gk = inv * 4 + seat
    first = np.r_[True, gk[1:] != gk[:-1]]
    pos = np.arange(len(gk)) - np.maximum.accumulate(np.where(first, np.arange(len(gk)), 0))
    by = np.argsort(rank[inv], kind="stable")
    cut = np.searchsorted(rank[inv][by], np.arange(0, len(u) + per, per))
    for i, a in enumerate(range(0, len(u), per)):
        p = by[cut[i]:cut[i + 1]]
        b = order[a:a + per]
        loc = rank[inv[p]] - a
        m = int(pos[p].max()) + 1
        t = np.zeros((len(b), 4, m), np.int64)
        ok = np.zeros_like(t, bool)
        back = np.full_like(t, -1)
        t[loc, seat[p], pos[p]] = te[p]
        ok[loc, seat[p], pos[p]] = True
        back[loc, seat[p], pos[p]] = o[p]
        yield u[b], t, ok, back
