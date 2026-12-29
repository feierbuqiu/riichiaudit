"""The network of our reading model.

Two stages:
  * memory: the public events of one hand (kyoku) are read once, in order; each event only sees the events before it.
    Seats are named by wind (the dealer is 0).
  * looking: at one moment of one player, 34 tile tokens and three opponent tokens attend to each other; every layer
    also looks back into the memory up to that moment, with each event marked by who did it relative to the player.

Outputs: for every tile and every opponent, how likely it deals in (``r``) and how likely it is among their waits
(``w``); for every opponent, how likely they are tenpai (``t``).  Two more outputs are only used in training: how many
of each tile an opponent holds (``n``) and how far they are from tenpai (``s``).

Anything the player cannot see enters ``loss_fn`` only, never ``forward``.
"""

from __future__ import annotations

import math

import torch
import torch.nn.functional as F
from torch import nn

LMAX = 112
RED = (4, 13, 22)


class Unit(torch.autograd.Function):
    """Scale the last dimension to length 1, then multiply by ``s`` (one number per head, shape [heads, 1, 1]).

    Large arrays stay in half precision while the sums are accumulated in full precision.  The backward pass is written
    by hand and stores only the product, which attention has to keep anyway, so it costs no extra time or memory.
    Vectors shorter than 0.05 are not enlarged further (half precision could not hold them), and then the length takes
    no part in the gradient.  The tests compare it with autograd.
    """

    @staticmethod
    def forward(ctx, x, s):
        with torch.autocast(x.device.type, enabled=False):
            n = torch.linalg.vector_norm(x if x.is_cuda else x.float(), dim=-1, keepdim=True).float()
        c = s / n.clamp(min=0.05)
        y = x * c.to(x.dtype)
        ctx.save_for_backward(y, c, s, n >= 0.05)
        return y

    @staticmethod
    def backward(ctx, g):
        y, c, s, long = ctx.saved_tensors
        a = (y * g).sum(-1, keepdim=True, dtype=torch.float32) / s
        # u = y / s is the unit vector; the gradient for the vector is c * (g - u (u . g)), for the factor sum(u . g)
        grad_x = torch.addcmul(g * c.to(g.dtype), y, (c * a / s * long).to(g.dtype), value=-1)
        return grad_x, a.sum((0, 2, 3)).view_as(s)


class Attn(nn.Module):
    """Multi-head attention.  With ``cos=1`` queries and keys are scaled to unit length and multiplied by a learned
    factor per head of at most 100 (as in Swin Transformer V2); without it the scores keep growing and training of the
    large model diverged.  ``cos=0`` is ordinary scaled dot-product attention."""

    def __init__(self, d, h, drop, cos=0):
        super().__init__()
        self.h, self.p, self.cos = h, drop, cos
        self.q = nn.Linear(d, d)
        self.kv = nn.Linear(d, 2 * d)
        self.o = nn.Linear(d, d)
        if cos:
            self.s = nn.Parameter(torch.full((h,), math.log(10.0)))

    def forward(self, x, mem=None, mask=None, causal=False):
        B, N, D = x.shape
        mem = x if mem is None else mem
        q = self.q(x).view(B, N, self.h, -1).transpose(1, 2)
        k, v = self.kv(mem).view(B, mem.shape[1], 2, self.h, -1).permute(2, 0, 3, 1, 4)
        if self.cos:
            # scaled_dot_product_attention divides by sqrt(D / h) itself, so that factor is multiplied in first
            factor = (self.s.clamp(max=math.log(100.0)).exp() * math.sqrt(D / self.h)).view(-1, 1, 1)
            q = Unit.apply(q, factor)
            k = Unit.apply(k, torch.ones_like(self.s).view(-1, 1, 1))
        y = F.scaled_dot_product_attention(q, k, v, attn_mask=mask, is_causal=causal,
                                           dropout_p=self.p if self.training else 0.0)
        return self.o(y.transpose(1, 2).reshape(B, N, D))


class Block(nn.Module):
    def __init__(self, d, h, ff, drop, cross=False, cos=0):
        super().__init__()
        self.n1 = nn.LayerNorm(d)
        self.a = Attn(d, h, drop, cos)
        self.n2 = nn.LayerNorm(d)
        self.f = nn.Sequential(nn.Linear(d, ff), nn.GELU(), nn.Dropout(drop), nn.Linear(ff, d))
        self.dr = nn.Dropout(drop)
        self.cross = cross
        if cross:
            self.n3 = nn.LayerNorm(d)
            self.c = Attn(d, h, drop, cos)

    def ff(self, x):
        """The same function as ``self.f``; only the precision of the last layer differs.  The values grow during
        training, in the layers over the events to several thousand, and half precision holds at most 65504.  These
        layers therefore use full precision here; the layers with cross-attention scale by 1/8, multiply in half
        precision and scale back in full precision."""
        h = self.f[2](self.f[1](self.f[0](self.n2(x))))
        k = self.f[3]
        if self.cross:
            return F.linear(h / 8, k.weight, k.bias / 8).float() * 8
        with torch.autocast(h.device.type, enabled=False):
            return F.linear(h.float(), k.weight, k.bias)

    def forward(self, x, causal=False):
        x = x + self.dr(self.a(self.n1(x), causal=causal))
        return x + self.dr(self.ff(x))

    def look(self, x, mem, mask, G, M):
        """x: [G*M, 37, d]; mem: [G, L, d].  A group G is one hand seen by one player; its M moments share one
        memory."""
        GM, C, D = x.shape
        x = x + self.dr(self.a(self.n1(x)))
        y = self.n3(x).view(G, M * C, D)
        x = x + self.dr(self.c(y, mem, mask)).view(GM, C, D)
        return x + self.dr(self.ff(x))


class ReaderNet(nn.Module):
    def __init__(self, d=256, enc=6, dec=4, h=8, ff=1024, drop=0.1, cos=0):
        super().__init__()
        self.args = dict(d=d, enc=enc, dec=dec, h=h, ff=ff, drop=drop, **(dict(cos=cos) if cos else {}))

        def embed(n):
            return nn.Embedding(n, d)

        # the memory: the events seen, encoded
        self.e_who = embed(4)
        self.e_kind = embed(7)
        self.e_tile = embed(37)
        self.e_src = embed(4)
        self.e_chi = embed(4)
        self.e_called = embed(2)
        self.e_flag = embed(4)
        self.e_pos = embed(LMAX + 1)
        self.e_ord = embed(41)
        self.b_rw = embed(4)
        self.b_rn = embed(4)
        self.b_honba = embed(16)
        self.b_kyo = embed(16)
        self.b_dora = embed(37)
        self.b_room = embed(2)
        self.b_num = nn.Sequential(nn.Linear(4, d), nn.GELU(), nn.Linear(d, d))
        self.enc = nn.ModuleList(Block(d, h, ff, drop, cos=cos) for _ in range(enc))
        self.ne = nn.LayerNorm(d)
        self.m_rel = embed(5)
        # the queries, one for each of the 34 tile kinds, which read the memory
        self.t_id = embed(34)
        self.t_own = embed(5)
        self.t_vis = embed(5)
        self.t_flag = nn.Linear(9, d)
        self.g_drawn = embed(37)
        self.g_rw = embed(4)
        self.g_rn = embed(4)
        self.g_honba = embed(16)
        self.g_kyo = embed(16)
        self.g_dealer = embed(4)
        self.g_wall = embed(71)
        self.g_dora = embed(37)
        self.g_room = embed(2)
        self.g_nm = embed(5)
        self.g_num = nn.Sequential(nn.Linear(7, d), nn.GELU(), nn.Linear(d, d))
        self.c_opp = embed(3)
        self.c_ri = embed(2)
        self.c_open = embed(5)
        self.c_nd = embed(41)
        self.dec = nn.ModuleList(Block(d, h, ff, drop, True, cos) for _ in range(dec))
        self.nd = nn.LayerNorm(d)
        self.head = nn.Linear(d, 15)
        self.bt = nn.Linear(d, 64)
        self.bc = nn.Linear(d, 5 * 64)
        self.head_t = nn.Linear(d, 1)
        self.head_s = nn.Linear(d, 8)

    def memory(self, x):
        """Public events -> memory [B, L+1, d].  x is one batch from feed.Store.load (or live.from_packed); slot 0
        is the state at the start of the hand and slot i+1 has read up to event i."""
        s, k, t, f, src = (x[c].long() for c in ("s", "k", "t", "f", "src"))
        live = x["live"].bool()
        B, L = s.shape
        dl = x["K_dealer"][:, None]
        w = (s - dl) % 4
        k6 = torch.where(live, k, 6)
        meld = (k6 > 0) & (k6 < 6)
        isd = k6 == 0
        one = F.one_hot(w, 4) * isd[..., None]
        ordn = (one.cumsum(1) * F.one_hot(w, 4)).sum(-1).clamp(max=40)
        e = (self.e_who(w) + self.e_kind(k6) + self.e_tile(t) + self.e_called(f >> 6 & 1)
             + (self.e_src((src - dl) % 4) + self.e_chi(f >> 4 & 3)) * meld[..., None]
             + self.e_pos.weight[None, 1:L + 1] + self.e_ord(ordn) + self.e_flag(f & 3) * isd[..., None])
        sc = x["K_scores"].gather(1, (dl + torch.arange(4, device=dl.device)) % 4).float() / 250 - 1
        b = (self.b_rw(x["K_rw"]) + self.b_rn(x["K_rn"]) + self.b_honba(x["K_honba"]) + self.b_kyo(x["K_kyotaku"])
             + self.b_dora(x["K_dind"]) + self.b_room(x["K_room"]) + self.b_num(sc) + self.e_pos.weight[0])
        y = torch.cat([b[:, None], e], 1)
        for layer in self.enc:
            y = layer(y, causal=True)
        return self.ne(y)

    def forward(self, x, q, G, M, seats=(0, 1, 2, 3)):
        """q holds the questions made by feed.make, ordered as [G, M] and flattened.  G = hands x viewers: group g is
        hand g // n seen by seats[g % n], with n = len(seats)."""
        mem = self.memory(x)
        B, L1, D = mem.shape
        s = x["s"].long()
        o = torch.tensor(seats, device=s.device)
        first = torch.full((B, len(seats), 1), 4, device=s.device)
        rel = torch.cat([first, (s[:, None] - o[None, :, None]) % 4], 2)
        mem = (mem[:, None] + self.m_rel(rel)).view(G, L1, D)
        te = q["te"]
        # te is the event the player is about to make; the memory slots 0..te are visible to them
        mask = (torch.arange(L1, device=s.device)[None] <= te[:, None]).view(G, M, 1, L1)
        mask = mask.expand(G, M, 37, L1).reshape(G, 1, M * 37, L1)
        misc = q["misc"]
        # 255 (no draw, the discard after a chi or pon) is read as 36, the red five of bamboo.  The published weights
        # were trained in this way, so that the two cases share their input.
        drew = misc[:, 0].clamp(max=36)
        g = (self.g_drawn(drew) + self.g_rw(misc[:, 2]) + self.g_rn(misc[:, 3]) + self.g_honba(misc[:, 4])
             + self.g_kyo(misc[:, 5]) + self.g_dealer(misc[:, 6]) + self.g_wall(misc[:, 7].clamp(0, 70))
             + self.g_dora(misc[:, 8]) + self.g_room(misc[:, 9]) + self.g_nm(misc[:, 10].clamp(max=4))
             + self.g_num(torch.cat([q["scores"].float() / 250 - 1,
                                     torch.stack([misc[:, 1] >> i & 1 for i in range(3)], 1).float()], 1)))
        ost = q["ost"]
        c = (g[:, None] + self.c_opp.weight[None] + self.c_ri(ost & 1) + self.c_open((ost >> 1).clamp(max=4))
             + self.c_nd(q["ond"].clamp(max=40)))
        dr = torch.where(drew >= 34, (drew - 34) * 9 + 4, drew)
        ar = torch.arange(34, device=s.device)[None]
        gen, own, vis = q["gen"], q["hand"].clamp(0, 4), q["vis"].clamp(0, 4)
        fl = torch.stack([(ar == dr[:, None]).float(), (ar == q["dora"][:, None]).float(), (gen & 1).float(),
                          (gen >> 1 & 1).float(), (gen >> 2 & 1).float(), (vis - own).float() / 4,
                          *((q["still"] >> i & 1).float() for i in range(3))], -1)
        t = self.t_id.weight[None] + self.t_own(own) + self.t_vis(vis) + self.t_flag(fl)
        y = torch.cat([c, t], 1)
        for layer in self.dec:
            y = layer.look(y, mem, mask, G, M)
        y = self.nd(y)
        c, t = y[:, :3], y[:, 3:]
        lin = self.head(t).view(-1, 34, 5, 3).permute(0, 3, 2, 1)
        bil = torch.einsum("bkd,brjd->brjk", self.bt(t), self.bc(c).view(-1, 3, 5, 64)) / 8
        z = lin + bil
        return dict(r=z[:, :, 0], w=z[:, :, 1], n=z[:, :, 2:], t=self.head_t(c).squeeze(-1), s=self.head_s(c))


def bits34(m):
    return (m[..., None] >> torch.arange(34, device=m.device) & 1).float()


def loss_fn(p, q, ok, aux=(0.03, 0.2)):
    """ok: [N] which questions count (padding and moments without a discard do not).  The main term is deal-in
    + 0.5 * waits + tenpai; added are the number of each tile held and the distance from tenpai."""
    n = ok.sum().clamp(min=1)

    def mean(v):
        return (v * ok).sum() / n

    b = F.binary_cross_entropy_with_logits
    r = mean(b(p["r"].float(), bits34(q["R"]), reduction="none").sum((1, 2)))
    w = mean(b(p["w"].float(), bits34(q["W"]), reduction="none").sum((1, 2)))
    t = mean(b(p["t"].float(), q["T"].float(), reduction="none").sum(1))
    hv = torch.stack([(q["hers"] >= i).float() for i in (1, 2, 3)], 2)
    h = mean(b(p["n"].float(), hv, reduction="none").sum((1, 2, 3)))
    s = mean(F.cross_entropy(p["s"].float().reshape(-1, 8), q["sh"].clamp(0, 7).reshape(-1),
                             reduction="none").view(-1, 3).sum(1))
    return r + .5 * w + t + aux[0] * h + aux[1] * s, torch.stack([r, w, t, h, s]).detach()
