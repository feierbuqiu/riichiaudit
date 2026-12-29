"""Read a finished game position: what each tile would do and whether each opponent is tenpai.

    from riichiaudit.reader import view
    from riichiaudit.reader.live import Reader

    v = view.look(events, seat)                 # mjai events of one hand, others' tiles written "?"
    reader = Reader()                           # our reading model on the processor; Reader(path, "cuda") for others
    ron, wait, tenpai = reader.ask(view.pack([v]))   # [N, 3, 34], [N, 3, 34], [N, 3]

The model is meant for reviewing games that are over; the weights' licence does not allow using it on a game in
progress, except by the host of the game (``LICENSE-WEIGHTS``).
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import torch

from riichiaudit.reader import feed as F
from riichiaudit.reader.net import ReaderNet
from riichiaudit.reader.weights import load_reader_weights

# our reading model, shipped with a clone of the repository
WEIGHTS = Path(__file__).resolve().parents[3] / "weights" / "our_reader.safetensors"


def from_packed(q):
    """q: tok [N, L, 3], ntok, hand, vis, gen, ost, ond, misc, scores as tensors (view.pack).  Returns (x, questions)
    for the network: one hand per question, the player in seat 0.  "What others discarded since this opponent last
    changed their hand" is worked out here from the public events."""
    q = {k: v.long() for k, v in q.items()}
    n = q["ntok"]
    dev = n.device
    L = max(int(n.max()), 1)
    tok = q["tok"][:, :L]
    ix = torch.arange(L, device=dev)[None]
    live = ix < n[:, None]
    a = torch.where(live[..., None], tok, 0)
    s, k, t = a[..., 0] & 3, torch.where(live, a[..., 0] >> 2, 9), a[..., 1]
    src = torch.where((k > 0) & live, a[..., 2] >> 2 & 3, 0)
    f = a[..., 2] & ~12
    m = q["misc"]
    N = len(n)
    still = torch.zeros(N, 34, dtype=torch.long, device=dev)
    k34 = F.RED.to(dev)[t]
    for r in range(1, 4):
        last = torch.where(live & (s == r) & ((k > 0) | (f & 1 == 0)), ix, -1).max(1).values
        use = live & (s != r) & ((k == 0) | (k == 5)) & (ix > last[:, None])
        hit = torch.zeros(N, 34, dtype=torch.long, device=dev).scatter_reduce_(1, k34, use.long(), "amax")
        still |= hit << (r - 1)
    m = m.clone()
    m[:, 4:6] = m[:, 4:6].clamp(max=15)          # honba and riichi sticks: the training data stops at 15
    x = dict(s=s, k=k, t=t, f=f, src=src, live=live, K_dealer=m[:, 6], K_scores=q["scores"], K_rw=m[:, 2],
             K_rn=m[:, 3], K_honba=m[:, 4], K_kyotaku=m[:, 5], K_dind=m[:, 8], K_room=m[:, 9])
    return x, dict(te=n, hand=q["hand"], vis=q["vis"], gen=q["gen"], still=still, ost=q["ost"], ond=q["ond"], misc=m,
                   scores=q["scores"], dora=F.dora_of(m[:, 8]))


class Reader:
    def __init__(self, path=WEIGHTS, dev="cpu"):
        args, state = load_reader_weights(path, dev)
        self.dev = torch.device(dev)
        self.net = ReaderNet(**args).to(dev).eval()
        self.net.load_state_dict(state)

    @torch.no_grad()
    def ask(self, q, per=1024):
        """q: view.pack(...).  Returns deal-in probabilities [N, 3, 34], wait-membership [N, 3, 34] and tenpai [N, 3],
        in opponent order (next player, across, previous player)."""
        if not len(q["ntok"]):
            return np.zeros((0, 3, 34), np.float32), np.zeros((0, 3, 34), np.float32), np.zeros((0, 3), np.float32)
        keys = ("tok", "ntok", "hand", "vis", "gen", "ost", "ond", "misc", "scores")
        q = {k: torch.from_numpy(np.ascontiguousarray(v)).to(self.dev) for k, v in q.items() if k in keys}
        out = []
        for i in range(0, len(q["ntok"]), per):
            x, z = from_packed({k: v[i:i + per] for k, v in q.items()})
            with torch.autocast(self.dev.type, dtype=torch.float16, enabled=self.dev.type == "cuda"):
                p = self.net(x, z, len(z["te"]), 1, seats=(0,))
            out.append([torch.sigmoid(p[c].float()).cpu().numpy() for c in ("r", "w", "t")])
        return tuple(np.concatenate(v) for v in zip(*out))
