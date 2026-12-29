"""Answer the public benchmark with a reading model.

    python -m riichiaudit.benchmark.answer --limit 2000                           the first questions, about a minute
    python -m riichiaudit.benchmark.answer --out mine.npz [--device cuda]         all of them
    python -m riichiaudit.benchmark.score --answers mine.npz

The weights are those of our reading model (``weights/our_reader.safetensors``) unless ``--weights`` names another file.
The answers are compared with the published ones.  Those were computed in half precision on a graphics card; answers on
a processor differ from them by up to about 0.002.
"""

from __future__ import annotations

import argparse
import itertools
from pathlib import Path

import numpy as np

from riichiaudit.benchmark import DATA_DIR, at_least_one, questions, refuse_published
from riichiaudit.reader import view
from riichiaudit.reader.live import WEIGHTS, Reader

ROOM = view.ROOMS["throne"]          # the benchmark was encoded with this room input


def answer(reader: Reader, data: Path, limit: int | None = None, batch: int = 1024) -> np.ndarray:
    """Deal-in probabilities [questions, 3 opponents, 34 tiles]."""
    out = []
    items = questions(data, limit)
    while True:
        some = list(itertools.islice(items, batch))
        if not some:
            break
        views = view.pack([view.look(x["ev"], x["seat"], ROOM) for x in some])
        out.append(reader.ask(views, per=batch)[0])
    return np.concatenate(out)


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--weights", type=Path, default=WEIGHTS)
    parser.add_argument("--data", type=Path, default=DATA_DIR)
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--batch", type=int, default=256)
    parser.add_argument("--limit", type=at_least_one, help="answer only the first questions")
    parser.add_argument("--out", type=Path, help="answer file for riichiaudit.benchmark.score --answers")
    args = parser.parse_args(argv)
    if args.out and args.limit:
        parser.error("--limit answers only a part of the questions and cannot be combined with --out")
    refuse_published(parser, args.out)
    r = answer(Reader(args.weights, args.device), args.data, args.limit, args.batch)
    stored = args.data / "answers" / "our_reader.npz"
    if not stored.exists():  # a set of questions of your own
        print(f"{len(r)} questions answered")
        if args.out:
            args.out.parent.mkdir(parents=True, exist_ok=True)
            np.savez_compressed(args.out, p=r.astype(np.float32))
        return 0
    with np.load(stored) as z:
        q, kind, published = z["q"], z["kind"], z["p"]
    here = q < len(r)
    mine = r[q[here], :, kind[here]]
    gap = np.abs(mine - published[here])
    print(f"{len(r)} questions answered; difference from the stored answers of our reading model: "
          f"largest {gap.max():.4f}, mean {gap.mean():.6f}")
    if args.out:
        args.out.parent.mkdir(parents=True, exist_ok=True)
        np.savez_compressed(args.out, q=q, kind=kind, p=mine.astype(np.float32))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
