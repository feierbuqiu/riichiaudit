"""Answer the two consistency tests with a reading model.

    python -m riichiaudit.consistency.answer --limit 200               the first problems of each test, about a minute
    python -m riichiaudit.consistency.answer --out DIR [--device cuda]    all of them, as in consistency/answers/

The weights are those of our reading model (``weights/our_reader.safetensors``) unless ``--weights`` names another file.
Every problem is answered twice, once for each version, and each version in its own tile names.  The answers are
compared with the stored ones (``consistency/answers/reader_*.npz``), which were computed on a graphics card.

``--out`` writes them twice: as ``reader_*.npz``, like the stored ones, and as ``suit.jsonl`` and ``riichi.jsonl``, the
format in which ``riichiaudit.consistency.score`` takes the answers of any model.
"""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np

from riichiaudit.benchmark import at_least_one, refuse_published
from riichiaudit.consistency.score import DATA_DIR, load, write_answers
from riichiaudit.reader import view
from riichiaudit.reader.live import WEIGHTS, Reader

ROOM = view.ROOMS["throne"]  # the stored answers were computed with this room input
STORED = {"suit": "reader_suit_swap.npz", "riichi": "reader_riichi_swap.npz"}


def answer(reader: Reader, problems: list[dict], batch: int = 256) -> np.ndarray:
    """[problems, 2 versions, 3 opponents, 34 tile kinds]: the danger values of the model."""
    views = [view.look(p[events], p["seat"], ROOM) for p in problems for events in ("events", "events_swapped")]
    out = [reader.ask(view.pack(views[a:a + batch]))[0] for a in range(0, len(views), batch)]
    return np.concatenate(out).reshape(len(problems), 2, 3, 34)


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--weights", type=Path, default=WEIGHTS)
    parser.add_argument("--data", type=Path, default=DATA_DIR)
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--batch", type=int, default=256)
    parser.add_argument("--limit", type=at_least_one, help="answer only the first problems of each test")
    parser.add_argument("--out", type=Path, help="folder for the answer files")
    args = parser.parse_args(argv)
    if args.out and args.limit:
        parser.error("--limit answers only a part of the problems and cannot be combined with --out")
    refuse_published(parser, args.out, DATA_DIR)
    reader = Reader(args.weights, args.device)
    for name, file in STORED.items():
        problems = load(name, args.data)[:args.limit]
        danger = answer(reader, problems, args.batch)
        with np.load(args.data / "answers" / file) as z:
            gap = np.abs(danger - z["danger"][:len(danger)])
        print(f"{name}: {len(danger)} problems answered; difference from the stored answers: largest {gap.max():.4f}, "
              f"mean {gap.mean():.6f}")
        if args.out:
            args.out.mkdir(parents=True, exist_ok=True)
            np.savez_compressed(args.out / file, id=np.array([p["id"] for p in problems]),
                                danger=danger.astype(np.float32))
            write_answers(args.out / f"{name}.jsonl", problems, danger)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
