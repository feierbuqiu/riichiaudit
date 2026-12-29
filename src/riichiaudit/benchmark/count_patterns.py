"""Answer the public benchmark with the wait-pattern counting model, which contains no neural network.

    python -m riichiaudit.benchmark.count_patterns                        compares with the stored answers
    python -m riichiaudit.benchmark.count_patterns --combinations-only    the same with every multiplier one
    python -m riichiaudit.benchmark.count_patterns --out FILE             writes the answers

For an opponent who is tenpai, the model gives each of the 113 wait patterns a weight made of the number of ways it can
still be held and of multipliers for what the players discarded and claimed (``riichiaudit.benchmark.wait_patterns``;
the parameters are ``counting_model/parameters.json``).  The number given for a tile is its share of the weight, that
is, how likely it is to be a waiting tile if the opponent is tenpai.  The model does not estimate whether a player with
claimed tiles is tenpai, nor whether the hand has a yaku, and its parameters for claimed tiles were fitted on opponents
with at least seven discards.

Opponents in riichi and opponents with claimed tiles are answered by the model.  Every other opponent keeps the numbers
of the rule table (``riichiaudit.benchmark.rule_table``); tiles already safe against an opponent get 0.  Only the
questions, the parameters and NumPy are needed.  With ``--combinations-only`` every multiplier is one, so the share of a
tile is its share of the combinations that can still make each pattern; this is the lowest layer of the model.
"""

from __future__ import annotations

import argparse
import itertools
from pathlib import Path

import numpy as np

from riichiaudit.benchmark import DATA_DIR, at_least_one, questions, refuse_published
from riichiaudit.benchmark import wait_patterns as B
from riichiaudit.benchmark.score import load_answers, load_key
from riichiaudit.reader import view

ROOM = view.ROOMS["throne"]  # the room number of the encoding; the counting model does not use it


def model_shares(positions: dict, at: np.ndarray, opponent: np.ndarray, kind: str, book: B.Book,
                 chunk: int = 6000) -> np.ndarray:
    """[len(at), 34]: the shares of the counting model for opponent ``opponent[i]`` (0 right, 1 across, 2 left) at
    position ``at[i]``; all of one ``kind`` ("riichi" or "open"), with the parameters ``book`` of that kind."""
    out = np.zeros((len(at), 34))
    for a in range(0, len(at), chunk):
        here = {name: array[at[a:a + chunk]] for name, array in positions.items()}
        out[a:a + chunk] = book.share(*B.features(here, opponent[a:a + chunk], kind))
    return out


def answer(data: Path = DATA_DIR, parameters: Path = B.PARAMETERS, limit: int | None = None, batch: int = 4096,
           combinations_only: bool = False):
    """(q, kind, p[rows, 3]) for the rows of the benchmark; with ``limit`` only the rows of the first questions."""
    key = load_key(data)
    q, kind, p = load_answers(data / "answers" / "rule_table.npz", key)
    q, kind, p = q.astype(np.int64), kind.astype(np.int64), np.array(p, np.float64)
    if np.any(np.diff(q) < 0):
        raise ValueError("the rows of the benchmark are expected in the order of the questions")
    total = len(key["day"]) if limit is None else min(limit, len(key["day"]))
    books = {name: B.Book.published(name, parameters) for name in ("riichi", "open")}
    if combinations_only:
        books = {name: book.combinations_only() for name, book in books.items()}
    first_row = np.searchsorted(q, np.arange(total + 1))
    items = questions(data, total)
    start = 0
    while start < total:
        some = list(itertools.islice(items, batch))
        if not some:
            raise ValueError(f"questions.jsonl.gz ends after {start} questions; the answer key has {total}")
        if [x["i"] for x in some] != list(range(start, start + len(some))):
            raise ValueError("questions out of order")
        positions = view.pack([view.look(x["ev"], x["seat"], ROOM) for x in some])
        ids = slice(start, start + len(some))
        if not all(np.array_equal(positions[name], key[name][ids]) for name in ("ost", "gen")):
            raise ValueError("the positions do not agree with the answer key")
        rows = slice(first_row[start], first_row[start + len(some)])
        local, tile = q[rows] - start, kind[rows]
        state = positions["ost"].astype(np.int64)
        masks = {"riichi": state & 1 == 1, "open": (state & 1 == 0) & (state >> 1 > 0)}
        for name, mask in masks.items():
            at, opponent = np.nonzero(mask)
            if not len(at):
                continue
            share = model_shares(positions, at, opponent, name, books[name])
            pair = np.full(mask.shape, -1)
            pair[at, opponent] = np.arange(len(at))
            for r in range(3):
                i = pair[local, r]
                mine = i >= 0
                block = p[rows, r]  # a view of this column of the rows of the batch
                block[mine] = share[i[mine], tile[mine]]
        start += len(some)
    p = p[:first_row[total]]
    q, kind = q[:first_row[total]], kind[:first_row[total]]
    safe = (key["gen"][q, kind][:, None] >> np.arange(3)) & 1 == 1
    p[safe] = 0
    return q, kind, p.astype(np.float32)


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--data", type=Path, default=DATA_DIR, help="folder of the benchmark")
    parser.add_argument("--parameters", type=Path, default=B.PARAMETERS)
    parser.add_argument("--combinations-only", action="store_true", help="every multiplier one")
    parser.add_argument("--out", type=Path, help="write the answers (question, tile held, three numbers)")
    parser.add_argument("--limit", type=at_least_one, help="answer only the first questions")
    args = parser.parse_args(argv)
    if args.out and args.limit:
        parser.error("--limit answers only a part of the questions and cannot be combined with --out")
    refuse_published(parser, args.out)
    name = "combinations_only.npz" if args.combinations_only else "counting_model.npz"
    q, kind, p = answer(args.data, args.parameters, args.limit, combinations_only=args.combinations_only)
    print(f"{len(np.unique(q))} questions, {len(q)} tiles answered")
    stored = args.data / "answers" / name
    if stored.exists():
        with np.load(stored) as z:
            gap = np.abs(z["p"][:len(p)] - p).max()
        print(f"largest difference from the stored answers: {gap:.2g}")
    if args.out:
        args.out.parent.mkdir(parents=True, exist_ok=True)
        np.savez_compressed(args.out, q=q.astype(np.int32), kind=kind.astype(np.int8), p=p)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
