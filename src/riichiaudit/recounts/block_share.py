"""How much of what our reading model reads does the wait-pattern counting model reach?

    python -m riichiaudit.recounts.block_share --kind riichi \\
        --jade positions_jade.npz rows_jade.npz --throne positions_throne.npz rows_throne.npz

The score of a reading is the information it gives about which tiles are waited for, in bits per row.  The level that
only avoids safe tiles counts as 0 and our reading model as 100, and the two rooms have equal weight.  The shares of
the counting model are turned into probabilities by a logistic curve fitted on the games that are not scored; the
other readings are given as calibrated log odds and are not fitted again.  Every probability is kept between 0.0001
and 0.95 before it is scored, as in Figure 6 of the tile-reading paper.  Reported versions of the wait-pattern
counting model (see ``riichiaudit.benchmark.wait_patterns``):

* combinations only (every multiplier one);
* the full wait-pattern counting model;
* the full wait-pattern counting model told one more number, how dangerous this opponent is overall (column
  ``overall``);
* the full model with its evidence switched off.  The remaining parameters were fitted together with the evidence and
  do not stand on their own, so this is not the "base frequencies" of Section 4.1 of the paper (64% against a riichi,
  22% against an open hand), whose parameters were fitted again without any evidence.

Files (``.npz``), one pair per room:

* positions: ``tok, misc, vis, gen, hand`` of ``riichiaudit.reader.view.pack``, one row per position;
* rows, one per position, opponent and tile that is not certain to be safe: ``moment`` (row of the positions),
  ``opponent`` (0 right, 1 across, 2 left), ``tile`` (0-33), ``wait`` (0/1), ``score_half`` (True: scored, False:
  used to fit the curve), ``base`` (log odds of the level that only avoids safe tiles), ``top`` (log odds of our
  reading model), optionally ``overall``, any ``extra_<name>`` columns (log odds of other readings, reported as they
  are) and ``game`` (a number for each game; with it every share comes with its 99% interval).

The multipliers are the published parameters (``counting_model/parameters.json``) unless ``--book`` names an
``.npz`` file (``riichiaudit.benchmark.wait_patterns.Book``).  In the paper, "open" opponents here are those with claimed tiles
and at least seven discards.
"""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np

from riichiaudit.benchmark import wait_patterns as B
from riichiaudit.recounts import common as C

CHUNK = 6000


def sigmoid(z):
    return 1 / (1 + np.exp(-z))


def fit(x: np.ndarray, y: np.ndarray, start: list[float], steps: int) -> np.ndarray:
    """Logistic regression by Newton's method with limited steps."""
    b = np.array(start, float)
    for _ in range(steps):
        p = sigmoid(x @ b)
        h = (x * (p * (1 - p))[:, None]).T @ x + 1e-9 * np.eye(len(b))
        b += np.clip(np.linalg.solve(h, x.T @ (y - p)), -2, 2)
    return b


def bits(z, y):
    p = np.clip(sigmoid(z), 1e-4, .95)
    return -(y * np.log2(p) + (1 - y) * np.log2(1 - p))


def block_logs(positions: dict, rows: dict, books: dict, kind: str) -> dict:
    """log of the wait-pattern share of each row's tile, for every book."""
    pairs, pair = np.unique(rows["moment"].astype(np.int64) * 3 + rows["opponent"], return_inverse=True)
    tile = rows["tile"].astype(np.int64)
    shares = {name: np.zeros(len(tile)) for name in books}
    for a in range(0, len(pairs), CHUNK):
        i = np.flatnonzero((pair >= a) & (pair < a + CHUNK))
        p = pairs[a:a + CHUNK]
        here = {k: v[p // 3] for k, v in positions.items()}
        data = B.features(here, p % 3, kind)
        for name, book in books.items():
            shares[name][i] = book.share(*data)[pair[i] - a, tile[i]]
    return {name: np.log(np.maximum(s, 1e-9)) for name, s in shares.items()}


def readings(rows: dict, logs: dict) -> dict:
    """Every reading to be scored, as log odds per row."""
    y = rows["wait"].astype(float)
    fitting = ~rows["score_half"].astype(bool)
    one = np.ones(len(y))

    def fitted(*columns):
        x = np.column_stack([one, *columns])
        b = fit(x[fitting], y[fitting], [0, 1] + [0] * (x.shape[1] - 2), 40)
        return x @ b

    out = {"combinations only": fitted(logs["combinations"]), "wait-pattern counting model": fitted(logs["full"]),
           "counting model, evidence switched off": fitted(logs["evidence off"])}
    if "overall" in rows:
        overall = rows["overall"].astype(float)
        out["counting model with overall danger"] = fitted(logs["full"], overall)
        out["overall danger only"] = fitted(overall)
    out.update({k[len("extra_"):]: rows[k].astype(float) for k in rows if k.startswith("extra_")})
    return out


def shares(rooms: dict) -> dict:
    """``rooms``: room -> (rows, readings).  Share of the way from the base level to our reading model, the two rooms
    weighted equally: [share] or, where the rows name their games, [share, lower, upper] with the 99% interval of a
    ratio estimator over games."""
    gains = {}
    for rows, z in rooms.values():
        y = rows["wait"].astype(float)
        scored = rows["score_half"].astype(bool)
        loss = {name: bits(v[scored], y[scored]) for name, v in
                {**z, "base": rows["base"].astype(float), "our reading model": rows["top"].astype(float)}.items()}
        for name, value in loss.items():
            gains.setdefault(name, []).append(loss["base"] - value)
    whole = gains["our reading model"]
    games = [rows["game"][rows["score_half"].astype(bool)] for rows, _ in rooms.values()
             if "game" in rows]
    out = {}
    for name, gain in gains.items():
        if name == "base":
            continue
        ratio = sum(g.mean() for g in gain) / sum(w.mean() for w in whole)
        out[name] = [round(float(100 * ratio), 1)]
        if len(games) == len(gain):
            errors = []
            for g, w, game in zip(gain, whole, games):
                v = g - ratio * w
                index = np.unique(game, return_inverse=True)[1]
                size, total = np.bincount(index).astype(float), np.bincount(index, v)
                errors.append(np.sqrt(((total - total.sum() / size.sum() * size) ** 2).sum()) / size.sum())
            half = 2.5758 * np.sqrt(np.square(errors).sum()) / sum(w.mean() for w in whole)
            out[name] += [round(float(100 * (ratio - half)), 1), round(float(100 * (ratio + half)), 1)]
    return out


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--kind", choices=["riichi", "open"], required=True)
    parser.add_argument("--book", type=Path, help="own parameters (.npz); default: the published ones")
    parser.add_argument("--jade", nargs=2, type=Path, metavar=("POSITIONS", "ROWS"), required=True)
    parser.add_argument("--throne", nargs=2, type=Path, metavar=("POSITIONS", "ROWS"), required=True)
    parser.add_argument("--out", type=Path, default=Path("."))
    args = parser.parse_args(argv)
    book = B.Book(args.book) if args.book else B.Book.published(args.kind)
    books = {"combinations": book.combinations_only(), "evidence off": book.evidence_switched_off(), "full": book}
    rooms = {}
    for room, (positions_path, rows_path) in (("Jade", args.jade), ("Throne", args.throne)):
        positions = dict(np.load(positions_path))
        rows = dict(np.load(rows_path))
        logs = block_logs(positions, rows, books, args.kind)
        rooms[room] = (rows, readings(rows, logs))
        print(room, "rows", len(rows["wait"]), flush=True)
    report = {"kind": args.kind, "parameters": book.size(), "share_of_our_reading_model_percent": shares(rooms)}
    C.write(args.out, f"block_share_{args.kind}", report, full=True)


if __name__ == "__main__":
    main()
