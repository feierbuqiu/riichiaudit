"""Score the public benchmark.

    python -m riichiaudit.benchmark.score                      the stored answers, checked against the published scores
    python -m riichiaudit.benchmark.score --answers mine.npz   another model as well

The stored answers are those of the rule table, the wait-pattern counting model and our reading model.

The rule table (``riichiaudit.benchmark.rule_table``) says how often an opponent can win on a tile, by suji, kabe and
visible copies.  A question is a moment at which a player has just drawn.  For each of the three opponents and each
tile the player holds that is not already safe against that opponent, a reading model says how likely the discard of
that tile is to be claimed for a win by that opponent.  Opponents are grouped into riichi hands, open hands with at
most six discards ("early") and open hands with seven or more ("late").  A row is one tile and one opponent.

Scoring:
  * each model's numbers are first recalibrated by a two-parameter logistic fit on the games of 21 December, one fit for
    riichi opponents and one for open hands, so that models are compared on information and not on their scale;
  * the games of 22-24 December are scored by log loss in bits, with every probability kept between 0.0001 and 0.95; the
    result is the number of bits per 10,000 rows that a model saves over the rule table;
  * opponents played by bots of the PXR and Miai families are left out, so that neither of those engines is tested
    on its own relatives;
  * the 99% interval treats whole games as the sampling unit.

The share of the information that our reading model reads is computed for each of the three groups on its own, with the
rows chosen as above:
  * the base level knows only which tiles are already safe against the opponent (those are not scored): every other tile
    gets the same probability, one constant per group, the deal-in rate of the group's rows of 21 December;
  * every model is recalibrated for each group separately, a line of two parameters per model and group fitted on the
    group's rows of 21 December (the calibration rows include opponents of the PXR and Miai families, as above);
  * on 22-24 December, share = 100 * (bits of the base - bits of the model) / (bits of the base - bits of our model),
    bits summed over the rows: the base level is 0 and our reading model 100;
  * the 99% interval resamples whole games with replacement (10,000 times, percentiles 0.5 and 99.5).  Where our model
    itself gains nothing over the base level in one of the resamples, the share is not defined.

The shares are printed for the rule table, the wait-pattern counting model (``riichiaudit.benchmark.count_patterns``)
and the same with every multiplier one (``answers/combinations_only.npz``).

The two calibrations differ on purpose.  The bits over the rule table keep the published definition, one line for all
open hands, early and late together.  The base level of the shares has a constant of its own in each group, that is, it
knows how often each group deals in; the models are given the same knowledge by a line of their own in each group.  A
model that does not estimate tenpai, such as the wait-pattern counting model, would otherwise be judged partly on the
difference between early and late hands, which the base level is told.

An answer file of another model is an ``.npz`` with either ``p`` of shape [questions, 3, 34] (every tile for every
opponent) or ``q``, ``kind`` and ``p`` of shape [rows, 3] with the same rows as the files in ``benchmark/answers``.
Opponents are numbered 0 to 2 in turn order after the player, tiles 0 to 33 are 1m-9m, 1p-9p, 1s-9s, E S W N P F C.
"""

from __future__ import annotations

import argparse
import json
import zipfile
from pathlib import Path

import numpy as np

from riichiaudit.benchmark import DATA_DIR, refuse_published
from riichiaudit.calibration import fit_calibration, log_odds, sigmoid

Z99 = 2.5758293
GROUPS = ("riichi", "open_early", "open_late")
GROUP_LABELS = {"riichi": "riichi", "open_early": "open hand, early", "open_late": "open hand, late"}
READERS = ("rule_table", "counting_model", "our_reader")
TOP = "our_reader"  # our reading model: 100 in the shares
SCORES_ONLY = ("PXR", "Miai")  # published scores without published answers
DRAWS, SEED = 10000, 20261228
TOO_FEW = "too few games"


def log_loss_bits(y: np.ndarray, p: np.ndarray) -> np.ndarray:
    p = np.clip(p, 1e-4, 0.95)
    return -(y * np.log2(p) + (1 - y) * np.log2(1 - p))


def game_interval(values: np.ndarray, game: np.ndarray, scale: float = 1e4) -> list[float] | None:
    """[mean, low, high] per ``scale`` rows with a 99% interval that resamples whole games; None for fewer than two
    games."""
    games, at = np.unique(game, return_inverse=True)
    if len(games) < 2:
        return None
    rows = np.bincount(at).astype(float)
    sums = np.bincount(at, values) * scale
    mean = sums.sum() / rows.sum()
    half = Z99 * ((sums - mean * rows) / rows.mean()).std(ddof=1) / len(games) ** 0.5
    return [float(mean), float(mean - half), float(mean + half)]


def ranking_accuracy(hand: np.ndarray, y: np.ndarray, p: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """For each hand (one player against one opponent) with both a tile that deals in and a tile that does not: the
    share of such pairs in which the tile that deals in got the higher number, ties counting one half.  "Hand" here
    means those tiles of one player against one opponent.  Returns (share per hand, the hand ids)."""
    if not len(hand):
        return np.zeros(0), hand
    order = np.lexsort((p, hand))
    hand, y, p = hand[order], y[order], p[order]
    new_hand = np.r_[True, hand[1:] != hand[:-1]]
    new_value = new_hand | np.r_[True, p[1:] != p[:-1]]
    start_of_hand = np.maximum.accumulate(np.where(new_hand, np.arange(len(hand)), 0))
    block = np.cumsum(new_value) - 1
    block_size = np.bincount(block)
    block_first = np.r_[0, np.cumsum(block_size)[:-1]]
    rank = (block_first + (block_size - 1) / 2)[block] - start_of_hand + 1          # average rank among equal values
    hand_id = np.cumsum(new_hand) - 1
    n = np.bincount(hand_id)
    positives = np.bincount(hand_id, y)
    rank_sum = np.bincount(hand_id, rank * y)
    negatives = n - positives
    use = (positives > 0) & (negatives > 0)
    share = (rank_sum[use] - positives[use] * (positives[use] + 1) / 2) / (positives[use] * negatives[use])
    return share, hand[new_hand][use]


def load_arrays(path: Path) -> dict[str, np.ndarray]:
    """The arrays of an ``.npz`` file; a ValueError that names the file if it cannot be read as one."""
    if not path.is_file():
        raise ValueError(f"{path} does not exist")
    try:
        with np.load(path, allow_pickle=False) as z:
            return {name: z[name] for name in z.files}
    except (ValueError, TypeError, OSError, EOFError, zipfile.BadZipFile) as problem:
        raise ValueError(f"{path} is not a complete .npz file") from problem


def load_key(data: Path) -> dict[str, np.ndarray]:
    return load_arrays(data / "key.npz")


def load_answers(path: Path, key: dict, rows: tuple[np.ndarray, np.ndarray] | None = None):
    """Returns (question, tile kind, p of shape [rows, 3])."""
    z = load_arrays(path)
    if z.keys() >= {"q", "kind", "p"}:
        q, kind, p = z["q"], z["kind"], z["p"]
    elif "p" in z and z["p"].shape == (len(key["day"]), 3, 34):
        if rows is None:
            raise ValueError("a full [questions, 3, 34] answer file needs the rows of the benchmark")
        q, kind = rows
        p = z["p"][q, :, kind]
    else:
        raise ValueError(f"{path}: expected q, kind and p[rows, 3], or p[{len(key['day'])}, 3, 34]")
    if p.ndim != 2 or p.shape[1] != 3 or len(p) != len(q):
        raise ValueError(f"{path}: answer array has shape {p.shape}")
    if p.dtype.kind not in "fiu":
        raise ValueError(f"{path}: the probabilities are of the type {p.dtype} and not real numbers")
    if rows is not None and not (np.array_equal(q, rows[0]) and np.array_equal(kind, rows[1])):
        raise ValueError(f"{path}: rows differ from the benchmark rows (see benchmark/README.md)")
    wrong = np.argwhere(~((p >= 0) & (p <= 1 + 1e-6)))  # also true for nan; single precision can exceed 1 a little
    if len(wrong):
        row, r = wrong[0]
        raise ValueError(f"{path}: {len(wrong)} values are not probabilities, the first for question {q[row]}, "
                         f"tile {kind[row]}, opponent {r}: {p[row, r]}")
    return q, kind, p


def scored_rows(key: dict, q: np.ndarray, kind: np.ndarray) -> dict[str, np.ndarray]:
    """One row per (candidate tile, opponent) that enters the scores."""
    rows = np.repeat(np.arange(len(q)), 3)
    qq = q.astype(np.int64)[rows]
    t = kind.astype(np.int64)[rows]
    r = np.tile(np.arange(3), len(q))
    state = key["ost"][qq, r].astype(np.int64)
    riichi = (state & 1) > 0
    opened = ~riichi & (state >> 1 > 0)
    live = (key["gen"][qq, t].astype(np.int64) >> r & 1) == 0          # not already safe against this opponent
    cuts = key["cuts"][qq, r]
    asked = key["kinds"][qq].astype(np.int64)
    group = np.select([live & riichi & (asked & 1 > 0), live & opened & (cuts <= 6) & (asked & 2 > 0),
                       live & opened & (cuts >= 7) & (asked & 4 > 0)], [0, 1, 2], -1)
    m = group >= 0
    qq, t, r, rows, group = qq[m], t[m], r[m], rows[m], group[m]
    return dict(row=rows, q=qq, r=r, group=group, y=key["truth"][qq, r, t].astype(float), day=key["day"][qq],
                game=key["game"][qq], family=key["family"][qq, r], hand=qq * 3 + r)


def score(key: dict, answers: dict[str, tuple[np.ndarray, np.ndarray, np.ndarray]]) -> dict:
    """answers: model name -> (q, kind, p[rows, 3]); all models must share the rows.  Needs 'rule_table'.
    key["day"]: the smallest value marks the calibration games (21 December in the public benchmark), larger values
    the scored games."""
    q, kind, _ = answers["rule_table"]
    z = scored_rows(key, q, kind)
    g, y, day = z["group"], z["y"], z["day"]
    calibration_day = int(key["day"].min())
    for part, title in ((g == 0, "an opponent in riichi"), (g > 0, "an open hand")):
        if part.any() and not (part & (day == calibration_day)).any():
            raise ValueError(f"the calibration games contain no question about {title}; more games are needed")
    calibrated = {}
    for name, (_, _, p) in answers.items():
        raw = p[z["row"], z["r"]].astype(np.float64)
        fits = [fit_calibration(raw[part], y[part]) if part.any() else (0.0, 1.0)
                for part in ((g == 0) & (day == calibration_day), (g > 0) & (day == calibration_day))]
        calibrated[name] = np.where(g == 0, sigmoid(fits[0][0] + fits[0][1] * log_odds(raw)),
                                    sigmoid(fits[1][0] + fits[1][1] * log_odds(raw)))
    others = [a for a in answers if a != "rule_table"]
    out: dict = {}
    for i, name in enumerate(GROUPS):
        use = (day > calibration_day) & (g == i) & ~z["family"]
        game = z["game"][use]
        loss = {a: log_loss_bits(y[use], calibrated[a][use]) for a in answers}
        entry = dict(rows=int(use.sum()), games=int(len(np.unique(game))),
                     deal_in_rate=float(y[use].mean()) if use.any() else None)
        for a in others:
            entry[a] = game_interval(loss["rule_table"] - loss[a], game)
        ranks = {}
        for a, (_, _, p) in answers.items():
            share, hands = ranking_accuracy(z["hand"][use], y[use], p[z["row"], z["r"]][use])
            value = game_interval(share, key["game"][hands // 3], 100)
            ranks[a] = value and [value[0], max(value[1], 0.0), min(value[2], 100.0)]
            entry["ranked_hands"] = int(len(hands))
        entry["ranking_accuracy"] = ranks
        out[name] = entry
    return out


def information_shares(key: dict, answers: dict, draws: int = DRAWS, seed: int = SEED) -> dict:
    """Per group, the share of the information our reading model reads, [value, low, high] in per cent, for every
    model in ``answers`` (the definition is above); "base_rate" is the constant of the base level.  Where the shares are
    None, "undefined" says why."""
    q, kind, _ = answers["rule_table"]
    z = scored_rows(key, q, kind)
    g, y, day = z["group"], z["y"], z["day"]
    calibration_day = int(key["day"].min())
    rng = np.random.default_rng(seed)
    out: dict = {}
    for i, name in enumerate(GROUPS):
        fit = (day == calibration_day) & (g == i)
        use = (day > calibration_day) & (g == i) & ~z["family"]
        out[name] = {**dict.fromkeys(answers), "base_rate": float(y[fit].mean()) if fit.any() else None}
        if not fit.any() or len(np.unique(z["game"][use])) < 2:
            out[name]["undefined"] = TOO_FEW
            continue
        base = log_loss_bits(y[use], np.full(use.sum(), y[fit].mean()))
        gain = {}
        for a, (_, _, p) in answers.items():
            raw = p[z["row"], z["r"]].astype(np.float64)
            b0, b1 = fit_calibration(raw[fit], y[fit])
            gain[a] = base - log_loss_bits(y[use], sigmoid(b0 + b1 * log_odds(raw[use])))
        games, at = np.unique(z["game"][use], return_inverse=True)
        sums = np.column_stack([np.bincount(at, v, len(games)) for v in gain.values()])
        totals = np.concatenate([rng.multinomial(len(games), np.full(len(games), 1 / len(games)), size=500) @ sums
                                 for _ in range(draws // 500)])
        top = list(gain).index(TOP)
        if totals[:, top].min() <= 0:
            out[name]["undefined"] = "our model gains too little"
            continue
        low, high = np.percentile(100 * totals / totals[:, [top]], [0.5, 99.5], axis=0)
        value = 100 * sums.sum(0) / sums[:, top].sum()
        out[name].update({a: [float(value[j]), float(low[j]), float(high[j])] for j, a in enumerate(gain)})
    return out


def _fmt(v: list[float] | None, undefined: str) -> str:
    return undefined if v is None else "%.1f (%.1f to %.1f)" % tuple(v)


HEADERS = {"rule_table": "rule table", "combinations_only": "combinations only", "counting_model": "counting model",
           "our_reader": "our model", "yours": "new model"}


def _table(title: str, columns: list[str], rows: dict) -> list[str]:
    lines = [title, "%-18s" % "" + "".join("%-28s" % HEADERS.get(c, c) for c in columns)]
    for group in GROUPS:
        why = rows[group].get("undefined", TOO_FEW)
        lines.append("%-18s" % GROUP_LABELS[group] + "".join("%-28s" % _fmt(rows[group][c], why) for c in columns))
    return lines + [""]


def report(result: dict) -> str:
    first = result[GROUPS[0]]
    bits = [a for a in ("counting_model", "our_reader", "yours") if a in first]
    lines = _table("Extra bits per 10000 rows over the rule table (99% interval)", bits, result)
    lines += _table("Tiles that deal in rated more dangerous than tiles that do not, within the same hand, "
                    "% (99% interval)",
                    list(first["ranking_accuracy"]), {k: result[k]["ranking_accuracy"] for k in GROUPS})
    shares = result.get("share_of_our_reading_model")
    if shares:
        columns = [a for a in ("rule_table", "combinations_only", "counting_model", "yours") if a in shares[GROUPS[0]]]
        lines += _table("Share of the information our model reads, % (safe tiles only = 0, our model = 100; 99% "
                        "interval)", columns, shares)
    lines.append("rows: " + ", ".join("%s %d (%d games)" % (GROUP_LABELS[k], result[k]["rows"], result[k]["games"])
                                       for k in GROUPS))
    return "\n".join(lines)


def compare_with_published(result: dict, published: dict) -> tuple[int, int, float]:
    """How many of the published numbers of the stored answers were reproduced, each with its interval; how many there
    are; and the largest difference.  Every number must be there on both sides.  The answers of PXR and Miai are not
    distributed, so theirs are left out."""
    gaps = []
    for group in GROUPS:
        here, there = result[group], published["groups"][group]
        pairs = [(here.get(a), there.get(a)) for a in READERS[1:]]
        pairs += [(here["ranking_accuracy"].get(a), there["ranking_accuracy"].get(a)) for a in READERS]
        for pair in pairs:
            if not all(v is not None and len(v) == 3 and np.isfinite(v).all() for v in pair):
                raise ValueError(f"a score of the stored answers is missing or incomplete ({GROUP_LABELS[group]})")
            gaps.append(max(abs(a - b) for a, b in zip(*pair, strict=True)))
    return sum(gap < 1e-6 for gap in gaps), len(gaps), max(gaps)


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--data", type=Path, default=DATA_DIR, help="folder with key.npz and answers/")
    parser.add_argument("--answers", type=Path, help="answer file of another model")
    parser.add_argument("--out", type=Path, help="also write the result as JSON")
    args = parser.parse_args(argv)
    refuse_published(parser, args.out)
    try:
        key = load_key(args.data)
        first = load_answers(args.data / "answers" / "rule_table.npz", key)
        rows = (first[0], first[1])
        answers = {"rule_table": first}
        stored = {name: args.data / "answers" / f"{name}.npz" for name in (*READERS[1:], "combinations_only")}
        stored = {name: load_answers(file, key, rows) for name, file in stored.items() if file.exists()}
        answers |= {name: stored[name] for name in READERS[1:] if name in stored}
        if args.answers:
            answers["yours"] = load_answers(args.answers, key, rows)
        result = score(key, answers)
    except ValueError as problem:
        parser.exit(2, f"not scored: {problem}\n")
    if TOP in answers:
        result["share_of_our_reading_model"] = information_shares(key, answers | stored)
    print(f"{len(key['day'])} questions from {len(np.unique(key['game']))} games.  Calibration on the games of the "
          "first day, scores on the others;\nopponents marked in the key as versions of PXR or Miai are left out.  "
          "The rule table: how often an opponent can win\non a tile, by suji, kabe and visible copies.\n")
    if args.answers:
        print(f"New model: {args.answers}\n")
    print(report(result))
    if args.out:
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(json.dumps(result, indent=1, allow_nan=False) + "\n", encoding="utf-8")
    published = args.data / "published_scores.json"
    if not published.exists():
        return 0
    matched, total, worst = compare_with_published(result, json.loads(published.read_text(encoding="utf-8")))
    print(f"\nCheck of the stored answers: {matched} of {total} published numbers reproduced "
          f"(largest difference {worst:.2g}).")
    return 0 if matched == total else 1


if __name__ == "__main__":
    raise SystemExit(main())
