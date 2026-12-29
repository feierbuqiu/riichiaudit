"""Score a model on the two tests of consistency across equivalent positions.

    python -m riichiaudit.consistency.score                          print Table 7 and the limits of the paper
    python -m riichiaudit.consistency.score answers.jsonl suit       your model on the interchange of two suits
    python -m riichiaudit.consistency.score answers.jsonl riichi     your model on the exchange of two forced discards

The problems are in ``consistency/``; see its README for the answer format.  The numbers of our reading model are
recomputed from its stored answers; the numbers of the other systems are published totals.
"""

from __future__ import annotations

import argparse
import gzip
import json
import math
from pathlib import Path

import numpy as np

from riichiaudit.calibration import fit_calibration, log_odds, sigmoid

DATA_DIR = Path(__file__).resolve().parents[3] / "consistency"
KINDS = [f"{n}{s}" for s in "mps" for n in range(1, 10)] + ["E", "S", "W", "N", "P", "F", "C"]
RED = {"5mr": "5m", "5pr": "5p", "5sr": "5s"}
SWAP = str.maketrans("mp", "pm")
FILES = {"suit": "suit_swap", "riichi": "riichi_swap"}
TITLES = {"suit": "Interchange of two suits", "riichi": "Exchange of two forced discards"}
MOVED = 0.05          # "changed by five points or more"
LEAD = 0.10           # "both leads at least ten points"
ROUNDING = 1e-9       # differences of decimal fractions: 0.35 - 0.25 is a little less than 0.10 in binary
Z99 = 2.5758293035
RESAMPLES, SEED = 20_000, 20261229


def load(name: str, data: Path = DATA_DIR) -> list[dict]:
    with gzip.open(data / "problems" / f"{FILES[name]}.jsonl.gz", "rt", encoding="utf-8") as f:
        return [json.loads(line) for line in f]


def kind(tile: str) -> int:
    return KINDS.index(tile.rstrip("r"))


def own_hand(p: dict) -> list[str]:
    """The concealed tiles of the observer at the moment of the decision (original version)."""
    me = p["seat"]
    hand = list(p["events"][0]["tehais"][me])
    for e in p["events"][1:]:
        if e.get("actor") != me:
            continue
        if e["type"] == "tsumo":
            hand.append(e["pai"])
        elif e["type"] in ("dahai", "kakan"):      # an added kan takes one tile from the hand; the other three are open
            hand.remove(e["pai"])
        elif "consumed" in e:
            for t in e["consumed"]:
                hand.remove(t)
    return hand


def held_kinds(p: dict) -> list[int]:
    """Tile kinds in the observer's hand (original version).  A five held only as a red five is left out."""
    return sorted({KINDS.index(t) for t in own_hand(p) if not t.endswith("r")})


def visible_copies(p: dict) -> np.ndarray:
    """How many copies of each kind the observer sees: own hand, all discards, open melds and dora indicators."""
    seen = np.zeros(34, int)
    for t in own_hand(p):
        seen[kind(t)] += 1
    for e in p["events"]:
        if "dora_marker" in e:
            seen[kind(e["dora_marker"])] += 1
        if e["type"] in ("dahai", "kakan"):
            seen[kind(e["pai"])] += 1
        elif "consumed" in e:                        # the claimed tile itself was counted as a discard
            for t in e["consumed"]:
                seen[kind(t)] += 1
    return seen


def further_copies_visible(p: dict) -> bool:
    """Exchange of two forced discards only: does the observer see another copy of each exchanged tile?  Then nobody can
    hold three copies of either, and the rules leave little room for a change (Section 2.2 of the paper)."""
    seen = visible_copies(p)
    return all(seen[kind(p["events"][i]["pai"])] >= 2 for i in (-6, -4))


def reaches(value, threshold: float):
    """``value >= threshold``, with allowance for the rounding of decimal fractions."""
    return value >= threshold - ROUNDING


def exact_interval(k: int, n: int, level: float = 0.99) -> tuple[float, float]:
    """The exact binomial (Clopper-Pearson) interval for ``k`` hits in ``n`` trials, by bisection on the binomial
    tails."""
    i = np.arange(n + 1)
    choose = math.lgamma(n + 1) - np.array([math.lgamma(j + 1) + math.lgamma(n - j + 1) for j in range(n + 1)])
    tail = (1 - level) / 2

    def solve(keep: np.ndarray, rising: bool) -> float:
        low, high = 0.0, 1.0
        for _ in range(60):
            p = (low + high) / 2
            mass = np.exp(choose[keep] + i[keep] * math.log(p) + (n - i[keep]) * math.log1p(-p)).sum()
            if (mass < tail) == rising:
                low = p
            else:
                high = p
        return (low + high) / 2

    return (0.0 if k == 0 else solve(i >= k, True)), (1.0 if k == n else solve(i <= k, False))


def interval(flags, games) -> tuple[float, float, float]:
    """99% interval of a share: exact binomial if every game gives one problem or nothing was found, otherwise
    clustered by game."""
    flags = np.asarray(flags, float)
    n = len(flags)
    u, at = np.unique(games, return_inverse=True)
    k = int(flags.sum())
    if len(u) == n or k == 0:
        return (k / n, *exact_interval(k, n))
    size = np.bincount(at).astype(float)
    total = np.bincount(at, flags)
    rate = total.sum() / size.sum()
    half = Z99 * math.sqrt(((total - rate * size) ** 2).sum() * len(u) / (len(u) - 1)) / size.sum()
    return rate, max(rate - half, 0.0), min(rate + half, 1.0)


def largest_change(name: str, problems: list[dict], danger: np.ndarray) -> np.ndarray:
    """Per problem: the largest change of a danger value among all held tiles and all opponents.
    danger: [problem, version, opponent, tile kind]; the second version answered in its own tile names."""
    out = []
    for p, x in zip(problems, danger):
        worst = 0.0
        for k in held_kinds(p):
            k2 = KINDS.index(KINDS[k].translate(SWAP)) if name == "suit" else k
            worst = max(worst, float(np.max(np.abs(x[0][:, k] - x[1][:, k2]))))
        out.append(worst)
    return np.array(out)


def load_counts(data: Path = DATA_DIR) -> np.ndarray:
    """One row per game (row i belongs to problem i): the positions without a choice for the observer, those in which an
    opponent could win or declare a quad in at least one version, the admissible ones, and the same three counts for the
    positions in which the observer sees a further copy of each exchanged tile."""
    text = (data / "problems" / "riichi_swap_counts.json").read_text(encoding="utf-8")
    return np.array(json.loads(text)["games"], float)


def legitimate_limit(positions, option, admissible):
    """The average of the largest legitimate change is at most 2p(1-p)/q (Appendix A of the paper), in points."""
    p, q = option / positions, admissible / positions
    return 200 * p * (1 - p) / q


def limit_with_interval(counts: np.ndarray, resamples: int = 200_000) -> tuple[float, float, float]:
    """The limit and its 99% interval from resampling whole games; games with equal counts are drawn together."""
    rows, size = np.unique(counts, axis=0, return_counts=True)
    draws = np.random.default_rng(SEED).multinomial(len(counts), size / len(counts), resamples) @ rows
    low, high = np.quantile(legitimate_limit(*draws.T), (0.005, 0.995))
    return float(legitimate_limit(*counts.sum(0))), float(low), float(high)


def compare_with_limit(changes: dict[str, np.ndarray], further: np.ndarray, data: Path = DATA_DIR) -> dict:
    """Averages over all admissible positions, the limit, and the excess over it, each as (value, low, high) in points.

    ``changes``: name -> largest change of every problem.  There is one problem per game, so each counts as often as
    there are admissible positions in its game.  The 99% intervals come from resampling whole games."""
    counts = load_counts(data)
    n = len(further)
    # a problem comes from an admissible position of its game, with or without the further copies
    fits = np.where(further, counts[:n, 5] >= 1, counts[:n, 2] > counts[:n, 5])
    if not fits.all():
        raise ValueError("the stored counts belong to the released order of the problems, not to this one")
    groups = (("all", counts[:n, 2], counts[:, :3]), ("further", counts[:n, 2] * further, counts[:, 3:]))
    sums = {(g, "counts"): three for g, _, three in groups}             # one row per game; rows are added up below
    for g, weight, _ in groups:
        columns = np.zeros((len(counts), 1 + len(changes)))
        columns[:n] = np.column_stack([weight, *(100 * weight * change for change in changes.values())])
        sums[g, "changes"] = columns
    rng = np.random.default_rng(SEED)
    drawn = {k: [v.sum(0, keepdims=True)] for k, v in sums.items()}     # first row: the sample itself
    for _ in range(0, RESAMPLES, 2000):
        times = rng.multinomial(len(counts), np.full(len(counts), 1 / len(counts)), 2000).astype(float)
        for k, v in sums.items():
            drawn[k].append(times @ v)
    out = {}
    for g, _, three in groups:
        limit = legitimate_limit(*np.vstack(drawn[g, "counts"]).T)
        total = np.vstack(drawn[g, "changes"])
        columns = {}
        for i, name in enumerate(changes, start=1):
            columns[name] = total[:, i] / total[:, 0]
            columns[name + ", excess over the limit"] = columns[name] - limit
        out[g] = {k: (float(v[0]), *(float(q) for q in np.quantile(v[1:], (0.005, 0.995)))) for k, v in columns.items()}
        out[g]["limit"] = limit_with_interval(three)
    return out


def calibrated(problems: list[dict], danger: np.ndarray) -> np.ndarray:
    """Exchange of two forced discards only.  The danger values after a calibration that reduces the effect of their
    scale: a logistic curve with two parameters is fitted on every second problem and applied to the others, and vice
    versa.  The target is whether the opponent could win on the tile at that moment."""
    held = np.zeros((len(problems), 34), bool)
    wins = np.zeros((len(problems), 3, 34), bool)
    for i, p in enumerate(problems):
        held[i, held_kinds(p)] = True
        for o, waits in enumerate(p["waits"]):
            wins[i, o, [kind(t) for t in waits]] = True
    out = np.zeros_like(danger, dtype=float)
    half = np.arange(len(problems)) % 2
    for side in (0, 1):
        use = half == side
        mask = np.broadcast_to(held[use][:, None, None, :], danger[use].shape)
        y = np.broadcast_to(wins[use][:, None], danger[use].shape)[mask]
        b0, b1 = fit_calibration(danger[use][mask], y)
        rest = danger[~use]
        out[~use] = sigmoid(b0 + b1 * log_odds(rest))
    return out


def suji_direction(problems: list[dict], danger: np.ndarray) -> dict:
    """Exchange of two forced discards only.  For a held number tile whose suji partner is exactly one of the two
    exchanged discards: the danger value against the player concerned when someone else discarded the partner, minus the
    value when that player discarded it.  After the riichi both discards exclude the same waits that contain the
    partner."""
    values, games = [], []
    for n, p in enumerate(problems):
        me, ev = p["seat"], p["events"]
        # the discards of the next player and of the player across, in the last turn rotation
        x, y = ev[-6], ev[-4]
        if not (x["type"] == y["type"] == "dahai" and x["actor"] == (me + 1) % 4 and y["actor"] == (me + 2) % 4):
            raise ValueError("not a problem with two exchanged discards")
        tx, ty = (KINDS.index(e["pai"].rstrip("r")) for e in (x, y))
        for k in held_kinds(p):
            if k >= 27:
                continue
            nx, ny = (t < 27 and t // 9 == k // 9 and abs(t - k) == 3 for t in (tx, ty))
            if nx == ny:
                continue
            for opponent, own in ((0, nx), (1, ny)):
                other_cut, self_cut = (1, 0) if own else (0, 1)
                values.append(100 * (danger[n, other_cut, opponent, k] - danger[n, self_cut, opponent, k]))
                games.append(n)
    v, g = np.array(values), np.array(games)
    per_game = np.array([v[g == u].mean() for u in np.unique(g)])
    half = 2.576 * per_game.std(ddof=1) / len(per_game) ** 0.5
    return {"pairs": len(v), "games": len(per_game), "mean": float(per_game.mean()),
            "interval": [float(per_game.mean() - half), float(per_game.mean() + half)],
            "moved_5": int(reaches(np.abs(v), 5).sum()), "moved_5_up": int(reaches(v, 5).sum())}


def our_reader(data: Path = DATA_DIR) -> dict:
    """The numbers of our reading model, recomputed from its stored answers."""
    out = {}
    for short, stem in FILES.items():
        problems = load(short, data)
        with np.load(data / "answers" / f"reader_{stem}.npz") as z:
            if list(z["id"]) != [p["id"] for p in problems]:
                raise ValueError("answers and problems do not match")
            danger = z["danger"].astype(float)
        change = largest_change(short, problems, danger)
        flags = reaches(change, MOVED)
        out[stem] = {"count": int(flags.sum()), "n": len(flags),
                     "rate99": list(interval(flags, [p["game"] for p in problems]))}
        if short == "riichi":
            further = np.array([further_copies_visible(p) for p in problems])
            after = largest_change(short, problems, calibrated(problems, danger))
            out[stem]["largest_change"] = compare_with_limit({"as stated": change, "calibrated": after}, further, data)
            out[stem]["positions_further"] = int(further.sum())
            out["suji"] = suji_direction(problems, danger)
    return out


def _share(count: int, n: int, rate99=None) -> str:
    text = f"{count} ({100 * count / n:.1f}%"
    if rate99 is not None:
        text += f"; {100 * rate99[1]:.1f} to {100 * rate99[2]:.1f}"
    return text + ")"


def table7(data: Path = DATA_DIR) -> str:
    """The lines of Table 7 of the paper: human games (published totals) beside public games."""
    s = json.loads((data / "results" / "summary.json").read_text(encoding="utf-8"))
    human = s["human_games"]
    suit, riichi = s["tests"]["suit_swap"], s["tests"]["riichi_swap"]
    mine = our_reader(data)
    n_suit, n_riichi = human["renaming"]["positions"], human["exchange"]["positions"]
    rows = [("Interchange of two suits: first choice changed", f"of {n_suit}", f"of {suit['n']}")]
    for key, name in (("miai", "Miai"), ("mortal", "Mortal"), ("pxr", "PXR")):
        entry = suit["first_choice"][key]
        changed = entry["changed"]
        note = ", all between honours" if entry.get("changed_both_honor") == changed["count"] else ""
        rows.append((f"  {name}", _share(human["renaming"]["first_choice_changed"][key], n_suit),
                     _share(changed["count"], suit["n"], changed["rate99"]) + note))
    c = s["miai_suit_swap_contradictions"]
    rows.append(("  Contradictions of Miai", _share(human["renaming"]["contradictions_miai"], n_suit),
                 _share(c["count"], suit["n"], c["rate99"])))
    rows.append(("Exchange of two discards: first choice changed", f"of {n_riichi}", f"of {riichi['n']}"))
    first = human["paper_tables"]["table_5_exchange_first_choice_changed"]
    for key, name in (("mortal", "Mortal"), ("miai", "Miai"), ("pxr", "PXR")):
        changed = riichi["first_choice"][key]["changed"]
        rows.append((f"  {name}", _share(first[key], n_riichi),
                     _share(changed["count"], riichi["n"], changed["rate99"])))
    systems = (("mortal", "Mortal"), ("miai", "Miai"), ("pxr_as_stated", "PXR"), ("pxr", "PXR, calibrated beforehand"),
               ("reader", "Our model *"))
    rows.append(("Exchange of two discards: a danger value changed by five points or more", f"of {n_riichi}",
                 f"of {riichi['n']}"))
    for key, name in systems:
        r = mine["riichi_swap"] if key == "reader" else riichi["danger_figure"][key]["changed_5pp"]
        rows.append((f"  {name}", _share(human["exchange"]["danger_moved_5_points"][key], n_riichi),
                     _share(r["count"], riichi["n"], r["rate99"])))
    rows.append(("Exchange of two discards: average of the largest change per position, in points", "", ""))
    for key, name in systems:
        x = (mine["riichi_swap"]["largest_change"]["all"]["as stated"] if key == "reader"
             else riichi["largest_change_pp"][key]["all"])
        rows.append((f"  {name}", f"{human['exchange']['largest_change_pp'][key]['all'][0]:.2f}",
                     f"{x[0]:.2f} ({x[1]:.2f} to {x[2]:.2f})"))
    miai, h = s["riichi_swap_suji_direction"]["miai"], human["suji_after_exchange"]["miai"]
    rows.append(("Miai on suji tiles: differences of five points or more in the common direction",
                 f"{h['moved_5_up']} of {h['moved_5']}", f"{miai['moved_5_up']} of {miai['moved_5']}"))
    width = max(len(row[0]) for row in rows)
    lines = [f"{'':{width}}  {'human games':>16}  public games (99% interval)"]
    lines += [f"{a:{width}}  {b:>16}  {c}".rstrip() for a, b, c in rows]
    k = mine["suit_swap"]
    lines.append("")
    lines.append("* public games: recomputed from the stored answers; the last digit of the intervals depends on the "
                 "resampling.  All other numbers are published totals.")
    lines.append("Our model after the interchange of two suits: a danger value changed by five points or more in "
                 f"{k['count']} of {k['n']} positions ({100 * k['rate99'][0]:.2f}%, {100 * k['rate99'][1]:.2f} to "
                 f"{100 * k['rate99'][2]:.2f}).")
    return "\n".join(lines + ["", *limits_and_suji(s, mine)])


def limits_and_suji(s: dict, mine: dict) -> list[str]:
    """The limits of Section 6 and the public column of Table 6."""
    def show(x):
        return f"{x[0]:.2f} ({x[1]:.2f} to {x[2]:.2f})"

    ours = mine["riichi_swap"]["largest_change"]
    published = s["tests"]["riichi_swap"]["largest_change_pp"]
    lines = ["Exchange of two discards, public games: average of the largest change, in points (Section 6)",
             f"  Limit for correct values *: all positions {show(ours['all']['limit'])}; positions with a further copy "
             f"of each exchanged tile visible {show(ours['further']['limit'])}",
             "  Positions with a further copy of each exchanged tile visible, as stated; after the same calibration "
             "(for our model with the curves held fixed):"]
    for key, name in (("mortal", "Mortal"), ("miai", "Miai"), ("pxr_as_stated", "PXR")):
        x = published[key]
        lines.append(f"    {name:12} {show(x['further_copies_visible'])}; "
                     f"{show(x['after_the_same_calibration']['further_copies_visible'])}")
    lines.append(f"    {'Our model *':12} {show(ours['further']['as stated'])}; {show(ours['further']['calibrated'])}")
    lines.append("Danger value of a suji tile when another player discarded the counterpart, minus its value when the "
                 "opponent concerned did, in points (Table 6)")
    for key, name in (("miai", "Miai"), ("mortal", "Mortal"), ("pxr_as_stated", "PXR"),
                      ("pxr", "PXR, calibrated beforehand")):
        x = s["riichi_swap_suji_direction"].get(key)
        if x:
            lines.append(f"    {name:27} {x['mean']:+.2f} ({x['interval'][0]:+.2f} to {x['interval'][1]:+.2f})")
    x = mine["suji"]
    lines.append(f"    {'Our model *':27} {x['mean']:+.2f} ({x['interval'][0]:+.2f} to {x['interval'][1]:+.2f})")
    return lines


VERSIONS = ("original", "swapped")
FIELDS = ("discard", "probabilities", "danger")


def choice(move: str) -> str:
    """The name under which a move is counted: a red five is the same choice as an ordinary five."""
    return RED.get(move, move)


def by_choice(probabilities: dict) -> dict[str, float]:
    """{choice: probability}, the higher one where a red five and an ordinary five are listed separately."""
    best: dict[str, float] = {}
    for move, p in probabilities.items():
        best[choice(move)] = max(p, best.get(choice(move), 0.0))
    return best


def margin(probabilities: dict) -> float:
    """The probability of the first choice minus that of the second."""
    top = sorted(by_choice(probabilities).values(), reverse=True) + [0.0]
    return top[0] - top[1]


def is_probability(x) -> bool:
    """A number from 0 to 1; a softmax in single precision can exceed 1 by a ten-millionth or so."""
    return isinstance(x, (int, float)) and not isinstance(x, bool) and 0 <= x <= 1 + 1e-6


def second_choice_is_known(probabilities: dict, legal: set[str]) -> bool:
    """Whether the margin follows from the numbers given: no legal move that was left out can be more probable than the
    second choice.  A single number for the first choice, for example, says nothing about the margin."""
    best = by_choice(probabilities)
    if legal <= best.keys():
        return True
    second = sorted(best.values(), reverse=True)[1] if len(best) > 1 else 0.0
    return 1 - sum(probabilities.values()) <= second + 0.001


def check_answer(a: dict, legal: set[str]) -> None:
    """Raises ValueError unless the answer is complete and possible in its version of the position."""
    if "discard" in a:
        if not isinstance(a["discard"], str) or choice(a["discard"]) not in legal:
            raise ValueError(f"the discard {a['discard']!r} is not legal here; legal are {', '.join(sorted(legal))}")
    if "probabilities" in a:
        given = a["probabilities"]
        if ("discard" not in a or not isinstance(given, dict) or not given
                or not all(map(is_probability, given.values()))):
            raise ValueError("probabilities must be numbers between 0 and 1 for the legal moves, given with the "
                             "discard")
        best = by_choice(given)
        if best.keys() - legal:
            raise ValueError(f"probabilities for moves that are not legal: {sorted(best.keys() - legal)}")
        highest = max(best.values())
        if sum(given.values()) > 1.001 or highest == 0 or best.get(choice(a["discard"]), 0.0) < highest - ROUNDING:
            raise ValueError("probabilities must sum to at most 1, and the discard must be the move with the highest "
                             "one")
        if not second_choice_is_known(given, legal):
            raise ValueError("a move left out of probabilities could be more probable than the second choice; give at "
                             "least the two most probable moves, or leave probabilities out")
    if "danger" in a:
        rows = a["danger"]
        if not (isinstance(rows, list) and len(rows) == 3 and all(isinstance(r, list) and len(r) == 34 for r in rows)
                and all(is_probability(x) for r in rows for x in r)):
            raise ValueError("danger must be 3 lists of 34 numbers between 0 and 1")


def read_answers(path: Path, problems: list[dict], name: str) -> dict:
    """{(problem id, 0 original or 1 swapped): answer}.  Raises ValueError unless both versions of every problem are
    answered once, with the same fields everywhere and with possible values."""
    known = {p["id"]: p for p in problems}
    answers: dict = {}
    fields = None
    sums = []                                     # of the probabilities, where every legal move is listed
    try:
        lines = path.read_text(encoding="utf-8-sig").splitlines()
    except UnicodeDecodeError:
        raise ValueError(f"{path} is not a text file in UTF-8") from None
    for number, line in enumerate(lines, 1):
        if not line.strip():
            continue
        try:
            try:
                a = json.loads(line)
            except json.JSONDecodeError as problem:
                raise ValueError(f"not JSON ({problem})") from None
            if not isinstance(a, dict):
                raise ValueError("every line must be one answer, {...}")
            if type(a.get("id")) is not int or a["id"] not in known or a.get("version") not in VERSIONS:
                raise ValueError("unknown problem id or version")
            key = a["id"], VERSIONS.index(a["version"])
            if key in answers:
                raise ValueError(f"problem {key[0]}, {a['version']} version, is answered twice")
            here = tuple(x for x in FIELDS if x in a)
            if "discard" not in here and "danger" not in here:
                raise ValueError("an answer needs a discard, danger values, or both")
            if fields is not None and here != fields:
                raise ValueError(f"this answer has {here}, the first one has {fields}")
            fields = here
            p = known[key[0]]
            legal = {choice(t) for t in p["can_discard"]}
            if name == "suit" and key[1] == 1:
                legal = {t.translate(SWAP) for t in legal}
            legal |= {"riichi"} if p["can_riichi"] else set()
            check_answer(a, legal)
            if "probabilities" in a and legal <= by_choice(a["probabilities"]).keys():
                sums.append(sum(a["probabilities"].values()))
                # several discards can declare the riichi, and perhaps only the likeliest of them was counted
                if sums[-1] < (0.2 if "riichi" in legal else 0.9):
                    raise ValueError(f"the probabilities of all legal moves add up to {sums[-1]:.2f} and not to 1")
        except ValueError as problem:
            raise ValueError(f"{path}, line {number}: {problem}") from None
        answers[key] = a
    missing = [(p["id"], v) for p in problems for v in (0, 1) if (p["id"], v) not in answers]
    if missing:
        raise ValueError(f"{path}: {len(missing)} answers are missing, the first for problem {missing[0][0]}, "
                         f"{VERSIONS[missing[0][1]]} version; both versions of all {len(problems)} problems are needed")
    # a single answer with a riichi may fall short, but not most of them
    if sums and np.mean(sums) < 0.9:
        raise ValueError(f"{path}: the probabilities of all legal moves add up to {np.mean(sums):.2f} on average and "
                         "not to 1")
    return answers


def write_answers(path: Path, problems: list[dict], danger: np.ndarray) -> None:
    """Danger values [problem, version, opponent, tile kind] as the JSON lines that ``read_answers`` takes."""
    with open(path, "w", encoding="utf-8", newline="\n") as f:
        for p, versions in zip(problems, danger, strict=True):
            for version, rows in zip(VERSIONS, versions, strict=True):
                answer = {"id": p["id"], "version": version, "danger": np.round(rows.astype(float), 6).tolist()}
                f.write(json.dumps(answer, separators=(",", ":")) + "\n")


def score_answers(path: Path, name: str, data: Path = DATA_DIR) -> str:
    """Score a JSON-lines answer file (see the README of consistency/)."""
    problems = load(name, data)
    answers = read_answers(path, problems, name)
    games = [p["game"] for p in problems]
    lines = [f"{TITLES[name]}: {len(problems)} problems from {len(set(games))} games"]

    def report(title, flags):
        rate, low, high = interval(flags, games)
        lines.append(f"  {title}: {int(np.sum(flags))} of {len(flags)} ({100 * rate:.2f}%, 99% interval "
                     f"{100 * low:.2f} to {100 * high:.2f})")

    first = answers[problems[0]["id"], 0]
    if "discard" in first:
        flags, unclear, contradictions = [], [], []
        for p in problems:
            got = []
            for v in (0, 1):
                t = answers[p["id"], v]["discard"]
                if name == "suit" and v == 1 and t != "riichi":
                    t = t.translate(SWAP)
                got.append(choice(t))
            flags.append(got[0] != got[1])
            if flags[-1] and "probabilities" in first:
                least = min(margin(answers[p["id"], v]["probabilities"]) for v in (0, 1))
                unclear.append(not reaches(least, LEAD))
                contradictions.append(reaches(least, LEAD))
        report("first choice changed", flags)
        if unclear:
            lines.append(f"    of those, {sum(unclear)} had the top two within 10 points in at least one version, "
                         f"and {sum(contradictions)} had a margin of at least 10 points in both (contradictions)")
    if "danger" in first:
        danger = np.array([[answers[p["id"], v]["danger"] for v in (0, 1)] for p in problems], float)
        change = largest_change(name, problems, danger)
        report("a danger value changed by five points or more", reaches(change, MOVED))
        if name == "riichi":
            further = np.array([further_copies_visible(p) for p in problems])
            after = largest_change(name, problems, calibrated(problems, danger))
            result = compare_with_limit({"as stated": change, "after calibration": after}, further, data)
            lines.append("  largest change per position, average in points (99% interval, calibration held fixed):")
            for group, title, size in (("all", "all positions", len(further)),
                                       ("further", "positions with a further copy of each exchanged tile visible",
                                        int(further.sum()))):
                lines.append(f"    {title} ({size})")
                for key, x in result[group].items():
                    lines.append(f"      {key}: {x[0]:.2f} ({x[1]:.2f} to {x[2]:.2f})")
            d = suji_direction(problems, danger)
            lines.append(f"  suji pairs: {d['pairs']} from {d['games']} games, mean difference {d['mean']:+.2f} points "
                         f"(99% {d['interval'][0]:+.2f} to {d['interval'][1]:+.2f}); changed by five points or more: "
                         f"{d['moved_5']}, of which higher when another player discarded the counterpart: "
                         f"{d['moved_5_up']}")
    return "\n".join(lines)


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("answers", nargs="?", type=Path, help="your answers (JSON lines); without it, print Table 7")
    parser.add_argument("test", nargs="?", choices=sorted(FILES), help="which set the answers belong to")
    parser.add_argument("--data", type=Path, default=DATA_DIR)
    args = parser.parse_args(argv)
    if args.answers is None:
        print(table7(args.data))
    elif args.test is None:
        parser.error("two arguments are needed: the answer file and the test it belongs to (suit or riichi)")
    else:
        try:
            print(score_answers(args.answers, args.test, args.data))
        except (OSError, ValueError) as problem:
            parser.exit(2, f"not scored as answers to the test '{args.test}': {problem}\n")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
