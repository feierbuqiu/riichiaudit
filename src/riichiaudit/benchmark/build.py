"""Build a benchmark from full game records (the way the public benchmark was built).

    python -m riichiaudit.benchmark.build --calibration DIR_A --test DIR_B --out my_benchmark

Each folder holds one mjai log per game (``.jsonl``, ``.jsonl.gz``, or a JSON list of events), with all four players'
tiles visible; a zip of such files works too.  The calibration games only fit the scorer's two-parameter recalibration,
the test games are scored.  A game may not be in both sets, whatever its file is called; a second copy within one set,
three-player games and logs that hide tiles or contradict themselves are left out and reported.  Every new set of
questions needs a new folder: one that already holds questions, a key or answers is refused.

For each hand (kyoku) one seat is chosen by a hash of the game's file name, and for that seat at most one moment in each
of the three groups (an opponent in riichi; no riichi and an open opponent with at most six discards; with seven or
more), also by hash.  Only moments before the first kan are used.  The other players' tiles are hidden in the question;
the answer key (who can win on which tile) is computed from the full record: the opponent is tenpai, not in furiten,
and has a yaku (riichi counts).

The folder then holds the questions and the key.  To score models on them, write the answers of the rule table first and
then those of the wait-pattern counting model and of our reading model:

    python -m riichiaudit.benchmark.rule_table --data my_benchmark --out my_benchmark/answers/rule_table.npz
    python -m riichiaudit.benchmark.count_patterns --data my_benchmark --out my_benchmark/answers/counting_model.npz
    python -m riichiaudit.benchmark.answer --data my_benchmark --out my_benchmark/answers/our_reader.npz
    python -m riichiaudit.benchmark.score --data my_benchmark
"""

from __future__ import annotations

import argparse
import gzip
import hashlib
import json
from collections import Counter
from pathlib import Path

import numpy as np

from riichiaudit.benchmark import at_least_one, refuse_existing, refuse_published
from riichiaudit.consistency.rewrite import FIELDS
from riichiaudit.logs import files
from riichiaudit.logs.corpus import evcore
from riichiaudit.reader import view as views

SALT = "fresh-20261225"
ROOM = views.ROOMS["throne"]


def _hash(salt: str, text: str) -> int:
    return int(hashlib.sha256((salt + "|" + text).encode()).hexdigest()[:15], 16)


def _kind(tile: str) -> int:
    return evcore.k34(evcore.TILE_ID[tile])


def mask(event: dict, me: int) -> dict:
    """The event as player ``me`` sees it, with the fields of the mjai format only."""
    event = {k: v for k, v in event.items() if k in FIELDS}
    if event["type"] == "start_kyoku":
        return dict(event, tehais=[h if s == me else ["?"] * 13 for s, h in enumerate(event["tehais"])])
    if event["type"] == "tsumo" and event["actor"] != me:
        return dict(event, pai="?")
    return event


def moments(events: list[dict], me: int) -> list[tuple]:
    """Every moment of this hand at which ``me`` has just drawn, is not in riichi and no kan has been made:
    (event number, which of the three groups it can serve, discards per seat, open melds per seat)."""
    discards = [0] * 4
    opened = [0] * 4
    riichi = [False] * 4
    out = []
    for n, e in enumerate(events):
        ty, a = e["type"], e.get("actor")
        if ty in ("ankan", "kakan", "daiminkan"):
            break
        if ty == "dahai":
            discards[a] += 1
        elif ty in ("chi", "pon"):
            opened[a] += 1
        elif ty == "reach_accepted":
            riichi[a] = True
        elif ty == "tsumo" and a == me and not riichi[me]:
            others = [s for s in range(4) if s != me]
            any_riichi = any(riichi[s] for s in others)
            out.append((n, (any_riichi,
                            not any_riichi and any(opened[s] and discards[s] <= 6 for s in others),
                            not any_riichi and any(opened[s] and discards[s] >= 7 for s in others)),
                        tuple(discards), tuple(opened)))
    return out


def concealed_hands(events: list[dict]) -> list[list[int]]:
    """Counts (34 kinds) of each player's concealed tiles after the last event."""
    hands = [[0] * 34 for _ in range(4)]
    for s, start in enumerate(events[0]["tehais"]):
        for tile in start:
            hands[s][_kind(tile)] += 1
    for e in events[1:]:
        ty = e["type"]
        if ty == "tsumo":
            hands[e["actor"]][_kind(e["pai"])] += 1
        elif ty == "dahai":
            hands[e["actor"]][_kind(e["pai"])] -= 1
        elif ty in ("chi", "pon", "daiminkan", "ankan"):
            for tile in e["consumed"]:
                hands[e["actor"]][_kind(tile)] -= 1
        elif ty == "kakan":
            hands[e["actor"]][_kind(e["pai"])] -= 1
    if any(min(h) < 0 for h in hands):
        raise ValueError("the hands cannot be replayed from these events")
    return hands


def meld_groups(events: list[dict], seat: int) -> list[tuple[int, tuple[int, ...]]]:
    """The open and concealed melds of ``seat`` as (kind code, kinds), the way the yaku check takes them."""
    codes = {"chi": 1, "pon": 2, "daiminkan": 3, "ankan": 4}
    out: list = []
    for e in events:
        if e.get("actor") != seat:
            continue
        ty = e["type"]
        if ty in codes:
            tiles = [_kind(x) for x in ([] if ty == "ankan" else [e["pai"]]) + list(e["consumed"])]
            out.append((codes[ty], tuple(sorted(tiles)) if ty == "chi" else tuple(tiles)))
        elif ty == "kakan":
            k = _kind(e["pai"])
            out = [m for m in out if not (m[0] == 2 and m[1][0] == k)] + [(5, (k,) * 4)]
    return out


def answer_key(events: list[dict], me: int, view: dict) -> np.ndarray:
    """[3, 34]: for each opponent (next, across, previous) the kinds that would be claimed for a win now."""
    hands = concealed_hands(events)
    out = np.zeros((3, 34), np.uint8)
    last_tile = view["misc"][7] <= 0
    round_wind = view["misc"][2]
    for r in range(3):
        state = view["ost"][r]
        if not state:
            continue  # an opponent with a concealed hand and no riichi is not asked about
        s = (me + 1 + r) % 4
        counts = bytes(hands[s])
        melds = (13 - sum(counts)) // 3
        value, waits = evcore.shape_and_waits(counts, melds)
        wait_kinds = evcore.bits(waits) if value == 0 else []
        if any(view["gen"][k] >> r & 1 for k in wait_kinds):
            continue  # furiten
        if state & 1:
            if value != 0:
                raise ValueError("a riichi hand that is not tenpai")
            for k in wait_kinds:
                out[r, k] = 1
        else:
            groups = meld_groups(events, s)
            seat_wind = (s - int(events[0]["oya"])) % 4
            for k in wait_kinds:
                out[r, k] = int(evcore.has_yaku(list(counts), groups, k, seat_wind, round_wind, last_tile))
    return out


def split_hands(events: list[dict]):
    """The events of each hand (kyoku) of a game, from start_kyoku to the next one."""
    starts = [n for n, e in enumerate(events) if e["type"] == "start_kyoku"]
    for k, n in enumerate(starts):
        yield events[n:starts[k + 1] if k + 1 < len(starts) else len(events)]


def questions_of_game(game_id: str, events: list[dict], salt: str = SALT):
    """Yields (seat, events seen, key, kind bits, discards and melds of the opponents, kyoku number)."""
    for k, hand in enumerate(split_hands(events)):
        me = _hash(salt, "%s|%d|seat" % (game_id, k)) % 4
        available = moments(hand, me)
        picked: dict = {}
        for t in range(3):
            candidates = [m for m in available if m[1][t]]
            if candidates:
                m = min(candidates, key=lambda m: _hash(salt, "%s|%d|%d|%d" % (game_id, k, t, m[0])))
                picked.setdefault(m[0], [m, set()])[1].add(t)
        for n, (m, kinds) in sorted(picked.items()):
            ev = hand[:n + 1]
            seen = [mask(e, me) for e in ev]
            try:
                view = views.look(seen, me, ROOM)
            except views.ViewError:
                continue
            key = answer_key(ev, me, view)
            order = [(me + 1 + r) % 4 for r in range(3)]
            yield dict(seat=me, ev=seen, truth=key, gen=view["gen"], ost=view["ost"],
                       cuts=[m[2][s] for s in order], melds=[m[3][s] for s in order],
                       kinds=sum(1 << t for t in kinds), kyoku=k)


def played(events: list[dict]) -> bytes:
    """What happened in a game, without its name and the names of the players."""
    plain = [{k: v for k, v in e.items() if k in FIELDS} for e in events]
    return hashlib.sha256(json.dumps(plain, sort_keys=True).encode()).digest()


def build(splits, left_out: Counter, exclude: set[str] = frozenset(), salt: str = SALT, limit: int | None = None):
    """splits: [(split number, iterable of (game id, events))]; the smallest number is the calibration set.  Games that
    contradict themselves and second copies are counted in ``left_out``.  A game in two sets raises ValueError.  Returns
    (questions, key arrays)."""
    questions, cols = [], {k: [] for k in ("game", "day", "truth", "gen", "ost", "cuts", "kinds", "family", "kyoku")}
    games = 0
    seen: dict[bytes, tuple[int, str]] = {}
    for split, source in splits:
        taken = 0
        for game_id, events in source:
            if limit is not None and taken >= limit:
                break
            try:
                found = list(questions_of_game(game_id, events, salt))
            except files.CONTRADICTIONS as problem:
                left_out[files.contradiction(problem)] += 1
                continue
            before = seen.setdefault(played(events), (split, game_id))
            if before[0] != split:
                raise ValueError(f"the game {game_id} is also in the other set, as {before[1]}; the calibration games "
                                 "and the test games must be different ones")
            if before[1] != game_id:
                left_out["a second copy of a game"] += 1
                continue
            taken += 1
            start = next((e for e in events if e["type"] == "start_game"), {})
            names = start.get("names") or ["", "", "", ""]
            for q in found:
                seat = q["seat"]
                family = [names[(seat + 1 + r) % 4] in exclude for r in range(3)]
                questions.append(dict(i=len(questions), seat=seat, ev=q["ev"]))
                for key, value in (("game", games), ("day", split), ("truth", q["truth"]), ("gen", q["gen"]),
                                   ("ost", q["ost"]), ("cuts", q["cuts"]), ("kinds", q["kinds"]),
                                   ("family", family), ("kyoku", q["kyoku"])):
                    cols[key].append(value)
            games += 1
    key = dict(game=np.array(cols["game"], np.int32), day=np.array(cols["day"], np.int8),
               truth=np.array(cols["truth"], np.uint8), gen=np.array(cols["gen"], np.uint8),
               ost=np.array(cols["ost"], np.uint8), cuts=np.array(cols["cuts"], np.uint8),
               kinds=np.array(cols["kinds"], np.uint8), family=np.array(cols["family"], bool))
    return questions, key


def save(out: Path, questions: list[dict], key: dict) -> None:
    out.mkdir(parents=True, exist_ok=True)
    with gzip.open(out / "questions.jsonl.gz", "wt", encoding="utf-8", newline="\n") as handle:
        for q in questions:
            handle.write(json.dumps(q, ensure_ascii=False, separators=(",", ":")) + "\n")
    np.savez_compressed(out / "key.npz", **key)


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--calibration", type=Path, required=True, help="folder or zip of games for calibration")
    parser.add_argument("--test", type=Path, required=True, help="folder or zip of games for scoring")
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--limit", type=at_least_one, help="use at most this many games of each set")
    parser.add_argument("--exclude", action="append", default=[], help="player name whose seat is not scored")
    args = parser.parse_args(argv)
    refuse_published(parser, args.out)
    refuse_existing(parser, args.out, ("questions.jsonl.gz", "key.npz", "answers"))
    left_out: Counter = Counter()
    splits = [(0, files.usable_games(args.calibration, left_out)), (1, files.usable_games(args.test, left_out))]
    try:
        questions, key = build(splits, left_out, set(args.exclude), limit=args.limit)
    except (OSError, ValueError) as problem:
        parser.exit(2, f"nothing written: {problem}\n")
    for reason, count in left_out.items():
        print(f"{count} games left out: {reason}")
    if set(key["day"]) != {0, 1}:
        parser.exit(2, "nothing written: the calibration set and the test set both need at least one question\n")
    save(args.out, questions, key)
    counts = [int((key["kinds"] >> t & 1).sum()) for t in range(3)]
    a, b = (len(np.unique(key["game"][key["day"] == split])) for split in (0, 1))
    print(f"{len(questions)} questions from {a} calibration games and {b} test games "
          f"(riichi {counts[0]}, open early {counts[1]}, open late {counts[2]}) written to {args.out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
