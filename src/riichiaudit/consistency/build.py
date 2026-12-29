"""Build the two consistency tests from public RiichiLab game packs, the way ``consistency/problems`` was built.

    python -m riichiaudit.consistency.build --packs DIR --out DIR

``DIR`` holds the RiichiLab packs of 21 to 24 December 2026 (zip files with ``games.json`` and one
``logs/<game>.jsonl.gz`` per game), downloaded from <https://riichi.dev> under CC BY 4.0.  Needs ``riichienv`` and
``mahjong`` (``pip install -e ".[logs]"``).

Only four-player games without disconnections or penalties are used.  Suit test: the 1000 games of each day that the
public benchmark uses, one decision each (a second one from some games to reach 5000), taken at random by hash among the
draws before any kan at which the player is not in riichi, cannot win, declare a kan or abort, and has at least two
choices.  Riichi test: every game with three riichi, one position per game at which the other three players have just
discarded their drawn tiles and the exchange passes the rule check (``exchange_check``).  The counts behind the limit of
a legitimate change (``riichi_swap_counts.json``) are written as well.

The problems are the same positions as in the repository; only the game numbers and the order differ (here they follow a
hash of the public game ids).  ``--out`` must be a new folder; without usable games nothing is written.
"""

from __future__ import annotations

import argparse
import gzip
import hashlib
import json
import zipfile
from collections import Counter
from multiprocessing import Pool
from pathlib import Path

from riichiaudit.consistency.exchange_check import check_exchange
from riichiaudit.consistency.replay import Replay, ReplayMismatch, action_name, build_wall
from riichiaudit.consistency.rewrite import TILES, exchange, mask, swap_suits
from riichiaudit.consistency.score import further_copies_visible
from riichiaudit.benchmark import build as benchmark
from riichiaudit.benchmark import refuse_existing
from riichiaudit.logs.corpus import evcore
from riichiaudit.reader import view as views
from riichienv.convert import tid_to_mjai

PER_DAY = 1000
SUIT_PROBLEMS = 5000
FILES = {"suit": "suit_swap", "three": "riichi_swap"}
COUNTS = "riichi_swap_counts.json"


def digest(text: str) -> str:
    return hashlib.sha256(text.encode()).hexdigest()


def benchmark_order(game: str) -> int:
    return int(digest("fresh-20261225|" + game)[:15], 16)


def rounds(events: list[dict]):
    """(hand number, events from start_kyoku to end_kyoku)."""
    starts = [n for n, e in enumerate(events) if e["type"] == "start_kyoku"]
    for k, s in enumerate(starts):
        stop = next(n for n in range(s, len(events)) if events[n]["type"] == "end_kyoku")
        yield k, events[s:stop + 1]


def candidates(events: list[dict]) -> list[tuple[int, int, int]]:
    """(draw index, player, discard index) of every own draw and discard before any kan, while not in riichi."""
    riichi = [False] * 4
    out = []
    for i, e in enumerate(events):
        t = e["type"]
        if t in ("ankan", "kakan", "daiminkan"):
            break
        if t == "reach_accepted":
            riichi[e["actor"]] = True
        elif t == "tsumo" and not riichi[e["actor"]]:
            a = e["actor"]
            j = i + 1
            if j < len(events) and events[j]["type"] == "reach" and events[j]["actor"] == a:
                j += 1
            if j < len(events) and events[j]["type"] == "dahai" and events[j]["actor"] == a:
                out.append((i, a, j))
    return out


def decision(events: list[dict], i: int, a: int, j: int, why: Counter):
    """The problem at the draw ``i`` of player ``a``, or None when the position is not used."""
    wall, _ = build_wall(events[:i + 1], "decision")
    replay = Replay(events[:i + 1], wall)
    replay.advance(i)
    actions = replay.obs[a].legal_actions()
    names = {action_name(x) for x in actions}
    if names & {"TSUMO", "ANKAN", "KAKAN", "KYUSHU_KYUHAI"}:
        why["a win, a kan or nine terminals is possible"] += 1
        return None
    cuts = {tid_to_mjai(x.tile) for x in actions if action_name(x) == "DISCARD"}
    riichi = next((x for x in actions if action_name(x) == "RIICHI"), None)
    if len(cuts) + (riichi is not None) < 2:
        why["no choice"] += 1
        return None
    if events[j]["pai"] not in cuts or (j == i + 2 and riichi is None):
        raise ReplayMismatch("the logged action is not legal in the engine")
    after = []
    if riichi is not None:
        after = [tid_to_mjai(x.tile) for x in replay.env.clone().step({a: riichi})[a].legal_actions()
                 if action_name(x) == "DISCARD"]
    return {"seat": a, "events": mask(events[:i + 1], a), "can_discard": sorted(cuts, key=TILES.index),
            "can_riichi": riichi is not None, "discards_after_riichi": sorted(set(after), key=TILES.index)}


def forced_positions(events: list[dict], found: list[tuple[int, int, int]]):
    """Draws (from ``candidates``) with three players in riichi and three forced discards just before."""
    active = set()
    at = {i: (a, j) for i, a, j in found}
    for end, e in enumerate(events):
        if e["type"] == "reach_accepted":
            active.add(e["actor"])
        if len(active) != 3 or end not in at or end < 8:
            continue
        o, j = at[end]
        if o in active:
            continue
        start = end - 6
        group = events[start:end]
        before = next(x["type"] for x in reversed(events[:start]) if x["type"] not in ("dora", "reach_accepted"))
        if before != "dahai":
            continue
        if not all(t["type"] == "tsumo" and d["type"] == "dahai" and t["actor"] == d["actor"] == (o + k + 1) % 4
                   and t["pai"] == d["pai"] and d["tsumogiri"]
                   for k, (t, d) in enumerate(zip(group[::2], group[1::2]))):
            continue
        if group[0]["pai"][:2] == group[2]["pai"][:2]:  # the next player and the player across drew the same tile
            continue
        yield end, o, j


def ron_waits(events: list[dict], me: int) -> list[list[str]]:
    """For each opponent (next, across, previous) the tiles they could win on by ron at the end of ``events`` (empty
    when not tenpai, in furiten or without a yaku)."""
    view = views.look(mask(events, me), me, benchmark.ROOM)
    hands = benchmark.concealed_hands(events)
    last_tile = view["misc"][7] <= 0
    round_wind = view["misc"][2]
    out = []
    for r in range(3):
        s = (me + 1 + r) % 4
        counts = bytes(hands[s])
        value, waits = evcore.shape_and_waits(counts, (13 - sum(counts)) // 3)
        kinds = evcore.bits(waits) if value == 0 else []
        if any(view["gen"][k] >> r & 1 for k in kinds):
            out.append([])
            continue
        if view["ost"][r] & 1:
            out.append([TILES[k] for k in kinds])
            continue
        groups = benchmark.meld_groups(events, s)
        seat_wind = (s - int(events[0]["oya"])) % 4
        out.append([TILES[k] for k in kinds
                    if evcore.has_yaku(list(counts), groups, k, seat_wind, round_wind, last_tile)])
    return out


def finish(problem: dict, full: list[dict], rewrite) -> dict:
    return {"seat": problem["seat"], "events": problem["events"], "events_swapped": rewrite(problem["events"]),
            "can_discard": problem["can_discard"], "can_riichi": problem["can_riichi"],
            "discards_after_riichi": problem["discards_after_riichi"], "waits": ron_waits(full, problem["seat"])}


_PACKS: dict[str, zipfile.ZipFile] = {}  # opening a pack reads its whole index: once per process


def one_game(job):
    path, game, in_benchmark = job
    z = _PACKS.get(path) or _PACKS.setdefault(path, zipfile.ZipFile(path))
    raw = gzip.decompress(z.read(f"logs/{game}.jsonl.gz"))
    why = Counter()
    suit, three = [], None
    counts = [0] * 6  # one row of riichi_swap_counts.json
    need_three = raw.count(b'"reach_accepted"') >= 3
    if not in_benchmark and not need_three:
        return game, suit, three, counts, why
    log = list(rounds([json.loads(x) for x in raw.decode("utf-8").splitlines()]))
    if in_benchmark:
        pool = sorted((digest("paper28-suit|%s|%d|%d" % (game, k, i)), k, i, a, j)
                      for k, events in log for i, a, j in candidates(events))
        for _, k, i, a, j in pool:
            events = log[k][1]
            try:
                d = decision(events, i, a, j, why)
            except ReplayMismatch:
                why["replay mismatch"] += 1
                continue
            if d is not None:
                suit.append((k, i, finish(d, events[:i + 1], swap_suits)))
                if len(suit) == 2:
                    break
    if need_three:
        passed = []
        for k, events in log:
            for end, o, j in forced_positions(events, candidates(events)):
                try:
                    result = check_exchange(events[:end + 1], o)
                    d = None if result["reasons"] else decision(events, end, o, j, why)
                except (ReplayMismatch, ValueError):
                    why["replay mismatch"] += 1
                    continue
                why.update("rejected: " + r for r in result["reasons"])
                if not any(version == 0 and seat == o for version, seat, _ in result["options"]):
                    row = [1, int(any(seat != o for _, seat, _ in result["options"])), int(d is not None)]
                    further = further_copies_visible({"events": mask(events[:end + 1], o), "seat": o})
                    counts = [n + x for n, x in zip(counts, row + [x * further for x in row])]
                if d is not None:
                    passed.append((digest("paper28-three|%s|%d|%d" % (game, k, end)), k, end, d))
        if passed:
            _, k, end, d = min(passed, key=lambda x: x[0])
            three = (k, end, finish(d, log[k][1][:end + 1], exchange))
    return game, suit, three, counts, why


def jobs_from_packs(packs: Path):
    """(pack, game, whether the game is one of the public benchmark's)."""
    jobs = []
    for day, pack in enumerate(sorted(packs.glob("*.zip"))):
        with zipfile.ZipFile(pack) as z:
            games = json.loads(z.read("games.json"))["games"]
        usable = [g["game_uuid"] for g in games if g["player_count"] == 4
                  and not any(p["is_disconnected"] or p["is_penalized"] for p in g["players"])]
        chosen = set(sorted(usable, key=benchmark_order)[:PER_DAY])
        jobs += [(str(pack), g, g in chosen) for g in usable]
    return jobs


def write(path: Path, problems: list[dict]) -> None:
    with gzip.GzipFile(path, "wb", mtime=0) as f:
        for p in problems:
            f.write((json.dumps(p, ensure_ascii=False, separators=(",", ":")) + "\n").encode("utf-8"))


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--packs", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--procs", type=int, default=4)
    args = parser.parse_args(argv)
    refuse_existing(parser, args.out, [*(f"{name}.jsonl.gz" for name in FILES.values()), COUNTS])
    jobs = jobs_from_packs(args.packs)
    if not jobs:
        parser.exit(2, f"nothing written: no usable games in {args.packs}, which must hold the RiichiLab packs (.zip)\n")
    print(len(jobs), "usable games", flush=True)
    with Pool(args.procs) as pool:
        results = pool.map(one_game, jobs, chunksize=16)
    why = Counter()
    for r in results:
        why.update(r[-1])
    firsts = {game: suit for game, suit, *_ in results if suit}
    picked = [(game, s[0]) for game, s in firsts.items()]
    seconds = sorted((g for g, s in firsts.items() if len(s) > 1), key=lambda g: digest("paper28-suit2|" + g))
    picked += [(g, firsts[g][1]) for g in seconds[:max(0, SUIT_PROBLEMS - len(picked))]]
    sets = {"suit": picked, "three": [(game, three) for game, _, three, *_ in results if three is not None]}
    games = sorted({g for chosen in sets.values() for g, _ in chosen}, key=digest)
    number = {g: n + 1 for n, g in enumerate(games)}
    args.out.mkdir(parents=True, exist_ok=True)
    for name, chosen in sets.items():
        chosen.sort(key=lambda x: (number[x[0]], x[1][0], x[1][1]))
        write(args.out / f"{FILES[name]}.jsonl.gz",
              [{"id": n, "game": number[game], **problem} for n, (game, (_, _, problem)) in enumerate(chosen)])
        print(FILES[name], len(chosen), "problems")
    rows = {game: counts for game, *_, counts, _ in results if counts[0]}
    first = [rows.pop(game) for game, _ in sets["three"]]
    (args.out / COUNTS).write_text(json.dumps({"games": first + list(rows.values())}) + "\n",
                                                      encoding="utf-8")
    print("counts behind the limit:", [sum(x) for x in zip(*first, *rows.values())])
    for reason, n in sorted(why.items()):
        print(f"  {reason}: {n}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
