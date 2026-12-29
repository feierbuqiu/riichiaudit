"""Shared pieces of the recounts: tile codes, the base tables, a tenpai test and the safety classes.

Nothing here comes from the rest of the package: the recounts are meant to be independent second counts.
"""

from __future__ import annotations

import argparse
import json
from functools import lru_cache
from pathlib import Path

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq

# physical tile code 0..36 -> kind 0..33 (34..36 are the red fives); the last entry keeps -1 as -1
KIND = np.array(list(range(34)) + [4, 13, 22, -1], dtype=np.int64)
ROOMS = {"ms_jade": "Jade", "ms_throne": "Throne"}          # other room labels are printed as they are
RESULTS = Path(__file__).resolve().parents[3] / "recounts" / "results"


def room_name(source: str) -> str:
    return ROOMS.get(source, source)


def arguments(doc: str, parts: int, procs: int = 8, argv=None, extra=()) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=doc, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--base", type=Path, required=True,
                        help="folder with seat_history/, riichi_samples/, open_samples/ and kyoku_summary.parquet")
    parser.add_argument("--parts", type=int, default=parts,
                        help=f"part files used from each half of the files (default {parts}; fewer is a trial run)")
    parser.add_argument("--procs", type=int, default=procs)
    parser.add_argument("--out", type=Path, default=Path("."), help="folder for the result file")
    for flags, options in extra:
        parser.add_argument(*flags, **options)
    return parser.parse_args(argv)


def part_file(base: Path, table: str, piece: int) -> Path:
    return base / table / f"part-{piece:04d}.parquet"


EXCLUDE = (["--exclude"], dict(type=Path, help="game ids to leave out, one per line"))


def excluded(args: argparse.Namespace) -> frozenset:
    return frozenset(args.exclude.read_text(encoding="utf-8").split()) if args.exclude else frozenset()


def test_rows(base: Path, table: str, piece: int, columns, exclude: frozenset = frozenset()) -> pa.Table:
    """The test rows of one part file, without the games named in ``exclude``."""
    t = pq.read_table(part_file(base, table, piece), columns=list(dict.fromkeys(["game_id", *columns])),
                      filters=[("split", "=", "test")])
    return t.filter(pa.array([g not in exclude for g in t["game_id"].to_pylist()])) if exclude else t


def ron_kinds(t: pa.Table, mask: str = "yaku_ron_mask") -> np.ndarray:
    """[rows, 34]: the kinds on which the hand can win by ron.

    ``yaku_ron_mask`` marks the waiting tiles that give a yaku, also for a hand in furiten, which cannot win on any of
    them; such hands are removed here. For a riichi, which is a yaku for every waiting tile, pass ``wait_mask``.
    """
    w = t[mask].to_numpy().astype(np.uint64)
    wins = ((w[:, None] >> np.arange(34, dtype=np.uint64)) & np.uint64(1)).astype(bool)
    return wins & ~t["furiten"].combine_chunks().fill_null(False).to_numpy(zero_copy_only=False).astype(bool)[:, None]


def number_of_parts(base: Path, table: str = "seat_history") -> int:
    return len(sorted((base / table).glob("part-*.parquet")))


def halves(n: int) -> list[range]:
    """The part files of the first room come first, those of the second room after them."""
    return [range(0, n // 2), range(n // 2, n)]


def spread(part_range: range, k: int) -> list[int]:
    """k part numbers spread evenly over a range, leaving out both ends."""
    return [part_range[int(i)] for i in np.linspace(0, len(part_range) - 1, k + 2)[1:-1]]


def opening_dora(base: Path, piece: int) -> dict:
    """(game, hand) -> kind of the first dora indicator, from the matching row group of kyoku_summary."""
    path = base / "kyoku_summary.parquet"
    if not path.exists():
        path = base.parent / "kyoku_summary.parquet"
    rows = pq.ParquetFile(path).read_row_group(piece, columns=["game_id", "kyoku_idx", "opening_dora"]).to_pylist()
    return {(x["game_id"], x["kyoku_idx"]): int(KIND[x["opening_dora"]]) for x in rows}


def dora_of(k: int) -> int:
    """The kind that an indicator of kind k makes dora."""
    if k < 27:
        return k // 9 * 9 + (k % 9 + 1) % 9
    if k < 31:
        return 27 + (k - 27 + 1) % 4
    return 31 + (k - 31 + 1) % 3


def write(out: Path, name: str, report: dict, full: bool) -> None:
    """Full runs write name.json, trial runs name_trial.json."""
    out.mkdir(parents=True, exist_ok=True)
    path = out / (name + ("" if full else "_trial") + ".json")
    path.write_text(json.dumps(report, indent=1) + "\n", encoding="utf-8", newline="\n")
    print(json.dumps(report, indent=1))


# ---------- a tenpai test written for the recounts: groups and one pair ----------
@lru_cache(maxsize=None)
def split_suit(counts: tuple, honor: bool) -> tuple[bool, bool]:
    """For the counts of one suit (or the honours): (splits completely into groups, into groups and one pair)."""
    if sum(counts) == 0:
        return True, False
    i = next(x for x in range(len(counts)) if counts[x])
    groups = pair = False
    if counts[i] >= 3:
        d = list(counts)
        d[i] -= 3
        a, b = split_suit(tuple(d), honor)
        groups |= a
        pair |= b
    if counts[i] >= 2:
        d = list(counts)
        d[i] -= 2
        a, _ = split_suit(tuple(d), honor)
        pair |= a
    if not honor and i + 2 < len(counts) and counts[i + 1] and counts[i + 2]:
        d = list(counts)
        d[i] -= 1
        d[i + 1] -= 1
        d[i + 2] -= 1
        a, b = split_suit(tuple(d), honor)
        groups |= a
        pair |= b
    return groups, pair


def _suits(hand) -> list[tuple]:
    return [tuple(hand[0:9]), tuple(hand[9:18]), tuple(hand[18:27]), tuple(hand[27:34])]


def is_complete(hand) -> bool:
    """34 counts that split into groups and exactly one pair."""
    split = [split_suit(part, s == 3) for s, part in enumerate(_suits(hand))]
    return any(split[x][1] and all(split[y][0] for y in range(4) if y != x) for x in range(4))


def tenpai(hand) -> bool:
    """Whether some one tile completes a hand of 3a + 1 tiles (regular form)."""
    part = _suits(hand)
    now = [split_suit(part[s], s == 3) for s in range(4)]
    for s in range(4):
        rest = [now[x] for x in range(4) if x != s]
        all_groups = all(r[0] for r in rest)
        one_pair = any(rest[x][1] and all(rest[y][0] for y in range(3) if y != x) for x in range(3))
        if not (all_groups or one_pair):
            continue
        for i in range(len(part[s])):
            if part[s][i] >= 4:
                continue
            d = list(part[s])
            d[i] += 1
            groups, pair = split_suit(tuple(d), s == 3)
            if (pair and all_groups) or (groups and one_pair):
                return True
    return False


def claim_to_tenpai(hand, k: int, can_chi: bool) -> tuple[bool, bool, bool]:
    """Can the player claim the discarded kind k and then discard into tenpai?  Returns (pon possible, chi possible,
    some claim leads to tenpai); claims that leave only forbidden discards do not count."""
    pon = hand[k] >= 2
    ways = []                                     # (tiles used from the hand, kinds that may not be discarded next)
    if pon:
        ways.append(((k, k), (k,)))
    chi = False
    if can_chi and k < 27:
        n = k % 9
        for a, b in ((-2, -1), (-1, 1), (1, 2)):
            if 0 <= n + a and n + b <= 8 and 0 <= n + b and n + a <= 8:
                if hand[k + a] and hand[k + b]:
                    ban = [k]
                    if (a, b) == (-2, -1) and n >= 3:
                        ban.append(k - 3)
                    if (a, b) == (1, 2) and n <= 5:
                        ban.append(k + 3)
                    h = list(hand)
                    h[k + a] -= 1
                    h[k + b] -= 1
                    if any(h[x] and x not in ban for x in range(34)):
                        chi = True
                        ways.append(((k + a, k + b), tuple(ban)))
    if pon:
        h = list(hand)
        h[k] -= 2
        if not any(h[x] and x != k for x in range(34)):
            pon = False
            ways = [w for w in ways if w[0] != (k, k)]
    ok = False
    for used, ban in ways:
        h = list(hand)
        for u in used:
            h[u] -= 1
        for d in range(34):
            if h[d] and d not in ban:
                h[d] -= 1
                if tenpai(h):
                    ok = True
                h[d] += 1
                if ok:
                    break
        if ok:
            break
    return pon, chi, ok


def safety(k: int, passed: set, own: set, seen: list) -> str:
    """Safety class of a discard of kind k: genbutsu, honour (unseen or seen), suji, or no-suji by number.
    passed: kinds safe against every player concerned; own: that player's discards; seen: visible copies."""
    if k in passed:
        return "genbutsu"
    if k >= 27:
        return "honor_unseen" if seen[k] == 0 else "honor_seen"
    n = k % 9 + 1
    if n in (4, 5, 6):
        suji = (k - 3 in own) and (k + 3 in own)
    else:
        suji = (n > 3 and k - 3 in own) or (n < 7 and k + 3 in own)
    if suji:
        return "suji"
    return "no_suji_1289" if n in (1, 2, 8, 9) else ("no_suji_37" if n in (3, 7) else "no_suji_456")
