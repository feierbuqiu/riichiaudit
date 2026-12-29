"""Does a clue move only one kind of wait?

    python -m riichiaudit.recounts.clue_sides

Reads ``recounts/results/clue_multipliers.json``, the multipliers of the clues fitted together (33 behind a riichi; 31
for open hands, with one empty column; for two-sided and gukei waits, with 99% intervals, in both rooms), and counts the
clues that are clear in both rooms (interval without 1 and a change of at least 5%): how many move only two-sided waits,
only gukei waits, or both, in the same or in opposite directions.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from riichiaudit.recounts import common as C

NAMES = {"riichi": ["early discard", "riichi tile from hand", "riichi tile drawn"],
         "open": ["early discard", "last hand discard", "last hand discard, then tsumogiri"]}
SINGLE = {"riichi": ["riichi on the drawn tile", "riichi tile an honour from hand"],
          "open": ["terminals shown, no value tile", "(unused)"]}


def side(table: dict, kind_of_wait: str, i: int) -> int:
    """1 more waits, -1 fewer, 0 unclear; clear means in both rooms."""
    values = [table[room][kind_of_wait][i] for room in table]
    if any(v is None or v[0] is None for v in values):
        return 0
    up = all(v[1] > 1 and v[0] >= 1.05 for v in values)
    down = all(v[2] < 1 and v[0] <= .95 for v in values)
    return 1 if up else -1 if down else 0


def count(multipliers: dict) -> dict:
    out = {}
    for kind in ("riichi", "open"):
        names = ([f"{a}, {g} away" for a in NAMES[kind] for g in range(1, 9)] + SINGLE[kind]
                 + multipliers["extra_clues"][kind])
        table = multipliers[kind]
        if len(names) != len(table["Jade"]["two_sided"]):
            raise ValueError("the table has another number of clues")
        rows = []
        for i, name in enumerate(names):
            a, b = side(table, "two_sided", i), side(table, "gukei", i)
            if not (a or b):
                continue
            which = ("both, same direction" if a * b > 0 else "both, opposite directions" if a * b < 0
                     else "only two-sided" if a else "only gukei")
            rows.append({"clue": name, "two_sided": [round(table[r]["two_sided"][i][0], 2) for r in table],
                         "gukei": [round(table[r]["gukei"][i][0], 2) for r in table], "side": which})
        sides = {key: sum(x["side"] == label for x in rows) for key, label in
                 (("only_two_sided", "only two-sided"), ("only_gukei", "only gukei"),
                  ("both_same_direction", "both, same direction"), ("both_opposite", "both, opposite directions"))}
        out[kind] = {"clear_clues": len(rows), **sides, "table": rows}
    return out


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--multipliers", type=Path, default=C.RESULTS / "clue_multipliers.json")
    parser.add_argument("--out", type=Path, default=Path("."))
    args = parser.parse_args(argv)
    result = count(json.loads(args.multipliers.read_text(encoding="utf-8")))
    C.write(args.out, "clue_sides", result, full=True)


if __name__ == "__main__":
    main()
