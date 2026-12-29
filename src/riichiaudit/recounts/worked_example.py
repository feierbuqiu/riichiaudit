"""The worked example of Appendix H of the tile-reading paper: a constructed position, read by the rule of Section 4.1
and by the wait-pattern counting model.

    python -m riichiaudit.recounts.worked_example

Reads ``counting_model/example.json`` and ``counting_model/parameters.json`` and prints, for every tile in the
observer's hand that is not certain to be safe, the number of remaining suji on which it lies, the danger by the rule
(150, 100, 90 or 80 divided by the number of remaining suji; 50 or 25 for an honour of which one or two copies are
visible) and its share in the counting model, all in per cent.  NumPy only.
"""

from __future__ import annotations

import json
from collections import Counter
from pathlib import Path

import numpy as np

from riichiaudit.reader import view
from riichiaudit.benchmark import wait_patterns as B

EXAMPLE = B.PARAMETERS.with_name("example.json")
KINDS = {f"{n + 1}{s}": 9 * i + n for i, s in enumerate("mps") for n in range(9)}
KINDS.update({c: 27 + i for i, c in enumerate("ESWNPFC")})
SUJI = [(9 * s + a, 9 * s + a + 3) for s in range(3) for a in range(6)]


def rule(kind: int, on: int, remaining: int, visible: int) -> float | None:
    """The danger in per cent by the formulas of Section 4.1, for tiles on a remaining suji and unseen honours."""
    if kind >= 27:
        numerator = {1: 50, 2: 25}.get(visible)
    elif on == 0:
        numerator = None
    else:
        rank = kind % 9 + 1
        numerator = 150 if on == 2 else 80 if rank in (1, 4, 5, 6, 9) else 90 if rank in (2, 8) else 100
    return None if numerator is None else numerator / remaining


def hand_after(events: list[dict], me: int) -> Counter:
    """The concealed tiles of a player after the last event, counted by kind; red fives count as fives."""
    kind = lambda tile: KINDS[tile.rstrip("r")]
    hand = Counter(kind(t) for t in events[0]["tehais"][me])
    for event in events[1:]:
        if event.get("actor") != me:
            continue
        if event["type"] == "tsumo":
            hand[kind(event["pai"])] += 1
        elif event["type"] in ("dahai", "kakan"):
            hand[kind(event["pai"])] -= 1
        elif event["type"] in ("chi", "pon", "daiminkan", "ankan"):
            hand.subtract(kind(t) for t in event["consumed"])
    return hand


def read(path: Path = EXAMPLE) -> tuple[list[str], dict[str, dict]]:
    """The remaining suji, and for each tile in the hand that is not certain to be safe what the program prints."""
    data = json.loads(path.read_text(encoding="utf-8"))
    me, them = data["observer"], (data["riichi_player"] - data["observer"]) % 4 - 1
    q = view.pack([view.look(data["events"], me, view.ROOMS["jade"])])
    share = B.Book.published("riichi").share(*B.features(q, np.array([them]), "riichi"))[0]
    safe = [(int(q["gen"][0, k]) >> them) & 1 == 1 for k in range(34)]
    visible = q["vis"][0]
    live = [(a, b) for a, b in SUJI
            if not safe[a] and not safe[b] and visible[a + 1] < 4 and visible[a + 2] < 4]
    names = {k: n for n, k in KINDS.items()}
    out = {}
    for k, copies in sorted(hand_after(data["events"], me).items()):
        if copies > 0 and not safe[k]:
            on = sum(k in pair for pair in live)
            out[names[k]] = {"suji": on, "rule": rule(k, on, len(live), int(visible[k])),
                             "share": 100 * float(share[k])}
    return [f"{names[a]}-{names[b]}" for a, b in live], out


def main():
    suji, tiles = read()
    print(len(suji), "suji remain:", ", ".join(suji))
    print(f"{'tile':<6}{'on suji':>8}{'rule, %':>9}{'share, %':>10}")
    for name, x in tiles.items():
        danger = "-" if x["rule"] is None else f"{x['rule']:.1f}"
        print(f"{name:<6}{x['suji']:>8}{danger:>9}{x['share']:>10.1f}")


if __name__ == "__main__":
    main()
