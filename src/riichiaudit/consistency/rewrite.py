"""The two ways of rewriting a position, given as mjai events.

* ``swap_suits``: every character tile trades places with the circle tile of the same number, in hands, draws, discards,
  claims and dora indicators; seats, winds and scores stay.  The right answer stays the same.
* ``exchange``: the last turn rotation before the observer draws is three forced discards of drawn tiles (all three
  opponents are in riichi); the tiles of the next player and of the player across trade places.  Every hand and every
  wait stays the same; Section 2.2 of the paper shows how far a correct danger value may change.

Both are their own inverse.  ``mask`` hides what the observer cannot see.
"""

from __future__ import annotations

KINDS = tuple(f"{n % 9 + 1}{'mps'[n // 9]}" for n in range(27)) + tuple("ESWNPFC")
TILES = KINDS + ("5mr", "5pr", "5sr")  # 37 tile codes
MIRROR = {t: t.translate(str.maketrans("mp", "pm")) for t in TILES}
MIRROR["?"] = "?"


def swap_suits(events: list[dict]) -> list[dict]:
    out = []
    for event in events:
        d = dict(event)
        for key in ("pai", "dora_marker"):
            if key in d:
                d[key] = MIRROR[d[key]]
        if "consumed" in d:
            d["consumed"] = [MIRROR[t] for t in d["consumed"]]
        if "tehais" in d:
            d["tehais"] = [[MIRROR[t] for t in hand] for hand in d["tehais"]]
        out.append(d)
    return out


def exchange(events: list[dict], end: int | None = None) -> list[dict]:
    """``end``: index of the observer's draw (the last event by default).  The six events before it are the draws and
    discards of the next player, the player across and the previous player."""
    end = len(events) - 1 if end is None else end
    a = end - 6
    out = list(events)
    for i in range(4):  # the draw and discard of the first two players trade their tiles
        out[a + i] = dict(events[a + i], pai=events[a + (i + 2) % 4]["pai"])
    return out


#: The fields of an event that enter a problem; anything else in a record (names, times, notes) is left out.
FIELDS = frozenset(("type", "actor", "target", "pai", "consumed", "tsumogiri", "bakaze", "kyoku", "honba", "kyotaku",
                    "oya",
                    "scores", "tehais", "dora_marker"))


def mask(events: list[dict], seat: int) -> list[dict]:
    """The events as ``seat`` sees them: other players' starting hands and draws written "?", and only the fields in
    ``FIELDS``."""
    out = []
    for event in events:
        d = {k: v for k, v in event.items() if k in FIELDS}
        if d["type"] == "start_kyoku":
            d["tehais"] = [hand if s == seat else ["?"] * 13 for s, hand in enumerate(d["tehais"])]
        elif d["type"] == "tsumo" and d["actor"] != seat:
            d["pai"] = "?"
        out.append(d)
    return out
