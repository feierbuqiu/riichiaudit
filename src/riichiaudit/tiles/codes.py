"""Tile codes of the reading model and the counting model.

A physical tile code runs from 0 to 36: 0-33 are the 34 kinds (1m-9m, 1p-9p, 1s-9s, E S W N P F C) and 34-36 the red
fives 5mr, 5pr, 5sr.  A kind is a code from 0 to 33; ``BASE`` folds the red fives onto their kind.
"""

from __future__ import annotations

SUITS = "mps"
HONORS = "ESWNPFC"
TILES = tuple(f"{n}{s}" for s in SUITS for n in range(1, 10)) + tuple(HONORS) + ("5mr", "5pr", "5sr")
TILE_ID = {token: index for index, token in enumerate(TILES)}
BASE = (*range(34), 4, 13, 22)
