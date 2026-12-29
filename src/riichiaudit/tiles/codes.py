"""Tile codes shared by the whole package.

A physical tile code runs from 0 to 36: 0-33 are the 34 kinds (1m-9m, 1p-9p, 1s-9s, E S W N P F C) and 34-36 the red
fives 5mr, 5pr, 5sr.  A kind is a code from 0 to 33; ``BASE`` folds the red fives onto their kind.
"""

from __future__ import annotations

SUITS = "mps"
HONORS = "ESWNPFC"
TILES = tuple(f"{n}{s}" for s in SUITS for n in range(1, 10)) + tuple(HONORS) + ("5mr", "5pr", "5sr")
TILE_ID = {token: index for index, token in enumerate(TILES)}
BASE = (*range(34), 4, 13, 22)
SUPPLY = tuple(3 if n in (4, 13, 22) else 4 if n < 34 else 1 for n in range(37))
TILE_ORDER = tuple(2 * BASE[tile] + (tile >= 34) for tile in range(37))
YAOC = frozenset((0, 8, 9, 17, 18, 26, *range(27, 34)))


def _checked(tiles):
    """The codes as they are.  A negative one (the record tables write -1 for "no tile") would be read from the end of
    the lists below, as a red five."""
    if tiles and min(tiles) < 0:
        raise ValueError(f"{min(tiles)} is not a tile code")
    return tiles


def dora_tile(tile: int) -> int:
    """The dora kind shown by an indicator."""
    tile = BASE[_checked((tile,))[0]]
    if tile < 27:
        return tile - 8 if tile % 9 == 8 else tile + 1
    if tile < 31:
        return 27 if tile == 30 else tile + 1
    return 31 if tile == 33 else tile + 1


def base_counts(hand: list[int] | tuple[int, ...]) -> tuple[int, ...]:
    """Copies of each of the 34 kinds, red fives folded in."""
    counts = [0] * 34
    for tile in _checked(hand):
        counts[BASE[tile]] += 1
    return tuple(counts)


def physical_counts(tiles: list[int] | tuple[int, ...]) -> list[int]:
    """Copies of each of the 37 codes, red fives apart."""
    counts = [0] * 37
    for tile in _checked(tiles):
        counts[tile] += 1
    return counts


def bits(tiles) -> int:
    """Bit mask with one bit per number in ``tiles``."""
    mask = 0
    for tile in tiles:
        mask |= 1 << tile
    return mask


def iter_bits(mask: int):
    while mask:
        low = mask & -mask
        yield low.bit_length() - 1
        mask ^= low
