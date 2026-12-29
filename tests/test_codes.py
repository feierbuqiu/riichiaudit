"""Tile codes: the dora after each indicator, red fives, and codes that are none."""

import pytest

from riichiaudit.tiles.codes import BASE, TILE_ID, TILES, base_counts, dora_tile, physical_counts


@pytest.mark.parametrize("indicator, dora", [("1m", "2m"), ("9m", "1m"), ("5pr", "6p"), ("4s", "5s"), ("9s", "1s"),
                                             ("E", "S"), ("N", "E"), ("P", "F"), ("C", "P")])
def test_dora_after_an_indicator(indicator, dora):
    assert dora_tile(TILE_ID[indicator]) == TILE_ID[dora]


def test_every_kind_is_the_dora_of_one_indicator():
    assert sorted(dora_tile(k) for k in range(34)) == list(range(34))


def test_counts_with_and_without_red_fives():
    hand = [TILE_ID[t] for t in ("5m", "5mr", "5m", "E")]
    assert base_counts(hand)[TILE_ID["5m"]] == 3 and sum(base_counts(hand)) == 4
    assert [TILES[i] for i, n in enumerate(physical_counts(hand)) if n] == ["5m", "E", "5mr"]
    assert [TILES[BASE[TILE_ID[t]]] for t in ("5mr", "5pr", "5sr")] == ["5m", "5p", "5s"]


@pytest.mark.parametrize("count", [base_counts, physical_counts, lambda tiles: dora_tile(tiles[0])])
def test_the_mark_for_no_tile_is_not_read_as_a_red_five(count):
    with pytest.raises(ValueError, match="not a tile code"):
        count([-1])
