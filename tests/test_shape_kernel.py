"""The Rust kernel for shanten and waits agrees with the calculation in pure Python.  Skipped without ``rustc``."""

import shutil
from random import Random

import pytest

if shutil.which("rustc") is None:
    pytest.skip("rustc is needed to compile the kernel", allow_module_level=True)
pytest.importorskip("mahjong")

from riichiaudit.logs.corpus import evcore  # noqa: E402
from riichiaudit.tiles import shape  # noqa: E402


def counts_of(tiles) -> bytes:
    counts = [0] * 34
    for tile in tiles:
        counts[tile] += 1
    return bytes(counts)


@pytest.mark.parametrize("melds", range(5))
def test_random_hands(melds):
    random = Random(melds)
    wall = [k for k in range(34) for _ in range(4)]
    low = [k for k in range(9) for _ in range(4)]                # one suit only: many tenpai hands
    for i in range(400):
        hand = counts_of(random.sample(low if i % 2 else wall, 13 - 3 * melds))
        assert shape.shape_and_waits(hand, melds) == tuple(evcore.shape_and_waits(hand, melds))


def test_wait_shapes():
    tenpai = counts_of([*range(0, 7), 9, 10, 11, 24, 25, 26])    # 1234567m 123p 789s waits on 1, 4 and 7, as a pair
    value, waits = shape.shape_and_waits(tenpai, 0)
    assert value == 0 and waits == 1 << 0 | 1 << 3 | 1 << 6
    assert shape.wait_shapes(tenpai, 0, waits)[1] == "tanki"
