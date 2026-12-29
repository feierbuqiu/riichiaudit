"""A hand in furiten cannot win by ron: the recounts of open hands must not count its waiting tiles."""

import numpy as np
import pytest

pa = pytest.importorskip("pyarrow")
import pyarrow.parquet as pq  # noqa: E402

from riichiaudit.recounts import clue_ratios, eight_questions, supplement  # noqa: E402
from riichiaudit.recounts import common as C  # noqa: E402

NOBODY = frozenset()


def bits(*kinds):
    return sum(1 << k for k in kinds)


def moment(furiten, game="g", split="test"):
    """An open hand (pon of the red dragon) that waits on 3 and 6 of characters with 4-5, after seven discards."""
    river = np.full((4, 32), -1)
    river[0, :7] = [27, 28, 29, 30, 9, 17, 18]                       # winds, 1 and 9 of circles, 1 of bamboo
    melds = np.zeros((4, 4, 8), int)
    melds[:, :, 1:5] = -1
    melds[0, 0, :5] = [2, 33, 33, 33, -1]
    hand = np.zeros(34, int)
    for k in (3, 4, 10, 11, 12, 19, 20, 21, 24, 24):
        hand[k] += 1
    pay = np.zeros(34)
    pay[[2, 5]] = 1000
    return dict(game_id=game, source="ms_jade", split=split, seat=0, seat_wind=1, round_wind=0, is_dealer=False,
                after_call=False, discard_tsumogiri=True, n_open_melds=1, n_riichi_others=0, is_tenpai=True,
                n_markers=1, dora_markers=[30, -1, -1, -1, -1], river_len=[7, 0, 0, 0],
                river_tile=river.ravel().tolist(), river_flag=[0] * 128, melds=melds.ravel().tolist(),
                public_seen_n34=[0] * 34, hand_n34=hand.tolist(), yaku_ron_mask=bits(2, 5), furiten=furiten,
                ron_pay=pay.tolist())


def base(tmp_path, rows):
    (tmp_path / "open_samples").mkdir(parents=True)
    pq.write_table(pa.Table.from_pylist(rows), tmp_path / "open_samples" / "part-0000.parquet")
    return tmp_path


def lost(tmp_path, rows, exclude=NOBODY):
    _, _, q4 = eight_questions.open_part(base(tmp_path, rows), 0, exclude)
    return [sum(v[i] for v in q4.values()) for i in range(3)]          # unsafe tiles, points, tiles that deal in


def test_mask_alone_is_not_enough(tmp_path):
    t = pa.Table.from_pylist([moment(False), moment(True), moment(None)])
    assert C.ron_kinds(t).sum(1).tolist() == [2, 0, 2]                 # a missing value means: not in furiten


def test_expected_cost(tmp_path):
    assert lost(tmp_path / "a", [moment(False)]) == [27, 2000.0, 2]    # 34 kinds less the seven discarded
    assert lost(tmp_path / "b", [moment(True)]) == [27, 0.0, 0]        # same tiles, no win possible
    assert lost(tmp_path / "c", [moment(False), moment(True)]) == [54, 2000.0, 2]


def test_danger_by_melds(tmp_path):
    name = "no value tile shown, a terminal shown: value tile with 0 seen"
    out = supplement.open_part(base(tmp_path, [moment(False), moment(True)]), 0)[1]
    assert out[name] == [0, 0]                                         # the dragon is a value tile
    both = sum(clue_ratios.part(tmp_path, NOBODY, ("open hand", 0))[2][i].sum() for i in (1, 2))
    assert both == 2                                                   # 3 and 6 of the hand that is not in furiten


def test_games_left_out(tmp_path):
    rows = [moment(False), moment(False, game="h"), moment(False, split="disc")]
    assert lost(tmp_path / "a", rows)[2] == 4
    assert lost(tmp_path / "b", rows, frozenset({"h"}))[2] == 2
