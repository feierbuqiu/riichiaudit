"""The run of drawn tiles discarded at once, counted on one invented hand."""

import pytest

pa = pytest.importorskip("pyarrow")
import pyarrow.parquet as pq  # noqa: E402

from riichiaudit.recounts import tsumogiri_run as R  # noqa: E402

DISCARDS = 13


def seat(number, open_melds, drawn, tenpai, accepted=None, game="g", split="test"):
    return dict(game_id=game, source="ms_jade", split=split, kyoku_idx=0, seat=number, riichi_accept_event_idx=accepted,
                d_event_idx=[10 * i + number for i in range(1, DISCARDS + 1)], d_tsumogiri=drawn, d_tenpai=tenpai,
                d_n_open_melds=[open_melds] * DISCARDS)


def table(tmp_path, rows):
    path = tmp_path / "part-0000.parquet"
    types = pa.schema([("game_id", pa.string()), ("source", pa.string()), ("split", pa.string()),
                       ("kyoku_idx", pa.int16()), ("seat", pa.int8()), ("riichi_accept_event_idx", pa.int32()),
                       ("d_event_idx", pa.list_(pa.int32())), ("d_tsumogiri", pa.list_(pa.bool_())),
                       ("d_tenpai", pa.list_(pa.bool_())), ("d_n_open_melds", pa.list_(pa.int8()))])
    pq.write_table(pa.Table.from_pylist(rows, schema=types), path)
    return path


def hand(**options):
    no = [False] * DISCARDS
    drawn = [False] * 9 + [True, True, False, True]                 # runs at discards 10 to 13: 1, 2, 0, 1
    tenpai = [False] * 10 + [True, True, True]                      # tenpai from the 11th discard
    return [seat(3, 0, no, no, **options), seat(0, 1, drawn, tenpai, **options),
            seat(1, 0, no, no, accepted=105, **options), seat(2, 0, no, no, **options)]


def cells(counts):
    return counts["ms_jade"].reshape(R.SHAPE).sum(0)                # riichi, melds, band, run, tenpai


def test_run_riichi_and_melds(tmp_path):
    c = cells(R.one(table(tmp_path, hand())))
    assert c.sum() == 10                                            # one open hand, discards 4 to 13
    assert c[0, 0, 0, 0, 0] == c[0, 0, 1, 0, 0] == 3                # discards 4-6 and 7-9: from the hand, not tenpai
    assert c[0, 0, 2, 1, 0] == 1                                    # 10th discard, event 100: before the riichi
    assert c[1, 0, 2, 2, 1] == c[1, 0, 2, 0, 1] == 1                # 11th and 12th: after it, runs of 2 and 0
    assert c[1, 0, 3, 1, 1] == 1                                    # 13th: a new run


def test_only_test_games_that_are_not_excluded(tmp_path):
    rows = hand() + hand(game="h") + hand(game="i", split="disc")
    assert cells(R.one(table(tmp_path, rows))).sum() == 20
    assert cells(R.one(table(tmp_path, rows), exclude=frozenset({"h"}))).sum() == 10
