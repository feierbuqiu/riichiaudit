"""The log repair on a small hand in the layout where the dealer starts with 14 tiles."""

import pytest

from riichiaudit.logs.normalize import detect_stream_format, normalize_game

DEALER = ["1m", "2m", "3m", "4p", "6p", "7p", "1s", "3s", "7s", "9s", "E", "S", "W", "5m"]
OTHER = ["5m", "5m", "1p", "2p", "3p", "8p", "8p", "2s", "4s", "6s", "N", "P", "F"]
FILL = ["9m", "9m", "9p", "9p", "C", "C", "E", "S", "W", "N", "P", "F", "8s"]


def game(events):
    start = {"type": "start_kyoku", "bakaze": "E", "dora_marker": "1p", "kyoku": 1, "honba": 0, "kyotaku": 0, "oya": 0,
             "scores": [25000] * 4, "tehais": [DEALER, OTHER, FILL, FILL]}
    return [{"type": "start_game", "names": ["a", "b", "c", "d"]}, start, *events, {"type": "end_kyoku"},
            {"type": "end_game"}]


def test_dealer_draw_claim_target_and_names():
    events = game([{"type": "dahai", "actor": 0, "pai": "5m", "tsumogiri": True},
                   {"type": "pon", "actor": 1, "pai": "5m", "consumed": ["5m", "5m"]},
                   {"type": "dahai", "actor": 1, "pai": "N", "tsumogiri": False},
                   {"type": "ryukyoku"}])
    assert detect_stream_format(events) == "B"
    out, meta = normalize_game(events)
    assert out[0]["names"] == ["P0", "P1", "P2", "P3"]
    assert len(out[1]["tehais"][0]) == 13 and out[2] == {"type": "tsumo", "actor": 0, "pai": "5m"}
    assert out[3]["tsumogiri"] is False
    assert out[4]["target"] == 0
    assert meta["stream_format"] == "B" and meta["kyoku_count"] == 1


def test_a_tile_not_in_hand_is_refused():
    events = game([{"type": "dahai", "actor": 0, "pai": "C", "tsumogiri": False}])
    with pytest.raises(ValueError):
        normalize_game(events)
