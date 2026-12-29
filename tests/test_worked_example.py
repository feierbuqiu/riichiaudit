"""The worked example of Appendix H gives the numbers of Table H2."""

import pytest

from riichiaudit.recounts import worked_example

TABLE = {"5m": (2, 13.6, 13.1), "4s": (2, 13.6, 9.0), "6p": (1, 7.3, 7.8), "1m": (1, 7.3, 4.5), "8s": (0, None, 3.5),
         "E": (0, 2.3, 0.7)}


def test_table_h2():
    suji, tiles = worked_example.read()
    assert len(suji) == 11
    for name, (on, rule, share) in TABLE.items():
        x = tiles[name]
        assert x["suji"] == on
        assert x["rule"] is None if rule is None else round(x["rule"], 1) == rule
        assert x["share"] == pytest.approx(share, abs=0.05)


def test_hand_after_counts_copies_claims_and_red_fives():
    events = [{"type": "start_kyoku", "tehais": [["1m", "1m", "5pr", "6p", "E"]]},
              {"type": "tsumo", "actor": 0, "pai": "1m"},
              {"type": "dahai", "actor": 0, "pai": "1m", "tsumogiri": False},
              {"type": "dahai", "actor": 3, "pai": "4p", "tsumogiri": True},
              {"type": "chi", "actor": 0, "target": 3, "pai": "4p", "consumed": ["5pr", "6p"]},
              {"type": "dahai", "actor": 0, "pai": "E", "tsumogiri": False}]
    hand = worked_example.hand_after(events, 0)
    assert {k: v for k, v in hand.items() if v} == {0: 2}
