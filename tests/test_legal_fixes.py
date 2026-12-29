"""Two faults that used to go unnoticed: an extended quad right after a pon, and a value check that was silently
skipped."""

import pytest

pytest.importorskip("riichienv")
pytest.importorskip("mahjong")

from riichiaudit.logs.legal import counterfactual as cf
from riichiaudit.logs.legal import values
from riichiaudit.logs.legal.rules import Record, deck_tokens, parse_tiles, replay


def make_record(hands, draws, rinshan, events, decision):
    """A record from the hands of seats 0-2, the live-wall draws in order, the kan replacement tiles and the events."""
    rest = deck_tokens()
    for tok in [t for h in hands for t in h] + draws + rinshan:
        rest.remove(tok)
    h3, rest = rest[:13], rest[13:]
    live = draws + rest[:70 - len(draws)]
    rest = rest[70 - len(draws):]
    dead = rinshan + rest[:14 - len(rinshan)]
    meta = {"bakaze": "E", "kyoku": 1, "honba": 0, "kyotaku": 0, "oya": 0, "scores": [25000] * 4}
    return Record(meta, [list(h) for h in hands] + [h3], live, dead, events, decision)


def test_added_kan_right_after_a_pon_is_illegal():
    hands = [parse_tiles("1m234567889p234s"), parse_tiles("111m99p1234567z8s"), parse_tiles("9p123456789s123z")]
    events = [
        {"type": "tsumo", "actor": 0, "pai": "5m"},
        {"type": "dahai", "actor": 0, "pai": "1m", "tsumogiri": False},
        {"type": "pon", "actor": 1, "target": 0, "pai": "1m", "consumed": ["1m", "1m"]},
        {"type": "dahai", "actor": 1, "pai": "E", "tsumogiri": False},
        {"type": "tsumo", "actor": 2, "pai": "6m"},
        {"type": "dahai", "actor": 2, "pai": "9p", "tsumogiri": False},
        {"type": "pon", "actor": 1, "target": 2, "pai": "9p", "consumed": ["9p", "9p"]},
        {"type": "kakan", "actor": 1, "pai": "1m", "consumed": ["1m", "1m", "1m"]},   # no draw before this kan
        {"type": "tsumo", "actor": 1, "pai": "7m"},
        {"type": "dahai", "actor": 1, "pai": "7m", "tsumogiri": True},
    ]
    record = make_record(hands, ["5m", "6m"], ["7m"], events, {"seat": 2, "kind": "discard"})
    _, violations = replay(record, check_decision=False)
    assert [(v.code, v.event) for v in violations] == [("HISTORY_TURN_ORDER", 7)]
    # the same history with the kan made after a draw is legal
    events[7:] = [{"type": "dahai", "actor": 1, "pai": "S", "tsumogiri": False},
                  {"type": "tsumo", "actor": 2, "pai": "7m"},
                  {"type": "dahai", "actor": 2, "pai": "7m", "tsumogiri": True},
                  {"type": "tsumo", "actor": 3, "pai": "8m"},
                  {"type": "dahai", "actor": 3, "pai": "8m", "tsumogiri": True},
                  {"type": "tsumo", "actor": 0, "pai": "9m"},
                  {"type": "dahai", "actor": 0, "pai": "9m", "tsumogiri": True},
                  {"type": "tsumo", "actor": 1, "pai": "4m"},
                  {"type": "kakan", "actor": 1, "pai": "1m", "consumed": ["1m", "1m", "1m"]},
                  {"type": "tsumo", "actor": 1, "pai": "3m"},
                  {"type": "dahai", "actor": 1, "pai": "3m", "tsumogiri": True}]
    record = make_record(hands, ["5m", "6m", "7m", "8m", "9m", "4m"], ["3m"], events, {"seat": 2, "kind": "discard"})
    _, violations = replay(record, check_decision=False)
    assert violations == []


def tenpai_record():
    hands = [parse_tiles("234m567p234s678s5m"), parse_tiles("1234567z12p123s4p"), parse_tiles("13579p13579s123m")]
    events = [{"type": "tsumo", "actor": 0, "pai": "9m"}]
    return make_record(hands, ["9m"], [], events, {"seat": 0, "kind": "discard"})


def test_values_of_a_tenpai_hand_are_computed():
    record = tenpai_record()
    snapshot, violations = replay(record)
    assert violations == []
    found = cf.tenpai_values(record, snapshot)
    # tenpai discards of tile types 1 (2m), 4 (5m) and 8 (9m).  Keeping 9m gives a hand without yaku; discarding it
    # gives an all-simples dealer hand of 1 han, 2000 points.  Value per type: [lowest han, lowest ron points].
    assert found == {"1": [0, 0], "4": [0, 0], "8": [1, 2000]}


def test_value_check_fails_loudly(monkeypatch):
    record = tenpai_record()
    snapshot, _ = replay(record)

    def broken(*args, **kwargs):
        raise RuntimeError("value calculator unavailable")

    monkeypatch.setattr(values, "dama_values", broken)
    with pytest.raises(RuntimeError):
        cf.tenpai_values(record, snapshot)
