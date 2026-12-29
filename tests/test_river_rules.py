"""The rule checks let good records through and catch every known way of breaking them."""
from copy import deepcopy

import pytest

from riichiaudit.logs import river_rules as R

Q = ["?"] * 13


def T(a, p="?"):
    return dict(type="tsumo", actor=a, pai=p)


def D(a, p, f):
    return dict(type="dahai", actor=a, pai=p, tsumogiri=f)


START = dict(type="start_kyoku", bakaze="E", dora_marker="1m", kyoku=1, honba=0, kyotaku=0, oya=0,
             scores=[25000] * 4,
             tehais=[["2m", "3m", "4m", "2p", "3p", "4p", "2s", "3s", "4s", "E", "E", "S", "W"], Q, Q, Q])
GAME = [START, T(0, "N"), D(0, "N", False), T(1), D(1, "7p", True), T(2), D(2, "9s", False), T(3), D(3, "8m", True),
        T(0, "W"), D(0, "S", False), T(1), D(1, "1p", False), T(2), dict(type="reach", actor=2), D(2, "7s", False),
        dict(type="reach_accepted", actor=2), dict(type="pon", actor=3, target=2, pai="7s", consumed=["7s", "7s"]),
        D(3, "5p", False), T(0, "9p"), D(0, "9p", True), T(1), D(1, "6m", True), T(2), D(2, "9m", True), T(3),
        D(3, "8p", True), T(0, "C")]


def swap(events, i, j):
    out = deepcopy(events)
    out[i]["pai"], out[j]["pai"] = out[j]["pai"], out[i]["pai"]
    out[i]["tsumogiri"], out[j]["tsumogiri"] = out[j]["tsumogiri"], out[i]["tsumogiri"]
    return out


def changed(n, **kw):
    out = deepcopy(GAME)
    out[n].update(kw)
    return out


def test_good_stream_and_rewrites():
    assert R.check_stream(GAME, 0)["riichi"] == 1
    flat = R.flatten(GAME, 0)
    assert R.check_rewrite(GAME, flat, 0, "flags") == 4
    assert R.free_flags(GAME, 0) == [4, 6, 8, 12, 22, 26]
    R.check_rewrite(GAME, R.redraw(GAME, 0, lambda n, e, turn, opened: n % 4 == 0), 0, "flags")
    assert R.check_rewrite(GAME, GAME, 0, "flags") == 0
    assert R.check_rewrite(GAME, swap(GAME, 4, 12), 0, "order") == 2
    assert "*7s" in R.words(GAME)[2]


@pytest.mark.parametrize("seq", [
    changed(24, tsumogiri=False),          # hand cut after riichi
    changed(18, tsumogiri=True),           # tsumogiri right after a pon
    changed(22, pai="7s"),                 # a fifth copy
    changed(10, tsumogiri=True),           # the player's own flag changed
    changed(15, tsumogiri=True),           # the riichi tile changed
    changed(6, actor=1),                   # another player discards
    changed(6, won=True),                  # information from the future
    changed(3, pai="7p"),                  # another player's draw is visible
    changed(4, pai="8p"),                  # the tile changed
    GAME[:-1],                             # an event removed
])
def test_broken_flag_rewrites_are_caught(seq):
    with pytest.raises(R.RuleError):
        R.check_rewrite(GAME, seq, 0, "flags")


@pytest.mark.parametrize("seq", [swap(GAME, 6, 15), swap(GAME, 12, 22), swap(GAME, 6, 24)])
def test_broken_order_rewrites_are_caught(seq):
    with pytest.raises(R.RuleError):
        R.check_rewrite(GAME, seq, 0, "order")


def test_flattening_is_not_a_reorder():
    with pytest.raises(R.RuleError):
        R.check_rewrite(GAME, R.flatten(GAME, 0), 0, "order")


def test_events_after_the_decision_are_refused():
    with pytest.raises(R.RuleError):
        R.check_stream(GAME + [dict(type="hora", actor=1, target=0)], 0)


def test_dealer_may_discard_the_first_drawn_tile():
    """The standard mjai record writes the dealer's first draw, so discarding it (tsumogiri) is legal."""
    events = [START, T(0, "N"), D(0, "N", True), T(1), D(1, "7p", True)]
    R.check_stream(events, 0)
    assert R.free_flags(events, 1) == [2]


def test_dealer_first_discard_is_locked_for_logs_without_the_first_draw():
    events = [START, T(0, "N"), D(0, "N", True)]
    with pytest.raises(R.RuleError):
        R.check_stream(events, 0, dealer_first_hand_cut=True)
    dealer = [dict(START, oya=1), T(1), D(1, "7p", False), T(2), D(2, "9s", True), T(3), D(3, "8m", True), T(0, "W"),
              D(0, "S", False), T(1), D(1, "1p", True)]
    assert R.free_flags(dealer, 0, dealer_first_hand_cut=True) == [4, 6, 10]


def test_riichi_needs_a_draw():
    events = [START, T(0, "N"), D(0, "N", False), dict(type="reach", actor=2)]
    with pytest.raises(R.RuleError):
        R.check_stream(events, 0)
