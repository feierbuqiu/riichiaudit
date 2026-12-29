"""Tests of the legal counterfactual builder and validator (needs the ``logs`` extra: mahjong and riichienv).

What is checked
---------------
* tile notation, the 136-tile deck and the god-view record model;
* the validator accepts every position RiichiEnv self-play produces (chi / pon / riichi included), both with the
  pure-Python replay and with RiichiEnv itself replaying the whole history;
* constraint 1: more than four copies of a tile, inconsistent red fives and missing tiles are always caught;
* constraint 3: histories broken in any of ~a dozen ways (discard not in hand, draw not matching the wall, turn
  order, riichi without tenpai / after hand changes / without points, chi from the wrong seat, kuikae, ...) are always
  caught - mutations are built so that each one is illegal by construction;
* constraints 2 and 4: a counterfactual that changes anything else the decider can see, or flips a second
  predicate, is always caught; every constructor flips exactly its target predicate;
* every target predicate (dangerous tile -> genbutsu and back, dora +-1 by red-five swap and by indicator, points,
  riichi turn, plus visible count, turn shift and dealer flip) has its own group of cases, and every legal
  counterfactual built passes the full validator (replay + mahjong library + RiichiEnv).
"""

from __future__ import annotations

import collections
import random
import unittest

import pytest

pytest.importorskip("riichienv")
pytest.importorskip("mahjong")

from riichiaudit.logs.legal import counterfactual as cf
from riichiaudit.logs.legal.build import build_scene
from riichiaudit.logs.legal.counterfactual import (
    EditRecord,
    Infeasible,
    assert_legal_state,
    check_state,
    describe_state,
    predicate_vector,
)
from riichiaudit.logs.legal.engine_check import riichienv_replay_check
from riichiaudit.logs.legal.rules import (
    IllegalStateError,
    Record,
    deck_tokens,
    format_tiles,
    layout_violations,
    parse_tiles,
    plain_token,
    replay,
    safe_types_against,
    shanten_of_counts,
    counts34,
    tok_type,
    to_mjai_events,
)
from riichiaudit.logs.legal.scene import selfplay_decision_records

# --------------------------------------------------------------------------------------
# shared fixtures
# --------------------------------------------------------------------------------------

_NATURAL: list[Record] | None = None


def natural_records() -> list[Record]:
    """About 400 seeded RiichiEnv self-play positions (all four dealers, riichi and claims included)."""
    global _NATURAL
    if _NATURAL is None:
        out: list[Record] = []
        for seed in range(1, 100):
            out.extend(selfplay_decision_records(seed, max_records=5, oya=seed % 4))
        _NATURAL = out
    return _NATURAL


def codes(violations) -> set[str]:
    return {v.code for v in violations}


SCENE_SPEC = {
    "round": {"bakaze": "E", "kyoku": 2, "oya": 1},
    "scores": [25000, 25000, 25000, 25000],
    "dora": "4m",
    "decider": 2,
    "kind": "discard",
    "hands": {
        0: "234m456p345s77s78p",
        2: "1m4m5m0p3p6p2s3s5s6s8s1z9s9s",
    },
    "draw": "9s",
    "ponds": {
        1: "1z 9p 3m* 4z* 7p 6z* 2p 9m",
        2: "5z 9s 1p 8m* 2z 6s 4s*",
        3: "7z 1m 6p* 9p 3s 5z* 2m",
        0: "9m 1p 3z* 8s 2s* 4p 9p*",
    },
    "riichi": {0: 5},
    "seed": 3,
}


def scene() -> Record:
    return build_scene(SCENE_SPEC)


# hand-written scenes used by a few cases; "?" is a filler discard
SPECS = {
    "dealer_riichi": {"round": {"bakaze": "E", "kyoku": 3, "oya": 2}, "scores": [25500, 24800, 25100, 24600],
                      "dora": "3z", "decider": 3, "kind": "discard",
                      "hands": {2: "123m456m789s22p78p", 3: "234m567p999s11p45s5m"}, "draw": "5m",
                      "ponds": {0: "? ? ? ? ? ? ? ?", 1: "? ? ? ? ? ? ? ?", 2: "1p 9m 2z 8s 4z 1z 7z 6z* 8m*",
                                3: "? ? ? ? ? ? ? ?"}, "riichi": {2: 6}, "seed": 9},
    "all_last_call": {"round": {"bakaze": "S", "kyoku": 4, "oya": 3}, "scores": [29000, 27500, 25500, 18000],
                      "dora": "7p", "decider": 1, "kind": "call_response", "offered_by": 0,
                      "hands": {1: "23m8m456p678p34s55s"},
                      "ponds": {0: "? ? ? ? ? ? 4m", 1: "? ? ? ? ? ?", 2: "? ? ? ? ? ?", 3: "? ? ? ? ? ? ?"},
                      "seed": 21},
    "early_call": {"round": {"bakaze": "E", "kyoku": 2, "oya": 1}, "scores": [25300, 24900, 25100, 24700],
                   "dora": "6m", "decider": 2, "kind": "call_response", "offered_by": 1,
                   "hands": {2: "234678m1345568p"},
                   "ponds": {1: "? ? ? 7p", 2: "? ? ?", 3: "? ? ?", 0: "? ? ?"}, "seed": 23},
    "indicator": {"round": {"bakaze": "E", "kyoku": 1, "oya": 0}, "scores": [25300, 24900, 25100, 24700],
                  "dora": "5p", "decider": 1, "kind": "discard",
                  "hands": {3: "123456m789p99s34s", 1: "12489m269p1489s35z"}, "draw": "5z",
                  "ponds": {0: "? ? ? ? ? ? ? ? ?", 1: "? ? ? ? ? ? ? ?", 2: "? ? ? ? ? ? ? ?",
                            3: "1z 7m 7p 6s 2z 5p 4z 6z*"}, "riichi": {3: 6}, "seed": 61},
    "dealer_call": {"round": {"bakaze": "E", "kyoku": 2, "oya": 1}, "scores": [25300, 24900, 25100, 24700],
                    "dora": "6m", "decider": 1, "kind": "call_response", "offered_by": 0,
                    "hands": {1: "234678m1345568p"},
                    "ponds": {1: "? ? ? ?", 2: "? ? ? ?", 3: "? ? ? ?", 0: "? ? ? 7p"}, "seed": 71},
}


# --------------------------------------------------------------------------------------
# notation and deck
# --------------------------------------------------------------------------------------


class NotationTests(unittest.TestCase):
    def test_tenhou_notation_round_trip(self):
        tokens = parse_tiles("123m0456p789s1177z")
        self.assertEqual(tokens, ["1m", "2m", "3m", "5pr", "4p", "5p", "6p", "7s", "8s", "9s", "E", "E", "C", "C"])
        self.assertEqual(sorted(parse_tiles(format_tiles(tokens))), sorted(tokens))
        self.assertEqual(parse_tiles(format_tiles(tokens)).count("5pr"), 1)

    def test_deck_has_136_tiles_with_one_red_five_per_suit(self):
        deck = deck_tokens()
        self.assertEqual(len(deck), 136)
        self.assertEqual(layout_violations(deck), [])
        for red in ("5mr", "5pr", "5sr"):
            self.assertEqual(deck.count(red), 1)
        self.assertEqual(deck.count("5m"), 3)

    def test_unknown_tile_and_bad_notation_are_rejected(self):
        with self.assertRaises(ValueError):
            parse_tiles("12")
        with self.assertRaises(ValueError):
            parse_tiles("8z")
        self.assertEqual(codes(layout_violations(deck_tokens()[:-1] + ["0x"])), {"LAYOUT_TOKEN"})


# --------------------------------------------------------------------------------------
# the validator accepts what the real environment produces
# --------------------------------------------------------------------------------------


class NaturalPositionTests(unittest.TestCase):
    def test_every_selfplay_position_is_legal_in_our_replay(self):
        records = natural_records()
        self.assertGreaterEqual(len(records), 300)
        with_riichi = with_chi = with_pon = call_decisions = 0
        for rec in records:
            snap, violations = replay(rec)
            self.assertEqual(violations, [], f"false rejection of a RiichiEnv position: {violations[:2]}")
            kinds = {e["type"] for e in rec.events}
            with_riichi += "reach" in kinds
            with_chi += "chi" in kinds
            with_pon += "pon" in kinds
            call_decisions += rec.decision["kind"] == "call_response"
        self.assertGreaterEqual(with_riichi, 30)
        self.assertGreaterEqual(with_chi, 100)
        self.assertGreaterEqual(with_pon, 100)
        self.assertGreaterEqual(call_decisions, 40)

    def test_riichienv_replays_every_selfplay_history_as_legal_actions(self):
        records = natural_records()
        for rec in records[::2]:
            self.assertEqual(riichienv_replay_check(rec), [], "RiichiEnv rejected a history our replay accepts")

    def test_full_validator_accepts_selfplay_positions(self):
        for rec in natural_records()[::7]:
            report = assert_legal_state(rec)
            self.assertTrue(report.ok)
            self.assertTrue(any("RiichiEnv" in c for c in report.checked))


class SceneBuilderTests(unittest.TestCase):
    def test_hand_made_scene_is_legal_and_matches_its_description(self):
        rec = scene()
        report = assert_legal_state(rec, require_no_win=True)
        self.assertTrue(report.ok)
        d = describe_state(rec)
        self.assertEqual(d["decider"], 2)
        self.assertEqual(d["riichi"], {0: 5})
        self.assertEqual(d["scores"], [24000, 25000, 25000, 25000])
        self.assertEqual(d["discards_made"], [7, 8, 7, 7])
        snap, _ = replay(rec)
        self.assertEqual(sorted(t.tok for t in snap.hands[2]), sorted(parse_tiles("1m4m5m0p3p6p2s3s5s6s8s1z9s9s")))

    def test_description_errors_are_refused(self):
        bad_counts = dict(SCENE_SPEC, ponds={**SCENE_SPEC["ponds"], 3: "7z 1m"})
        with self.assertRaises(ValueError):
            build_scene(bad_counts)
        too_many = dict(SCENE_SPEC, ponds={**SCENE_SPEC["ponds"], 3: "1m 1m 1m 1m 1m 1m 1m"})
        with self.assertRaises(ValueError):
            build_scene(too_many)
        not_tenpai = dict(SCENE_SPEC, hands={0: "135m135p135s1z2z3z4z", 2: SCENE_SPEC["hands"][2]})
        with self.assertRaises(ValueError):
            build_scene(not_tenpai)
        by_hand_after_riichi = dict(SCENE_SPEC, ponds={**SCENE_SPEC["ponds"], 0: "9m 1p 3z* 8s 2s* 4p 9p"})
        with self.assertRaises(ValueError):
            build_scene(by_hand_after_riichi)

    def test_call_response_scene(self):
        spec = {
            "round": {"bakaze": "E", "kyoku": 1, "oya": 0},
            "dora": "9p",
            "decider": 1,
            "kind": "call_response",
            "offered_by": 0,
            "hands": {1: "2m3m6m7p8p4s5s6s9s9s1z2z7z"},
            "ponds": {0: "9m 1z* 4m", 1: "5z 9s", 2: "7z 3p", 3: "6z 1s"},
            "seed": 11,
        }
        rec = build_scene(spec)
        self.assertEqual(rec.decision, {"seat": 1, "kind": "call_response"})
        self.assertEqual(rec.events[-1]["type"], "dahai")
        self.assertEqual(rec.events[-1]["pai"], "4m")
        assert_legal_state(rec, require_no_win=True)


# --------------------------------------------------------------------------------------
# constraint 1: 136-tile conservation and red fives (always caught)
# --------------------------------------------------------------------------------------


class ConservationTests(unittest.TestCase):
    def setUp(self):
        self.bases = [scene()] + [r for r in natural_records()[:40:13]]

    def _future_slot(self, rec: Record, avoid_type: int) -> int:
        snap, _ = replay(rec)
        for idx, tok in snap.live_remaining:
            if tok_type(tok) != avoid_type and tok not in ("5mr", "5pr", "5sr"):
                return idx
        raise AssertionError("no free wall slot")

    def test_more_than_four_copies_of_any_tile_is_always_caught(self):
        caught = total = 0
        for rec in self.bases:
            for t in range(34):
                idx = self._future_slot(rec, t)
                bad = rec.copy()
                bad.live_wall[idx] = plain_token(t)
                v = check_state(bad, engines=())
                total += 1
                caught += bool(v) and "CONS_COUNT" in codes(v) and all(x.rule == 1 for x in v)
        self.assertEqual(caught, total)
        self.assertGreaterEqual(total, 34 * 3)

    def test_inconsistent_red_fives_are_always_caught(self):
        total = caught = 0
        for rec in self.bases:
            for suit in "mps":
                red, plain = f"5{suit}r", f"5{suit}"
                # (a) a second red five appears (a plain five is relabelled red)
                a = rec.copy()
                for seq in (a.live_wall, a.dead_wall, *a.init_hands):
                    if plain in seq:
                        seq[seq.index(plain)] = red
                        break
                # (b) the red five loses its marker (becomes a fourth plain five)
                b = rec.copy()
                for seq in (b.init_hands[0], b.init_hands[1], b.init_hands[2], b.init_hands[3], b.live_wall,
                            b.dead_wall):
                    if red in seq:
                        seq[seq.index(red)] = plain
                        break
                for bad in (a, b):
                    v = check_state(bad, engines=())
                    total += 1
                    caught += "CONS_RED" in codes(v) and "CONS_COUNT" not in codes(v)
        self.assertEqual(caught, total)
        self.assertGreaterEqual(total, 18)

    def test_missing_extra_and_unknown_tiles_are_caught(self):
        rec = scene()
        short = rec.copy()
        short.live_wall.pop()
        self.assertIn("LAYOUT_SIZE", codes(check_state(short, engines=())))
        extra = rec.copy()
        extra.dead_wall.append("1m")
        self.assertIn("LAYOUT_SIZE", codes(check_state(extra, engines=())))
        unknown = rec.copy()
        unknown.live_wall[40] = "9z"
        self.assertIn("LAYOUT_TOKEN", codes(check_state(unknown, engines=())))

    def test_snapshot_conservation_counts_hands_ponds_melds_and_walls(self):
        for rec in natural_records()[:60:5]:
            snap, violations = replay(rec)
            self.assertEqual(violations, [])
            total = sum(len(h) for h in snap.hands)
            total += sum(1 for ponds in snap.ponds for p in ponds if p.called_by is None)
            total += sum(len(m.tiles) for ms in snap.melds for m in ms)
            total += len(snap.live_remaining) + len(snap.dead[snap.kans :])
            self.assertEqual(total, 136)


# --------------------------------------------------------------------------------------
# constraint 3: every kind of broken history is caught
# --------------------------------------------------------------------------------------


def _unheld_token(held_tokens) -> str:
    held_types = {tok_type(t) for t in held_tokens}
    return next(t for t in deck_tokens() if tok_type(t) not in held_types and not t.endswith("r"))


def _last_dahai_without_later_events(rec: Record, snap) -> list[tuple[int, int]]:
    """(event index, seat) of dahai events that are the last event of their seat (so its hand before = final + tile)."""
    out = []
    last_by_seat: dict[int, int] = {}
    for i, ev in enumerate(rec.events):
        if "actor" in ev:
            last_by_seat[int(ev["actor"])] = i
    for seat, i in last_by_seat.items():
        if rec.events[i]["type"] == "dahai" and seat != rec.decision["seat"]:
            out.append((i, seat))
    return out


class HistoryTests(unittest.TestCase):
    def setUp(self):
        self.records = [scene()] + natural_records()[:120]

    def _assert_caught(self, bad: Record, label: str):
        v = check_state(bad, engines=())
        self.assertTrue(v, f"{label}: illegal history was accepted")
        self.assertTrue(all(x.rule in (1, 3) for x in v), f"{label}: {v}")

    def test_discard_of_a_tile_the_seat_does_not_hold(self):
        n = 0
        for rec in self.records:
            snap, _ = replay(rec)
            for i, seat in _last_dahai_without_later_events(rec, snap):
                held = [t.tok for t in snap.hands[seat]] + [rec.events[i]["pai"]]
                missing = _unheld_token(held)
                bad = rec.copy()
                bad.events[i].update({"pai": missing, "tsumogiri": False})
                self._assert_caught(bad, "discard not in hand")
                n += 1
        self.assertGreaterEqual(n, 60)

    def test_draw_that_does_not_match_the_wall(self):
        n = 0
        for rec in self.records:
            tsumo = [i for i, e in enumerate(rec.events) if e["type"] == "tsumo"]
            for i in tsumo[:: max(1, len(tsumo) // 3)]:
                bad = rec.copy()
                tok = bad.events[i]["pai"]
                bad.events[i]["pai"] = "1m" if tok != "1m" else "9s"
                self._assert_caught(bad, "draw mismatch")
                n += 1
        self.assertGreaterEqual(n, 100)

    def test_events_out_of_turn(self):
        n = 0
        for rec in self.records:
            tsumo = [i for i, e in enumerate(rec.events) if e["type"] == "tsumo"]
            for i in tsumo[1 :: max(1, len(tsumo) // 3)]:
                bad = rec.copy()
                bad.events[i]["actor"] = (int(bad.events[i]["actor"]) + 1) % 4
                self._assert_caught(bad, "out of turn")
                n += 1
        self.assertGreaterEqual(n, 80)

    def test_double_draw(self):
        n = 0
        for rec in self.records[:60]:
            tsumo = [i for i, e in enumerate(rec.events) if e["type"] == "tsumo"]
            i = tsumo[len(tsumo) // 2]
            bad = rec.copy()
            bad.events.insert(i + 1, dict(bad.events[i]))
            self._assert_caught(bad, "double draw")
            n += 1
        self.assertGreaterEqual(n, 50)

    def test_riichi_with_a_hand_that_is_not_tenpai(self):
        n = 0
        for rec in self.records:
            snap, _ = replay(rec)
            for i, seat in _last_dahai_without_later_events(rec, snap):
                if snap.riichi_declared[seat] or snap.melds[seat]:
                    continue
                if shanten_of_counts(counts34(t.tok for t in snap.hands[seat])) == 0:
                    continue
                bad = rec.copy()
                bad.events.insert(i, {"type": "reach", "actor": seat})
                v = check_state(bad, engines=())
                self.assertTrue(v)
                self.assertTrue(codes(v) & {"HISTORY_RIICHI_NOT_TENPAI", "HISTORY_RIICHI_POINTS",
                                            "HISTORY_RIICHI_WALL"}, v)
                n += 1
        self.assertGreaterEqual(n, 40)

    def test_riichi_hand_broken_by_a_swap_with_the_wall_is_not_tenpai(self):
        """An edit that re-deals an opponent's hidden tile so that its riichi was never legal."""
        n = 0
        for rec in self.records:
            snap, _ = replay(rec)
            for seat in range(4):
                if not snap.riichi_declared[seat] or seat == rec.decision["seat"]:
                    continue
                hand = snap.hands[seat]
                found = None
                for tile in hand:
                    for idx, tok in snap.live_remaining:
                        if tok_type(tok) == tok_type(tile.tok):
                            continue
                        tokens = [t.tok for t in hand]
                        tokens.remove(tile.tok)
                        tokens.append(tok)
                        if shanten_of_counts(counts34(tokens)) != 0:
                            found = (tile, idx)
                            break
                    if found:
                        break
                if found is None:
                    continue
                tile, idx = found
                bad, _ = cf.swap_origins(rec, snap, tile.org, ("l", idx))
                v = check_state(bad, engines=())
                self.assertIn("HISTORY_RIICHI_NOT_TENPAI", codes(v))
                n += 1
        self.assertGreaterEqual(n, 20)

    def test_naive_swap_that_forgets_the_events_is_caught(self):
        """Exchanging two tile identities in the layout without rewriting the history breaks it."""
        n = 0
        for rec in self.records:
            snap, _ = replay(rec)
            for seat in range(4):
                for pond in [p for p in snap.ponds[seat] if p.org[0] == "l"][:1]:
                    if pond.called_by is not None:
                        continue
                    for idx, tok in snap.live_remaining:
                        if tok_type(tok) != tok_type(pond.tok):
                            bad = rec.copy()
                            a, b = pond.org, ("l", idx)
                            ta, tb = bad.get_origin(a), bad.get_origin(b)
                            bad.set_origin(a, tb)
                            bad.set_origin(b, ta)
                            v = check_state(bad, engines=())
                            self.assertTrue(v, "a layout swap without event rewrite was accepted")
                            n += 1
                            break
        self.assertGreaterEqual(n, 100)

    def test_post_riichi_hand_changes_calls_and_points(self):
        n = 0
        for rec in self.records:
            snap, _ = replay(rec)
            for seat in range(4):
                if not snap.riichi_declared[seat]:
                    continue
                later = [
                    i
                    for i, e in enumerate(rec.events)
                    if e["type"] == "dahai" and int(e["actor"]) == seat and i > snap.riichi_event[seat]
                ]
                if later:
                    bad = rec.copy()
                    bad.events[later[0]]["tsumogiri"] = False
                    self.assertIn("HISTORY_RIICHI_LOCK", codes(check_state(bad, engines=())))
                    n += 1
                broke = rec.copy()
                scores = list(broke.meta["scores"])
                scores[seat] = 900
                broke.meta["scores"] = scores
                self.assertIn("HISTORY_RIICHI_POINTS", codes(check_state(broke, engines=())))
                n += 1
        self.assertGreaterEqual(n, 20)

    def test_calls_from_the_wrong_seat_wrong_tile_and_kuikae(self):
        counts = collections.Counter()
        for rec in natural_records():
            for i, ev in enumerate(rec.events):
                if ev["type"] == "chi":
                    bad = rec.copy()
                    bad.events[i]["actor"] = (int(ev["target"]) + 2) % 4
                    self.assertTrue(
                        codes(check_state(bad, engines=())) & {"HISTORY_CHI_SEAT", "HISTORY_CALL_AFTER_RIICHI"},
                        "chi from a seat that is not the left neighbour was accepted",
                    )
                    counts["chi_seat"] += 1
                if ev["type"] in ("chi", "pon"):
                    bad = rec.copy()
                    bad.events[i]["pai"] = "E" if ev["pai"] != "E" else "9s"
                    self.assertIn("HISTORY_CALL_TILE", codes(check_state(bad, engines=())))
                    counts["call_tile"] += 1
                    later = rec.events[i + 1] if i + 1 < len(rec.events) else {"type": "end"}
                    if later["type"] == "dahai" and int(later["actor"]) == ev["actor"]:
                        kuikae = rec.copy()
                        kuikae.events[i + 1]["pai"] = ev["pai"]
                        kuikae.events[i + 1]["tsumogiri"] = False
                        self.assertIn("HISTORY_KUIKAE", codes(check_state(kuikae, engines=())))
                        counts["kuikae"] += 1
        self.assertGreaterEqual(counts["chi_seat"], 20)
        self.assertGreaterEqual(counts["call_tile"], 40)
        self.assertGreaterEqual(counts["kuikae"], 20)

    def test_decision_must_match_the_end_of_the_history(self):
        rec = scene()
        bad = rec.copy()
        bad.decision = {"seat": 3, "kind": "discard"}
        self.assertIn("DECISION_MISMATCH", codes(check_state(bad, engines=())))
        bad = rec.copy()
        bad.decision = {"seat": 2, "kind": "call_response"}
        self.assertIn("DECISION_MISMATCH", codes(check_state(bad, engines=())))

    def test_call_decision_without_a_legal_call_is_refused(self):
        spec = {
            "round": {"bakaze": "E", "kyoku": 1, "oya": 0},
            "dora": "9p",
            "decider": 1,
            "kind": "call_response",
            "offered_by": 0,
            "hands": {1: "2m3m6m7p8p4s5s6s9s9s1z2z7z"},
            "ponds": {0: "9m 1z* 4m", 1: "5z 9s", 2: "7z 3p", 3: "6z 1s"},
            "seed": 11,
        }
        rec = build_scene(spec)
        snap, _ = replay(rec)
        offered = next(p for p in snap.ponds[0] if p.tok == "4m")
        partner = next(loc for loc in cf.hidden_pool(rec, snap, 1) if loc.token == "8s")
        # relabel the offered discard through the layout: history stays consistent, only the decision loses its claim
        bad, _ = cf.swap_origins(rec, snap, offered.org, partner.origin)
        self.assertEqual(bad.events[-1]["pai"], "8s")
        self.assertIn("DECISION_NO_CALL_OPTION", codes(check_state(bad, engines=())))


# --------------------------------------------------------------------------------------
# RiichiEnv as an independent referee
# --------------------------------------------------------------------------------------


class EngineLayerTests(unittest.TestCase):
    def test_riichienv_rejects_discards_of_tiles_not_held(self):
        caught = total = 0
        for rec in natural_records()[:150]:
            snap, _ = replay(rec)
            for i, seat in _last_dahai_without_later_events(rec, snap)[:1]:
                held = [t.tok for t in snap.hands[seat]] + [rec.events[i]["pai"]]
                missing = _unheld_token(held)
                bad = rec.copy()
                bad.events[i].update({"pai": missing, "tsumogiri": False})
                total += 1
                caught += bool(riichienv_replay_check(bad))
        self.assertGreaterEqual(total, 60)
        self.assertEqual(caught, total)

    def test_library_and_riichienv_shanten_agree(self):
        n = 0
        for rec in natural_records()[:200:4]:
            assert_legal_state(rec, engines=("library",))
            n += 1
        self.assertGreaterEqual(n, 40)


# --------------------------------------------------------------------------------------
# constructors: one group of cases per target predicate
# --------------------------------------------------------------------------------------


def _full(rec: Record, out) -> list:
    new, edit = out
    return check_state(new, base=rec, edit=edit, engines=("library", "riichienv"))


class DangerToGenbutsuTests(unittest.TestCase):
    def test_dangerous_tile_becomes_genbutsu_and_back(self):
        made = back = 0
        for rec in natural_records():
            snap, _ = replay(rec)
            S = rec.decision["seat"]
            for R in [s for s in range(4) if snap.riichi_declared[s] and s != S]:
                types = sorted({tok_type(t.tok) for t in snap.hands[S]})
                alone = [t for t in types if not any(p in types for p in cf.suji_partners(t))]
                dangerous = [t for t in alone if t not in safe_types_against(snap, R)]
                if dangerous and made < 40:
                    t = random.Random(len(rec.events)).choice(dangerous)
                    try:
                        out = cf.make_tile_safe(rec, R, t)
                    except Infeasible:
                        continue
                    self.assertEqual(_full(rec, out), [])
                    new, edit = out
                    snap2, _ = replay(new)
                    self.assertIn(t, safe_types_against(snap2, R))
                    self.assertEqual(edit.distance, 2)
                    self.assertEqual(edit.target, "safe_in_hand")
                    self.assertGreater(edit.after, edit.before)
                    made += 1
                safe_once = [
                    t
                    for t in alone
                    if t in safe_types_against(snap, R) and t not in snap.passed_types[R]
                ]
                if safe_once and back < 25:
                    t = random.Random(len(rec.events) + 1).choice(safe_once)
                    try:
                        out = cf.make_tile_dangerous(rec, R, t)
                    except Infeasible:
                        continue
                    self.assertEqual(_full(rec, out), [])
                    new, edit = out
                    snap2, _ = replay(new)
                    self.assertNotIn(t, safe_types_against(snap2, R))
                    self.assertLess(edit.after, edit.before)
                    back += 1
        self.assertGreaterEqual(made, 8)
        self.assertGreaterEqual(back, 3)

    def test_a_tile_with_a_suji_partner_in_the_hand_cannot_become_genbutsu_alone(self):
        rec = scene()  # the decider holds 1m and 4m: making 1m safe would also turn 4m into a suji tile
        with self.assertRaises(Infeasible):
            cf.make_tile_safe(rec, 0, tok_type("1m"))

    def test_scene_example(self):
        rec = scene()
        new, edit = cf.make_tile_safe(rec, 0, tok_type("5m"))
        assert_legal_state(new, base=rec, edit=edit)
        before, after = predicate_vector(rec), predicate_vector(new)
        self.assertEqual(after["safe_in_hand"][0], before["safe_in_hand"][0] + 1)
        self.assertEqual(after["decider_tokens"], before["decider_tokens"])
        self.assertEqual(after["scores"], before["scores"])


class DoraTests(unittest.TestCase):
    def test_red_five_swap_changes_dora_by_exactly_one_without_changing_the_hand_shape(self):
        built = collections.Counter()
        for rec in natural_records():
            for delta in (+1, -1):
                try:
                    out = cf.adjust_dora(rec, delta)
                except Infeasible:
                    continue
                if built[delta] >= 40:
                    continue
                self.assertEqual(_full(rec, out), [])
                new, edit = out
                a, b = predicate_vector(rec), predicate_vector(new)
                self.assertEqual(b["decider_dora"], a["decider_dora"] + delta)
                self.assertEqual(
                    sorted(tok_type(t) for t in a["decider_tokens"]), sorted(tok_type(t) for t in b["decider_tokens"])
                )
                self.assertEqual(edit.distance, 2)
                built[delta] += 1
        self.assertGreaterEqual(built[+1], 20)
        self.assertGreaterEqual(built[-1], 20)

    def test_indicator_shift_changes_dora_by_exactly_one(self):
        built = collections.Counter()
        for rec in natural_records():
            for delta in (+1, -1):
                if built[delta] >= 15:
                    continue
                try:
                    out = cf.adjust_dora(rec, delta, mode="indicator")
                except Infeasible:
                    continue
                self.assertEqual(_full(rec, out), [])
                new, edit = out
                a, b = predicate_vector(rec), predicate_vector(new)
                self.assertEqual(b["decider_dora"], a["decider_dora"] + delta)
                self.assertEqual(a["decider_tokens"], b["decider_tokens"])
                self.assertNotEqual(a["dora_types"], b["dora_types"])
                built[delta] += 1
        self.assertGreaterEqual(built[+1], 4)
        self.assertGreaterEqual(built[-1], 1)

    def test_scene_example(self):
        rec = scene()
        new, edit = cf.adjust_dora(rec, -1)
        assert_legal_state(new, base=rec, edit=edit)
        self.assertEqual(predicate_vector(new)["decider_dora"], predicate_vector(rec)["decider_dora"] - 1)


class PointsTests(unittest.TestCase):
    def test_points_move_between_two_seats_and_the_sum_is_conserved(self):
        for rec in natural_records()[::3]:
            giver, receiver = 0, 1
            if rec.decision["seat"] == 0:
                giver, receiver = 1, 0
            out = cf.shift_points(rec, giver, receiver, 3000, allow_rank_change=True)
            self.assertEqual(_full(rec, out), [])
            new, edit = out
            self.assertEqual(sum(new.meta["scores"]), sum(rec.meta["scores"]))
            self.assertEqual(edit.distance, 2)
            self.assertEqual(new.meta["scores"][receiver] - rec.meta["scores"][receiver], 3000)

    def test_riichi_needs_its_thousand_points(self):
        rec = scene()
        with self.assertRaises(Infeasible):
            cf.shift_points(rec, 0, 2, 24500)  # leaves the riichi seat with 500
        with self.assertRaises(Infeasible):
            cf.shift_points(rec, 1, 2, 26000)  # negative points

    def test_scene_example_changes_the_rank_of_the_decider(self):
        rec = scene()
        new, edit = cf.shift_points(rec, 0, 2, 3000, allow_rank_change=True)
        assert_legal_state(new, base=rec, edit=edit)
        a, b = predicate_vector(rec), predicate_vector(new)
        self.assertNotEqual(a["ranks"], b["ranks"])
        with self.assertRaises(Infeasible):
            cf.shift_points(rec, 0, 2, 3000)  # the same move without permission to change the ranks

    def test_swap_scores_flips_the_rank_and_keeps_the_multiset_of_points(self):
        rec = build_scene(dict(SCENE_SPEC, scores=[24000, 26000, 25500, 24500]))
        new, edit = cf.swap_scores(rec, 2, 3)
        assert_legal_state(new, base=rec, edit=edit)
        a, b = predicate_vector(rec), predicate_vector(new)
        self.assertEqual(sorted(a["scores"]), sorted(b["scores"]))
        self.assertEqual((a["ranks"][2], b["ranks"][2]), (2, 3))
        self.assertEqual(edit.distance, 2)

    def test_only_the_declared_gap_may_change(self):
        rec = build_scene(dict(SCENE_SPEC, scores=[24000, 26000, 25500, 24500]))
        # the decider (seat 2) is second: the last place (seat 0) gives to the leader (seat 1), only the gap above moves
        new, edit = cf.shift_points(rec, 0, 1, 500, keep_gaps=["below"])
        assert_legal_state(new, base=rec, edit=edit)
        a, b = predicate_vector(rec), predicate_vector(new)
        self.assertEqual(a["gaps"][1], b["gaps"][1])
        self.assertEqual(a["gaps"][0] + 500, b["gaps"][0])
        with self.assertRaises(Infeasible):
            # the decider itself gains: its gap to the next rank moves
            cf.shift_points(rec, 3, 2, 500, keep_gaps=["below"])

    def test_the_round_wind_and_the_dealer_marker_can_move_without_changing_the_round_number(self):
        rec = build_scene(SPECS["all_last_call"])  # all-last hand: S4
        new, edit = cf.set_round_wind(rec, "E")
        assert_legal_state(new, base=rec, edit=edit)
        self.assertEqual((new.meta["bakaze"], new.meta["kyoku"], new.meta["oya"]), ("E", 4, 3))
        base = build_scene(SPECS["dealer_riichi"])
        new, edit = cf.flip_dealer(base, subject=2, keep_kyoku=True)
        assert_legal_state(new, base=base, edit=edit)
        self.assertEqual((new.meta["kyoku"], new.meta["oya"]), (3, 1))


class RiichiTurnTests(unittest.TestCase):
    def test_declaration_moves_one_turn_later_or_earlier(self):
        later = earlier = 0
        ippatsu_flips = 0
        for rec in natural_records():
            snap, _ = replay(rec)
            S = rec.decision["seat"]
            for R in [s for s in range(4) if snap.riichi_declared[s] and s != S]:
                for delta in (+1, -1):
                    try:
                        out = cf.move_riichi(rec, R, delta)
                    except Infeasible:
                        continue
                    self.assertEqual(_full(rec, out), [])
                    new, edit = out
                    a, b = predicate_vector(rec), predicate_vector(new)
                    self.assertEqual(b["riichi_index"][R], a["riichi_index"][R] + delta)
                    self.assertEqual(a["scores"], b["scores"])
                    self.assertEqual(a["decider_tokens"], b["decider_tokens"])
                    self.assertEqual(a["safe_in_hand"], b["safe_in_hand"])
                    ippatsu_flips += a["ippatsu"][R] != b["ippatsu"][R]
                    if delta > 0:
                        later += 1
                    else:
                        earlier += 1
        self.assertGreaterEqual(later, 3)
        self.assertGreaterEqual(ippatsu_flips, 1)

    def test_scene_example_moves_the_riichi_one_turn_later(self):
        # the decider holds no suji partner of the old (4p) or the new (9p) declaration tile
        rec = build_scene(dict(SCENE_SPEC, hands={0: SCENE_SPEC["hands"][0], 2: "1m4m5m0p3p4z2s3s5s6s8s1z9s9s"}))
        new, edit = cf.move_riichi(rec, 0, +1)
        assert_legal_state(new, base=rec, edit=edit)
        self.assertEqual(predicate_vector(new)["riichi_index"][0], 6)
        with self.assertRaises(Infeasible):
            cf.move_riichi(rec, 0, -1)  # the declaration discard was a tedashi


class VisibleCountTests(unittest.TestCase):
    def test_one_more_or_one_fewer_visible_copy(self):
        built = collections.Counter()
        rng = random.Random(4)
        for rec in natural_records():
            snap, _ = replay(rec)
            types = sorted({tok_type(t.tok) for t in snap.hands[rec.decision["seat"]]})
            t = rng.choice(types)
            for delta in (+1, -1):
                if built[delta] >= 25:
                    continue
                try:
                    out = cf.adjust_visible_count(rec, t, delta, seed=1)
                except Infeasible:
                    continue
                self.assertEqual(_full(rec, out), [])
                new, edit = out
                a, b = predicate_vector(rec), predicate_vector(new)
                self.assertEqual(b["visible"][t] - a["visible"][t], delta)
                self.assertEqual(a["decider_tokens"], b["decider_tokens"])
                self.assertEqual(edit.distance, 2)
                built[delta] += 1
        self.assertGreaterEqual(built[+1], 20)
        self.assertGreaterEqual(built[-1], 8)


class TurnAndDealerTests(unittest.TestCase):
    def test_neutral_rounds_shift_the_turn_and_nothing_else(self):
        built = 0
        for rec in natural_records():
            try:
                out = cf.shift_turn(rec, 1)
            except Infeasible:
                continue
            if built >= 40:
                break
            self.assertEqual(_full(rec, out), [])
            new, edit = out
            a, b = predicate_vector(rec), predicate_vector(new)
            self.assertEqual(b["turn_counts"], [x + 1 for x in a["turn_counts"]])
            self.assertEqual(b["live_remaining"], a["live_remaining"] - 4)
            self.assertEqual(a["decider_tokens"], b["decider_tokens"])
            self.assertEqual(a["scores"], b["scores"])
            built += 1
        self.assertGreaterEqual(built, 30)

    def test_dealer_flip_moves_the_marker_one_seat_back(self):
        built = 0
        for rec in natural_records():
            if int(rec.meta["kyoku"]) < 2:
                continue
            try:
                out = cf.flip_dealer(rec)
            except Infeasible:
                continue
            self.assertEqual(_full(rec, out), [])
            new, edit = out
            a, b = predicate_vector(rec), predicate_vector(new)
            flipped = [s for s in range(4) if a["dealer"][s] != b["dealer"][s]]
            self.assertEqual(len(flipped), 2)
            self.assertNotIn(rec.decision["seat"], flipped)
            self.assertEqual(new.meta["oya"], (rec.meta["oya"] - 1) % 4)
            built += 1
        self.assertGreaterEqual(built, 3)


# --------------------------------------------------------------------------------------
# constraints 2 and 4: the pair
# --------------------------------------------------------------------------------------


class PairConstraintTests(unittest.TestCase):
    def _pairs(self):
        out = []
        for rec in natural_records():
            snap, _ = replay(rec)
            S = rec.decision["seat"]
            for R in [s for s in range(4) if snap.riichi_declared[s] and s != S]:
                held = {tok_type(t.tok) for t in snap.hands[S]}
                types = sorted(
                    t for t in held if t not in safe_types_against(snap, R)
                    and not any(p in held for p in cf.suji_partners(t))
                )
                if types:
                    try:
                        new, edit = cf.make_tile_safe(rec, R, types[0])
                    except Infeasible:
                        continue
                    out.append((rec, new, edit))
        return out

    def test_a_second_visible_change_is_always_caught(self):
        pairs = self._pairs()
        self.assertGreaterEqual(len(pairs), 12)
        caught = total = 0
        for rec, new, edit in pairs[:60]:
            snap, _ = replay(new)
            S = new.decision["seat"]
            changed_events = {a["index"] for a in cf.diff_views(cf.public_view(rec), cf.public_view(new))
                              if "index" in a}
            done = False
            for seat in range(4):
                if seat in (S,) or done:
                    continue
                for i, pond in enumerate(snap.ponds[seat]):
                    if pond.called_by is not None or snap.last_discard == (seat, i):
                        continue
                    if pond.event in {j for j in range(len(new.events)) if j in changed_events} or any(
                        cf.public_events(new, S)[k] != cf.public_events(rec, S)[k] for k in [pond.event]
                        if k < len(rec.events)
                    ):
                        continue
                    for idx, tok in snap.live_remaining:
                        if tok_type(tok) != tok_type(pond.tok) and not tok.endswith("r") and not pond.tok.endswith("r"):
                            tampered, _ = cf.swap_origins(new, snap, pond.org, ("l", idx))
                            v = check_state(tampered, base=rec, edit=edit, engines=("library",))
                            total += 1
                            caught += bool(v) and bool({x.code for x in v} & {"PAIR_PUBLIC_ATOMS",
                                                                              "PAIR_VISIBLE_COUNT_CHANGED",
                                                                              "PAIR_GUARD_CHANGED"})
                            done = True
                            break
                    if done:
                        break
        self.assertEqual(caught, total)
        self.assertGreaterEqual(total, 10)

    def test_a_second_predicate_flipped_together_with_the_declared_one_is_caught(self):
        total = caught = 0
        for rec in natural_records()[:200:2]:
            S = rec.decision["seat"]
            other = 1 if S != 1 else 0
            try:
                shifted, edit = cf.shift_points(rec, other, S, 2000, allow_rank_change=True)
                both, edit2 = cf.adjust_dora(shifted, +1)
            except Infeasible:
                continue
            v = check_state(both, base=rec, edit=edit, engines=("library",))
            total += 1
            caught += "PAIR_GUARD_CHANGED" in codes(v)
        self.assertGreaterEqual(total, 8)
        self.assertEqual(caught, total)

    def test_a_pair_without_an_edit_record_is_refused(self):
        for rec, new, edit in self._pairs()[:10]:
            self.assertIn("PAIR_NO_EDIT_RECORD", codes(check_state(new, base=rec, edit=None, engines=("library",))))

    def test_the_decider_own_visible_history_cannot_be_rewritten(self):
        total = caught = 0
        for rec in natural_records()[:160]:
            snap, _ = replay(rec)
            S = rec.decision["seat"]
            pond = [p for p in snap.ponds[S] if p.called_by is None and not p.tok.endswith("r")]
            if not pond:
                continue
            idx = next((i for i, tok in snap.live_remaining if tok_type(tok) != tok_type(pond[0].tok)
                        and not tok.endswith("r")), None)
            if idx is None:
                continue
            tampered, _ = cf.swap_origins(rec, snap, pond[0].org, ("l", idx))
            edit = EditRecord(kind="adjust_dora", target="decider_dora", before=0, after=1, expected_atoms={"count": 1})
            v = check_state(tampered, base=rec, edit=edit, engines=("library",))
            total += 1
            caught += bool(v)
        self.assertGreaterEqual(total, 60)
        self.assertEqual(caught, total)

    def test_edit_record_serialises_with_its_distance(self):
        rec = scene()
        new, edit = cf.make_tile_safe(rec, 0, tok_type("5m"))
        d = edit.to_dict()
        self.assertEqual(d["edit_distance"], 2)
        self.assertEqual(d["kind"], "make_tile_safe")
        self.assertEqual(len(d["relabels"]), 2)

    def test_assert_legal_state_reports_all_five_constraints_for_a_pair(self):
        rec = scene()
        new, edit = cf.adjust_dora(rec, -1)
        report = assert_legal_state(new, base=rec, edit=edit)
        text = " ".join(report.checked)
        for marker in ("1 ", "2 ", "3 ", "4 ", "5 "):
            self.assertIn(marker, text)
        self.assertEqual(report.edit_distance, 2)
        bad = new.copy()
        bad.live_wall[60] = "1m" if bad.live_wall[60] != "1m" else "9s"
        with self.assertRaises(IllegalStateError) as ctx:
            assert_legal_state(bad, base=rec, edit=edit)
        self.assertIn(1, ctx.exception.rules)


# --------------------------------------------------------------------------------------
# every legal counterfactual passes, every kind together
# --------------------------------------------------------------------------------------


class AllLegalPerturbationsPassTests(unittest.TestCase):
    def test_every_built_counterfactual_passes_the_full_validator(self):
        built = collections.Counter()
        failed = []
        rng = random.Random(9)
        for rec in natural_records()[::2]:
            snap, _ = replay(rec)
            S = rec.decision["seat"]
            types = sorted({tok_type(t.tok) for t in snap.hands[S]})
            attempts = []
            for R in [s for s in range(4) if snap.riichi_declared[s] and s != S]:
                dang = [t for t in types if t not in safe_types_against(snap, R)
                        and not any(p in types for p in cf.suji_partners(t))]
                if dang:
                    attempts.append(("safe", lambda R=R, t=rng.choice(dang): cf.make_tile_safe(rec, R, t)))
                attempts.append(("move+1", lambda R=R: cf.move_riichi(rec, R, +1)))
            attempts += [
                ("dora_red", lambda: cf.adjust_dora(rec, rng.choice((-1, 1)))),
                ("dora_ind", lambda: cf.adjust_dora(rec, rng.choice((-1, 1)), mode="indicator")),
                ("points", lambda: cf.shift_points(rec, (S + 1) % 4, S, 1000, allow_rank_change=True)),
                ("visible", lambda: cf.adjust_visible_count(rec, rng.choice(types), rng.choice((-1, 1)))),
                ("shift_turn", lambda: cf.shift_turn(rec, 1)),
                ("dealer", lambda: cf.flip_dealer(rec)),
            ]
            for name, fn in attempts:
                try:
                    out = fn()
                except Infeasible:
                    continue
                built[name] += 1
                v = _full(rec, out)
                if v:
                    failed.append((name, v[:2]))
        self.assertEqual(failed, [], "a legal-by-construction counterfactual was rejected")
        for name, minimum in (("safe", 4), ("move+1", 2), ("dora_red", 10), ("points", 10), ("visible", 10),
                              ("shift_turn", 5)):
            self.assertGreaterEqual(built[name], minimum, name)
        self.assertGreaterEqual(sum(built.values()), 100)


class KanAndMalformedInputTests(unittest.TestCase):
    def _kan_record(self) -> Record:
        spec = dict(
            SCENE_SPEC,
            hands={0: "234m456p345s77s78p", 2: "1m4m5m0p3p6p2s3s5s9s9s9s9s1z"},
            ponds={**SCENE_SPEC["ponds"], 2: "5z 8s 1p 8m* 2z 6s 4s*"},
        )
        rec = build_scene(spec)
        rec.events.append({"type": "ankan", "actor": 2, "consumed": ["9s", "9s", "9s", "9s"]})
        rec.events.append({"type": "tsumo", "actor": 2, "pai": rec.dead_wall[0]})
        rec.events.append({"type": "dora", "dora_marker": rec.dead_wall[6]})
        return rec

    def test_closed_kan_with_kan_draw_and_new_indicator_is_legal(self):
        rec = self._kan_record()
        self.assertEqual(check_state(rec, engines=("library", "riichienv")), [])
        snap, _ = replay(rec)
        self.assertEqual(snap.kans, 1)
        self.assertEqual(len(snap.dora_indicators), 2)

    def test_wrong_kan_draw_wrong_indicator_and_non_quad_are_caught(self):
        rec = self._kan_record()
        bad = rec.copy()
        bad.events[-2]["pai"] = "1m" if bad.dead_wall[0] != "1m" else "2m"
        self.assertIn("HISTORY_DRAW_MISMATCH", codes(check_state(bad, engines=())))
        bad = rec.copy()
        bad.events[-1]["dora_marker"] = "9s"
        self.assertIn("HISTORY_DORA", codes(check_state(bad, engines=())))
        bad = rec.copy()
        bad.events[-3]["consumed"] = ["9s", "9s", "9s", "E"]
        self.assertIn("HISTORY_KAN_SHAPE", codes(check_state(bad, engines=())))

    def test_malformed_events_are_violations_not_crashes(self):
        rec = scene()
        bad = rec.copy()
        bad.events[3]["pai"] = "1z"
        self.assertIn("EVENT_TOKEN", codes(check_state(bad, engines=())))
        bad = rec.copy()
        del bad.events[4]["actor"]
        self.assertIn("EVENT_MALFORMED", codes(check_state(bad, engines=())))
        bad = rec.copy()
        bad.events.append({"type": "hora", "actor": 2})
        self.assertIn("EVENT_UNKNOWN", codes(check_state(bad, engines=())))


class ExtendedConstructorTests(unittest.TestCase):
    """Constructors with a dose (two tiles, three copies), early five, indicator move, dealer of the decider."""

    def test_two_tile_types_become_genbutsu_in_one_edit(self):
        built = 0
        for rec in natural_records():
            snap, _ = replay(rec)
            S = rec.decision["seat"]
            for R in [s for s in range(4) if snap.riichi_declared[s] and s != S]:
                held = {tok_type(t.tok) for t in snap.hands[S]}
                types = sorted(
                    t for t in held if t not in safe_types_against(snap, R)
                    and not any(p in held for p in cf.suji_partners(t))
                )
                if len(types) < 2 or built >= 12:
                    continue
                try:
                    new, edit = cf.make_tiles_safe(rec, R, types[:2])
                except Infeasible:
                    continue
                self.assertEqual(_full(rec, (new, edit)), [])
                a, b = predicate_vector(rec), predicate_vector(new)
                self.assertGreaterEqual(b["safe_in_hand"][R] - a["safe_in_hand"][R], 2)
                self.assertEqual(edit.distance, 4)
                built += 1
        self.assertGreaterEqual(built, 2)

    def test_visible_count_dose_changes_the_count_by_the_dose(self):
        built = 0
        rng = random.Random(3)
        for rec in natural_records():
            snap, _ = replay(rec)
            t = rng.choice(sorted({tok_type(x.tok) for x in snap.hands[rec.decision["seat"]]}))
            if built >= 15:
                break
            try:
                new, edit = cf.adjust_visible_count_by(rec, t, +3)
            except Infeasible:
                continue
            self.assertEqual(_full(rec, (new, edit)), [])
            a, b = predicate_vector(rec), predicate_vector(new)
            self.assertEqual(b["visible"][t] - a["visible"][t], 3)
            self.assertEqual((edit.before, edit.after), (a["visible"][t], b["visible"][t]))
            built += 1
        self.assertGreaterEqual(built, 8)

    def test_early_five_appears_only_in_the_requested_suit(self):
        built = 0
        for rec in natural_records():
            snap, _ = replay(rec)
            for R in [s for s in range(4) if snap.riichi_declared[s] and s != rec.decision["seat"]]:
                for suit in range(3):
                    if built >= 15:
                        break
                    try:
                        new, edit = cf.add_early_five(rec, R, suit)
                    except Infeasible:
                        continue
                    self.assertEqual(_full(rec, (new, edit)), [])
                    a, b = predicate_vector(rec), predicate_vector(new)
                    self.assertEqual(sorted(set(b["early_fives"][R]) - set(a["early_fives"][R])), [suit])
                    self.assertEqual(a["safe_in_hand"], b["safe_in_hand"])
                    built += 1
        self.assertGreaterEqual(built, 8)

    def test_indicator_move_changes_the_dora_type_and_not_the_hand_count(self):
        rec = build_scene(SPECS["indicator"])
        new, edit = cf.adjust_dora(rec, 0, mode="indicator", new_dora_type=tok_type("4s"), relax_keep=True)
        assert_legal_state(new, base=rec, edit=edit)
        a, b = predicate_vector(rec), predicate_vector(new)
        self.assertEqual(a["decider_dora"], b["decider_dora"])
        self.assertEqual(b["dora_types"], [tok_type("4s")])
        self.assertEqual(edit.target, "dora_types")
        with self.assertRaises(ValueError):
            cf.adjust_dora(rec, 0)  # delta 0 needs an indicator move with an explicit dora type

    def test_dealer_flip_of_the_decider_and_of_a_protected_seat(self):
        rec = build_scene(SPECS["dealer_call"])  # the decider is the dealer
        new, edit = cf.flip_dealer(rec, subject=1)
        assert_legal_state(new, base=rec, edit=edit)
        self.assertEqual(predicate_vector(new)["dealer"], [True, False, False, False])
        with self.assertRaises(Infeasible):
            cf.flip_dealer(rec)  # without a subject the decider is protected and would flip
        with self.assertRaises(Infeasible):
            cf.flip_dealer(rec, subject=2)  # seat 2 does not change dealer status
        base = build_scene(SPECS["dealer_riichi"])
        new, edit = cf.flip_dealer(base, subject=2)
        assert_legal_state(new, base=base, edit=edit)
        self.assertEqual(edit.params["old_oya"], 2)
        self.assertEqual(new.meta["kyoku"], 2)

    def test_dealer_flip_refuses_tied_points_because_the_rank_order_would_change(self):
        spec = dict(SPECS["dealer_riichi"], scores=[25000, 25000, 25000, 25000])
        rec = build_scene(spec)
        with self.assertRaises(Infeasible):
            cf.flip_dealer(rec, subject=2)

    def test_turn_shift_on_a_call_decision_keeps_the_offered_discard(self):
        rec = build_scene(SPECS["early_call"])
        new, edit = cf.shift_turn(rec, 6)
        assert_legal_state(new, base=rec, edit=edit)
        self.assertEqual(new.events[-1], rec.events[-1])
        self.assertEqual(new.decision, rec.decision)
        self.assertEqual(edit.distance, 48)


class ExportTests(unittest.TestCase):
    def test_mjai_prefix_masks_other_seats_and_places_reach_accepted(self):
        rec = scene()
        events = to_mjai_events(rec, viewer=2)
        self.assertEqual(events[0]["type"], "start_game")
        kyoku = events[1]
        self.assertEqual(kyoku["type"], "start_kyoku")
        self.assertEqual(kyoku["oya"], 1)
        self.assertEqual(kyoku["tehais"][0], ["?"] * 13)
        self.assertEqual(sorted(kyoku["tehais"][2]), sorted(rec.init_hands[2]))
        for ev in events[2:]:
            if ev["type"] == "tsumo" and ev["actor"] != 2:
                self.assertEqual(ev["pai"], "?")
        types = [e["type"] for e in events]
        i = types.index("reach")
        self.assertEqual(types[i : i + 3], ["reach", "dahai", "reach_accepted"])
        self.assertEqual(events[-1]["type"], "tsumo")
        self.assertEqual(events[-1]["actor"], 2)


if __name__ == "__main__":  # pragma: no cover
    unittest.main()
