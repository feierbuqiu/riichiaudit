"""The rule-language interpreter: every slot kind, relation, tile filter, tile expression, truth predicate and `when`
key has its own case, on small hand-built discard piles and random hands.  Tiles are written as in mjai; a trailing "*"
marks a tsumogiri."""
from __future__ import annotations

import random
import unittest
from pathlib import Path

import numpy as np

from riichiaudit.rules import engine as E
from riichiaudit.rules.engine import (BASE, CompiledClue, Flt, Meld, View, evaluate_clue, eval_tiles,
                                      mask_of, parse_river, parse_tile, when_mask)


def K(name: str) -> int:
    return BASE[parse_tile(name)]


def make_view(river, scope="riichi", *, dora=(), yakuhai=None, melds=(), seat_wind=1, round_wind=0, **kw) -> View:
    tiles, tsu = parse_river(river)
    n = len(tiles)
    pre = [0] * n
    mel = []
    for i, m in enumerate(melds):
        step = m["after_idx"]
        mel.append(Meld(kind=m["kind"], tiles=(0, 0, 0), called=-1, step=step, event=i))
        if m["kind"] in ("chi", "pon") and step < n:
            pre[step] = 2 if m["kind"] == "chi" else 3
    v = View(scope, tiles, tsu, pre, seat_wind=seat_wind, round_wind=round_wind, dora_kinds=[K(d) for d in dora],
             seen=[0] * 34, melds=mel, **kw)
    if yakuhai is not None:
        v.yakuhai = frozenset(K(y) for y in yakuhai)
    return v


class SlotTests(unittest.TestCase):
    def evalc(self, clue, river, scope="riichi", **kw):
        v = make_view(river, scope, **kw)
        return evaluate_clue(CompiledClue(clue), v), v

    def test_decl_cur_pre1(self):
        r, _ = self.evalc({"slots": {"D": {"at": "decl", "tile": {"kind": "number", "num": [5], "red": True},
                                           "tsu": "tedashi"}}},
                          ["1m", "5mr"])
        self.assertTrue(r.hit)
        r, _ = self.evalc({"slots": {"D": {"at": "decl", "tile": {"kind": "number", "num": [5], "red": True},
                                           "tsu": "tedashi"}}},
                          ["1m", "5mr*"])
        self.assertFalse(r.hit)
        r, _ = self.evalc({"slots": {"D": {"at": "decl", "tile": {"kind": "number"}}}}, ["1m", "2m"], scope="open")
        self.assertFalse(r.hit)          # `decl` does not exist in an open sample
        r, _ = self.evalc({"slots": {"D": {"at": "cur", "tile": {"kind": "number"}}}}, ["1m", "2m"], scope="open")
        self.assertTrue(r.hit)
        r, _ = self.evalc({"slots": {"P": {"at": "pre1", "tile": {"kind": "honor"}}}}, ["E", "2m"])
        self.assertTrue(r.hit)
        r, _ = self.evalc({"slots": {"P": {"at": "pre1"}}}, ["E"])
        self.assertFalse(r.hit)

    def test_last_tedashi_slots(self):
        river = ["1m", "2m*", "3m", "4m*", "5m", "6m*"]
        for name, want in (("lt1", "5m"), ("lt2", "3m"), ("lt3", "1m")):
            r, v = self.evalc({"slots": {"X": {"at": name}}}, river)
            self.assertTrue(r.hit, name)
            self.assertEqual(v.kind[r.assignments[0]["X"]], K(want), name)
        r, _ = self.evalc({"slots": {"X": {"at": "lt4"}}}, river)
        self.assertFalse(r.hit)
        # decl is tedashi -> lt1 is the declaration
        r, v = self.evalc({"slots": {"X": {"at": "lt1"}}}, ["1m", "2m"])
        self.assertEqual(r.assignments[0]["X"], 1)

    def test_scan(self):
        river = ["1m", "E", "5m", "6m", "7m", "8m*", "9m"]
        c = lambda **sc: {"slots": {"X": {"at": {"scan": sc}, "tile": {"kind": "number"}, "tsu": "tedashi"}}}
        r, _ = self.evalc(c(idx=[1, 3], pick="each"), river)
        self.assertEqual([a["X"] for a in r.assignments], [0, 2])
        r, _ = self.evalc(c(idx=[1, 99], pick="first"), river)
        self.assertEqual([a["X"] for a in r.assignments], [0])
        r, _ = self.evalc(c(idx=[1, 99], pick="last"), river)
        self.assertEqual([a["X"] for a in r.assignments], [6])
        r, _ = self.evalc(c(idx=[7, 99], pick="each"), river)
        self.assertEqual([a["X"] for a in r.assignments], [6])
        # before / after another slot
        clue = {"slots": {"B": {"at": "lt1", "tile": {"kind": "number"}},
                          "A": {"at": {"scan": {"before": "B", "pick": "last"}},
                                "tile": {"kind": "number", "suit": {"same_as": "B"}}, "tsu": "tedashi"}}}
        r, _ = self.evalc(clue, river)
        self.assertEqual([(a["B"], a["A"]) for a in r.assignments], [(6, 4)])
        clue = {"slots": {"B": {"at": {"scan": {"idx": [1, 1]}}},
                          "A": {"at": {"scan": {"after": "B", "pick": "each"}}, "tile": {"kind": "honor"}}}}
        r, _ = self.evalc(clue, river)
        self.assertEqual([(a["B"], a["A"]) for a in r.assignments], [(0, 1)])

    def test_scan_meld_windows_and_call_discard(self):
        river = ["E", "N", "5p", "4p", "P*", "6p"]
        melds = [{"after_idx": 1, "kind": "pon"}, {"after_idx": 3, "kind": "chi"}]
        base = {"at": {"scan": {"after_last_meld": True}}, "tile": {"kind": "number"}}
        r, _ = self.evalc({"slots": {"X": dict(base)}}, river, scope="open", melds=melds)
        # 4p (the chi discard) counts without exclusion
        self.assertEqual([a["X"] for a in r.assignments], [3, 5])
        ex = {"slots": {"X": {"at": {"scan": {"after_last_meld": True, "exclude_call_discard": True}},
                              "tile": {"kind": "number"}}}}
        r, _ = self.evalc(ex, river, scope="open", melds=melds)
        self.assertEqual([a["X"] for a in r.assignments], [5])
        first = {"slots": {"X": {"at": {"scan": {"after_first_meld": True}}}}}
        r, _ = self.evalc(first, river, scope="open", melds=melds)
        self.assertEqual([a["X"] for a in r.assignments], [1, 2, 3, 4, 5])

    def test_before_meld(self):
        river = ["3m", "4m", "E", "5m"]
        melds = [{"after_idx": 3, "kind": "pon"}]
        clue = {"slots": {"M": {"meld": "last", "kind": "pon"},
                          "X": {"at": {"before_meld": "M", "pick": "last"}, "tile": {"kind": "honor"},
                                "tsu": "tedashi"}}}
        r, _ = self.evalc(clue, river, scope="open", melds=melds)
        self.assertEqual([a["X"] for a in r.assignments], [2])
        melds = [{"after_idx": 2, "kind": "pon"}]
        r, _ = self.evalc(clue, river, scope="open", melds=melds)
        self.assertFalse(r.hit)

    def test_span(self):
        clue = {"slots": {"Z": {"span": {"idx": [1, 6], "per_suit": True, "min_width": 3}}}}
        r, _ = self.evalc(clue, ["3s", "E", "9s", "5m", "6m"])
        self.assertEqual([a["Z"] for a in r.assignments], [("suit", 2, 3, 9)])
        r, _ = self.evalc(clue, ["3s", "E", "5s", "5m", "6m"])
        self.assertFalse(r.hit)
        tiles = eval_tiles(make_view(["3s", "9s"]), {"of": "Z", "fn": "between"}, {"Z": ("suit", 2, 3, 9)})
        self.assertEqual(tiles, mask_of(K(f"{d}s") for d in range(4, 9)))
        tiles = eval_tiles(make_view(["3s", "9s"]), {"of": "Z", "fn": "outside"}, {"Z": ("suit", 2, 3, 8)})
        self.assertEqual(tiles, mask_of(K(f"{d}s") for d in (1, 2, 9)))

    def test_others_early_and_suit_by(self):
        rivers = {1: [K("5m"), K("E")], 2: [K("5m"), K("1p")], 3: [K("9m"), K("5m")]}
        v = make_view(["1m"])
        v.others_fn = lambda rel, hi: rivers[rel][:hi]
        clue = lambda m: {"slots": {"Y": {"others_early": {"idx": [1, 6], "min_seats": m}, "tile": {"kind": "number"}}}}
        r = evaluate_clue(CompiledClue(clue(2)), v)
        self.assertEqual([a["Y"] for a in r.assignments], [("kind", K("5m"))])
        r = evaluate_clue(CompiledClue(clue(3)), v)
        self.assertTrue(r.hit)
        r = evaluate_clue(CompiledClue(clue(4)), v)
        self.assertFalse(r.hit)
        sb = {"slots": {"S": {"suit_by": {"fn": "suit_discarded_by_others", "idx": [1, 6], "min_count": 3}}}}
        r = evaluate_clue(CompiledClue(sb), v)
        self.assertEqual([a["S"][1] for a in r.assignments], [0])        # man: 5m, 5m, 9m, 5m = 4 tiles >= 3
        dom = {"slots": {"S": {"suit_by": {"fn": "other_two_suits_dominate", "idx": [1, 6], "min_count": 4}}}}
        r, _ = self.evalc(dom, ["1m", "2m", "3p", "4p", "E"])
        self.assertEqual([a["S"][1] for a in r.assignments], [2])
        r, _ = self.evalc(dom, ["1m", "2m", "3p", "4s", "E"])
        self.assertFalse(r.hit)
        r, _ = self.evalc(dom, ["1m", "2m", "3m", "4m", "E"])           # two suits absent
        self.assertEqual(sorted(a["S"][1] for a in r.assignments), [1, 2])

    def test_suit_by_melds_single_suit(self):
        mk = lambda ks: [Meld("chi" if k[0] == "c" else "pon", tuple(parse_tile(t) for t in k[1:]), parse_tile(k[1]), 1,
                              i) for i, k in enumerate(ks)]
        sb = {"slots": {"S": {"suit_by": {"fn": "melds_single_suit", "min_melds_with_suit": 1}}}}
        v = make_view(["1m"], "open")
        v.melds = mk([("c", "3s", "4s", "5s"), ("p", "E", "E", "E")])
        self.assertEqual([a["S"][1] for a in evaluate_clue(CompiledClue(sb), v).assignments], [2])
        v.melds = mk([("c", "3s", "4s", "5s"), ("c", "3m", "4m", "5m")])
        self.assertFalse(evaluate_clue(CompiledClue(sb), v).hit)
        v.melds = mk([("p", "E", "E", "E")])
        self.assertFalse(evaluate_clue(CompiledClue(sb), v).hit)

    def test_tile_types(self):
        v = make_view(["1m"])
        v.seen = [0] * 34
        v.seen[3] = 2
        v.seen[5] = 1
        clue = {"slots": {"T": {"tile_types": {"visible_at_decl": [1, 2]}}}}
        r = evaluate_clue(CompiledClue(clue), v)
        self.assertEqual([a["T"][1] for a in r.assignments], [3, 5])
        self.assertEqual(eval_tiles(v, {"of": "T"}, r.assignments[0]), 1 << 3)

    def test_meld_slot(self):
        def meld(kind, tiles, called, step=1):
            return Meld(kind, tuple(parse_tile(t) for t in tiles), parse_tile(called), step, 0)
        v = make_view(["1m", "5m"], "open")
        cases = [
            # 45 two-sided waiting on 3
            (meld("chi", ["3m", "4m", "5m"], "3m"), {"kind": "chi", "via": "ryanmen"}, True),
            (meld("chi", ["3m", "4m", "5m"], "5m"), {"kind": "chi", "via": "ryanmen"}, True),
            (meld("chi", ["3m", "4m", "5m"], "4m"), {"kind": "chi", "via": "ryanmen"}, False),    # kanchan
            (meld("chi", ["1m", "2m", "3m"], "3m"), {"kind": "chi", "via": "ryanmen"}, False),    # 12 eats 3
            (meld("chi", ["7m", "8m", "9m"], "7m"), {"kind": "chi", "via": "ryanmen"}, False),    # 89 eats 7
            # 23 eats 1: waits on 1 and 4
            (meld("chi", ["1m", "2m", "3m"], "1m"), {"kind": "chi", "via": "ryanmen"}, True),
            (meld("chi", ["2m", "3m", "4m"], "3m"), {"kind": "chi", "edge_sequence": True}, True),
            (meld("chi", ["3m", "4m", "5m"], "3m"), {"kind": "chi", "edge_sequence": True}, False),
            (meld("chi", ["3m", "4m", "5m"], "3m"), {"called": {"num": [3]}}, True),
            (meld("chi", ["3m", "4m", "5m"], "3m"), {"called": {"num": [4]}}, False),
            (meld("pon", ["E", "E", "E"], "E"), {"kind": "chi"}, False),
            (meld("pon", ["E", "E", "E"], "E"), {"kind": "pon"}, True),
        ]
        for m, spec, want in cases:
            v.melds = [m]
            r = evaluate_clue(CompiledClue({"slots": {"M": {"meld": "last", **spec}}}), v)
            self.assertEqual(r.hit, want, (m, spec))

    def test_passed_slot(self):
        v = make_view(["1m", "2m"], "open")
        v.passed_fn = lambda: [(K("3m"), 1, 0), (K("5m"), 3, 0), (K("7m"), 5, 0), (K("8m"), 2, 2)]
        clue = lambda t, s: {"slots": {"Y": {"passed": {"from": "kamicha", "own_turns": t, "own_tedashi_since": s}}}}
        self.assertEqual([a["Y"][1] for a in evaluate_clue(CompiledClue(clue([0, 3], 0)), v).assignments],
                         [K("3m"), K("5m")])
        self.assertEqual([a["Y"][1] for a in evaluate_clue(CompiledClue(clue([4, 99], 0)), v).assignments], [K("7m")])
        self.assertEqual([a["Y"][1] for a in evaluate_clue(CompiledClue(clue([0, 3], [1, 99])), v).assignments],
                         [K("8m")])


class RequireTests(unittest.TestCase):
    def hit(self, clue, river, scope="riichi", **kw):
        return evaluate_clue(CompiledClue(clue), make_view(river, scope, **kw)).hit

    def test_count_ratio(self):
        river = ["3m", "E", "4p", "5s*", "6m", "7m"]
        mid = {"kind": "number", "num": [3, 4, 5, 6, 7]}
        self.assertTrue(self.hit({"require": [{"count": {"tile": mid, "tsu": "tedashi", "idx": [1, 6], "ge": 4}}]},
                                 river))
        self.assertFalse(self.hit({"require": [{"count": {"tile": mid, "tsu": "tedashi", "idx": [1, 6], "ge": 5}}]},
                                  river))
        self.assertTrue(self.hit({"require": [{"count": {"tile": mid, "tsu": "any", "idx": [1, 6], "ge": 5, "le": 5}}]},
                                 river))
        self.assertTrue(self.hit({"require": [{"count": {"tile": mid, "idx": [1, 3], "le": 2}}]}, river))
        self.assertTrue(self.hit({"require": [{"ratio": {"tile": mid, "tsu": "any", "idx": [1, 99], "ge": 0.8}}]},
                                 river))
        self.assertFalse(self.hit({"require": [{"ratio": {"tile": mid, "tsu": "any", "idx": [1, 99], "ge": 0.9}}]},
                                  river))
        clue = {"slots": {"B": {"at": "lt1", "tile": {"kind": "number"}}},
                "require": [{"count": {"tile": {"kind": "honor"}, "tsu": "tedashi", "side": "before", "of": "B",
                                       "ge": 1}},
                            {"count": {"tile": {"kind": "number", "num": [7]}, "side": "after", "of": "B", "le": 0}}]}
        self.assertTrue(self.hit(clue, river))

    def test_gap_tedashi_after(self):
        river = ["1m", "2p", "3p", "4p", "2m"]
        clue = lambda lo, hi: {"slots": {"B": {"at": "lt1"},
                                         "A": {"at": {"scan": {"before": "B", "pick": "last"}},
                                               "tile": {"kind": "number", "suit": {"same_as": "B"}}}},
                               "require": [{"gap": {"between": ["A", "B"], "discards": [lo, hi]}}]}
        self.assertTrue(self.hit(clue(3, 3), river))
        self.assertFalse(self.hit(clue(0, 2), river))
        ta = lambda ge = None, le = None: {"slots": {"X": {"at": {"scan": {"idx": [1, 1]}}}},
                                       "require": [{"tedashi_after": {"slot": "X",
                                                                      **({"ge": ge} if ge is not None else {}),
                                                                      **({"le": le} if le is not None else {})}}]}
        self.assertTrue(self.hit(ta(ge=4), river))
        self.assertFalse(self.hit(ta(ge=5), river))
        self.assertFalse(self.hit(ta(le=0), river))
        self.assertTrue(self.hit(ta(le=0), ["1m", "2p*", "3p*"]))

    def test_before_tenpai_origin(self):
        clue = {"slots": {"X": {"at": {"scan": {"pick": "each"}}, "tile": {"kind": "number", "dora": True}}},
                "require": [{"before_tenpai_origin": {"slot": "X"}}]}
        self.assertTrue(self.hit(clue, ["5m", "E", "S"], dora=["5m"], jpos=2))
        self.assertFalse(self.hit(clue, ["5m", "E", "S"], dora=["5m"], jpos=0))

    def test_patterns(self):
        for river, want in ((["2p", "5m", "4p", "7m"], True), (["2p", "5m", "4p", "9m"], False),
                            (["E", "2p", "5m", "1m*", "4p", "7m"], True), (["2p", "E", "5m", "1m*", "4p", "7m"], False),
                            (["2p", "5m", "4p", "7p"], False)):
            self.assertEqual(E.pattern_crossed_kanchan_last4(make_view(river)), want, river)
        for river, want in ((["8s", "4s", "1s", "6s"], True), (["8s", "4s", "5s", "6s"], False),
                            (["8s", "4s", "1m", "6s"], False), (["8s", "4s", "6s"], False),
                            (["8s", "9s*", "4s", "1s", "6s"], True)):
            self.assertEqual(E.pattern_scattered_same_suit_last4(make_view(river)), want, river)

    def test_k_of(self):
        mid = {"kind": "number", "num": [3, 4, 5, 6, 7]}
        c1 = {"count": {"tile": mid, "tsu": "tedashi", "idx": [1, 6], "ge": 4}}
        c2 = {"count": {"tile": {"kind": "honor"}, "idx": [1, 6], "ge": 1}}
        c3 = {"count": {"tile": {"kind": "honor"}, "idx": [1, 6], "ge": 3}}
        river = ["3m", "4m", "5m", "6m", "E", "7m"]
        self.assertTrue(self.hit({"require": [{"k_of": {"k": 2, "of": [c1, c2, c3]}}]}, river))
        self.assertFalse(self.hit({"require": [{"k_of": {"k": 3, "of": [c1, c2, c3]}}]}, river))

    def test_follow_and_extra_tedashi(self):
        v = make_view(["1m", "2m"])
        v.follow_fn = lambda any_seat = False: 2
        self.assertTrue(evaluate_clue(CompiledClue({"require": [{"follow_count": {"ge": 2}}]}), v).hit)
        self.assertFalse(evaluate_clue(CompiledClue({"require": [{"follow_count": {"ge": 3}}]}), v).hit)
        river = ["E", "N", "5p", "4p", "P*", "6p", "7p*", "8p"]
        melds = [{"after_idx": 1, "kind": "pon"}, {"after_idx": 3, "kind": "chi"}]
        for key, ge, want in (("extra_tedashi_since_last_meld", 2, True), ("extra_tedashi_since_last_meld", 3, False),
                              ("extra_tedashi_since_first_meld", 3, True),
                              ("extra_tedashi_since_first_meld", 4, False)):
            clue = {"require": [{key: {"ge": ge}}]}
            self.assertEqual(self.hit(clue, river, "open", melds=melds), want, (key, ge))
        self.assertTrue(self.hit({"require": [{"extra_tedashi_since_last_meld": {"le": 2}}]}, river, "open",
                                 melds=melds))
        self.assertFalse(self.hit({"require": [{"extra_tedashi_since_last_meld": {"ge": 0}}]}, ["1m"], "open"))

    def test_meld_discard_and_visible_before_call(self):
        m = Meld("chi", tuple(parse_tile(t) for t in ("3m", "4m", "5m")), parse_tile("3m"), 1, 0)
        v = make_view(["1m", "2m"], "open", melds=[])
        v.melds = [m]
        clue = {"slots": {"M": {"meld": "last", "kind": "chi"}, "X": {"at": "cur", "tile": {"kind": "number"}}},
                "require": [{"meld_discard": {"meld": "M", "discard": "X", "fn": "adjacent_to_sequence"}}]}
        self.assertTrue(evaluate_clue(CompiledClue(clue), v).hit)          # chi 345, discard 2m = a-1
        v2 = make_view(["1m", "6m"], "open")
        v2.melds = [m]
        self.assertTrue(evaluate_clue(CompiledClue(clue), v2).hit)         # 6m = a+3
        v3 = make_view(["1m", "7m"], "open")
        v3.melds = [m]
        self.assertFalse(evaluate_clue(CompiledClue(clue), v3).hit)
        v4 = make_view(["1m", "6p"], "open")
        v4.melds = [m]
        self.assertFalse(evaluate_clue(CompiledClue(clue), v4).hit)
        c2 = {"slots": {"M": {"meld": "last", "kind": "chi"}},
              "require": [{"visible_before_call": {"meld": "M", "tile": {"kind": "number", "num": [3]}, "ge": 3}}]}
        v.call_seen_fn = lambda meld, k, kam = False: 1 if k in (K("3m"), K("3p")) else 0
        self.assertFalse(evaluate_clue(CompiledClue(c2), v).hit)
        v.call_seen_fn = lambda meld, k, kam = False: 1 if k in (K("3m"), K("3p"), K("3s")) else 0
        self.assertTrue(evaluate_clue(CompiledClue(c2), v).hit)


class FilterTests(unittest.TestCase):
    def ok(self, spec, tile, env=None, v=None, p=0):
        v = v or make_view(["1m"])
        return Flt(spec).ok(v, parse_tile(tile), p, env or {})

    def test_basic_keys(self):
        self.assertTrue(self.ok({"kind": "number"}, "5m"))
        self.assertFalse(self.ok({"kind": "number"}, "E"))
        self.assertTrue(self.ok({"kind": "honor"}, "E"))
        self.assertTrue(self.ok({"kind": "yaochu"}, "1p"))
        self.assertTrue(self.ok({"kind": "yaochu"}, "P"))
        self.assertFalse(self.ok({"kind": "yaochu"}, "2p"))
        self.assertTrue(self.ok({"kind": "any"}, "E"))
        self.assertTrue(self.ok({"num": [2, 8]}, "8s"))
        self.assertFalse(self.ok({"num": [2, 8]}, "E"))
        self.assertTrue(self.ok({"red": True}, "5mr"))
        self.assertFalse(self.ok({"red": True}, "5m"))
        self.assertTrue(self.ok({"red": False}, "5m"))
        self.assertTrue(self.ok({"tiles": ["E", "P"]}, "P"))
        self.assertFalse(self.ok({"tiles": ["E", "P"]}, "F"))

    def test_honor_classes_and_dora(self):
        v = make_view(["1m"], seat_wind=1, round_wind=0)                 # seat south, round east
        for tile, classes, want in (("P", ["yakuhai"], True), ("E", ["yakuhai"], True), ("S", ["yakuhai"], True),
                                    ("W", ["yakuhai"], False), ("W", ["guest_wind"], True), ("N", ["guest_wind"], True),
                                    ("E", ["guest_wind"], False), ("W", ["non_yakuhai"], True),
                                    ("P", ["non_yakuhai"], False),
                                    ("5m", ["yakuhai"], False)):
            self.assertEqual(self.ok({"kind": "honor", "honor": classes}, tile, v=v), want, (tile, classes))
        v = make_view(["1m"], dora=["5m", "E"])
        self.assertTrue(self.ok({"dora": True}, "5mr", v=v))
        self.assertTrue(self.ok({"dora": True}, "E", v=v))
        self.assertFalse(self.ok({"dora": True}, "6m", v=v))
        self.assertTrue(self.ok({"dora": False}, "6m", v=v))

    def test_relative_keys(self):
        v = make_view(["5m", "3p"])
        env = {"B": 0}
        self.assertTrue(self.ok({"suit": {"same_as": "B"}}, "9m", env, v))
        self.assertFalse(self.ok({"suit": {"same_as": "B"}}, "9p", env, v))
        self.assertTrue(self.ok({"suit": {"other_than": "B"}}, "9p", env, v))
        self.assertFalse(self.ok({"suit": {"other_than": "B"}}, "E", env, v))
        self.assertTrue(self.ok({"num_rel": {"to": "B", "absdelta": [1, 2]}}, "7m", env, v))
        self.assertFalse(self.ok({"num_rel": {"to": "B", "absdelta": [1, 2]}}, "8m", env, v))
        self.assertFalse(self.ok({"num_rel": {"to": "B", "absdelta": [1, 2]}}, "7p", env, v))
        self.assertTrue(self.ok({"inner_than": "B"}, "4m", {"B": 1}, make_view(["1m", "1p"])))
        self.assertTrue(self.ok({"same_tile_as": "B"}, "5mr", env, v))
        self.assertFalse(self.ok({"same_tile_as": "B"}, "6m", env, v))
        self.assertTrue(self.ok({"near_or_same_as": "B"}, "5mr", env, v))
        self.assertTrue(self.ok({"near_or_same_as": "B"}, "3m", env, v))
        self.assertFalse(self.ok({"near_or_same_as": "B"}, "2m", env, v))
        self.assertFalse(self.ok({"near_or_same_as": "B"}, "4p", env, v))
        vh = make_view(["E"])
        self.assertTrue(self.ok({"near_or_same_as": "B"}, "E", {"B": 0}, vh))
        self.assertFalse(self.ok({"near_or_same_as": "B"}, "S", {"B": 0}, vh))
        m = Meld("chi", tuple(parse_tile(t) for t in ("3m", "4m", "5m")), parse_tile("3m"), 1, 0)
        self.assertTrue(self.ok({"not_in_meld": "M"}, "6m", {"M": ("meld", m)}, v))
        self.assertFalse(self.ok({"not_in_meld": "M"}, "4m", {"M": ("meld", m)}, v))
        self.assertTrue(self.ok({"suit": {"same_as": "S"}}, "1s", {"S": ("suit", 2, 0, 0)}, v))
        self.assertTrue(self.ok({"suit": {"other_than": "S"}}, "1m", {"S": ("suit", 2, 0, 0)}, v))

    def test_visible_before(self):
        v = make_view(["E", "E"])
        v.visible_fn = lambda p: [1, 2][p]
        self.assertTrue(self.ok({"visible_before": [1, 1]}, "E", v=v, p=0))
        self.assertFalse(self.ok({"visible_before": [1, 1]}, "E", v=v, p=1))
        with self.assertRaises(ValueError):                       # a view without visible counts cannot answer
            self.ok({"visible_before": [0, 0]}, "E", v=make_view(["E"]), p=0)


class TileExpressionTests(unittest.TestCase):
    def tiles(self, expr, river=("5m",), env=None, **kw):
        v = make_view(list(river), **kw)
        return eval_tiles(v, expr, env if env is not None else {"X": 0})

    def names(self, mask):
        return sorted(E.tile_name(k) for k in E.bits(mask))

    def test_functions(self):
        cases = {
            "outer1": (["8m"], ["9m"]), "outer1_low": (["2m"], ["1m"]), "outer1_5": (["5m"], ["4m", "6m"]),
            "inner2": (["2m"], ["4m"]), "inner2_hi": (["8m"], ["6m"]), "inner2_5": (["5m"], []),
            "around": (["5m"], ["3m", "4m", "6m", "7m"]), "around_edge": (["1m"], ["2m", "3m"]),
            "urasuji": (["5m"], ["1m", "4m", "6m", "9m"]), "suji": (["5m"], ["2m", "8m"]),
            "offset2": (["3m"], ["1m", "5m"]), "penchan_wait_1": (["1m"], ["3m"]), "penchan_wait_9": (["9m"], ["7m"]),
            "penchan_wait_5": (["5m"], []),
        }
        for label, (river, want) in cases.items():
            fn = label.split("_")[0] if label.split("_")[0] != "penchan" else "penchan_wait"
            self.assertEqual(self.names(self.tiles({"of": "X", "fn": fn}, river)), sorted(want), label)
        self.assertEqual(self.names(self.tiles({"of": "X", "fn": ["outer1", "inner2"]}, ["2m"])), ["1m", "4m"])
        self.assertEqual(self.names(self.tiles({"of": "X", "fn": "around"}, ["E"])), [])

    def test_between_of_two_positions(self):
        self.assertEqual(self.names(self.tiles({"of": ["A", "B"], "fn": "between"}, ["3m", "1m"], {"A": 0, "B": 1})),
                         ["2m"])
        self.assertEqual(self.names(self.tiles({"of": ["A", "B"], "fn": "between"}, ["3m", "1p"], {"A": 0, "B": 1})),
                         [])

    def test_suit_nums_honors_all_number(self):
        env = {"Y": 1}
        self.assertEqual(self.names(self.tiles({"suit_of": "Y", "nums": [2, 5]}, ["1m", "3p"], env)), ["2p", "5p"])
        v = make_view(["1m"])
        v.seen = [0] * 34
        v.seen[27] = 1
        v.seen[28] = 2
        v.seen[31] = 1
        for name, want in (("visible_1", ["E", "P"]), ("visible_0_or_2", ["S", "W", "N", "F", "C"]),
                           ("visible_0", ["W", "N", "F", "C"]), ("yakuhai_visible_0", ["F", "C"]),
                           ("non_yakuhai_visible_0", ["W", "N"]), ("any", list("ESWNPFC"))):
            v.seat_wind, v.round_wind = 0, 0
            v.yakuhai = frozenset({31, 32, 33, 27})
            self.assertEqual(self.names(eval_tiles(v, {"honors": name}, {})), sorted(want), name)
        got = eval_tiles(v, {"all_number": True, "except": {"of": "X", "fn": "around"}}, {"X": 0})
        self.assertEqual(E.mask_of(range(27)) & ~got, mask_of(K(t) for t in ("2m", "3m")))      # 1m around = {2m, 3m}
        self.assertEqual(bin(got).count("1"), 27 - 2)

    def test_suji_exclusive_and_protected_and_no_chance(self):
        v = make_view(["4m", "7m", "1p"])
        v.seen = [0] * 34
        # 4m -> suji 1m, 7m; 7m is the target's own discard (genbutsu)
        env = {"B": 0}
        got = eval_tiles(v, {"of": "B", "fn": "suji", "exclusive": True}, env)
        self.assertEqual(self.names(got), ["1m"])          # 1m is also 4m's suji only; 7m is a genbutsu
        # 4m and 1m: 1m is genbutsu, 4m's suji 7m is also suji of... only 4m's
        v2 = make_view(["4m", "1m", "3p"])
        got = eval_tiles(v2, {"of": "B", "fn": "suji", "exclusive": True}, {"B": 0})
        self.assertEqual(self.names(got), ["7m"])
        # suji of 2m = 5m (genbutsu) -> none; 5m's suji = 2m (genbutsu), 8m
        v3 = make_view(["2m", "5m"])
        self.assertEqual(self.names(eval_tiles(v3, {"of": "B", "fn": "suji", "exclusive": True}, {"B": 1})), ["8m"])
        v4 = make_view(["4m", "E", "9p"])
        self.assertEqual(self.names(eval_tiles(v4, {"fn": "suji_protected"}, {})), ["1m", "6p", "7m"])
        seen = [0] * 34
        seen[K("2m")] = 4
        self.assertIn("1m", self.names(E.mask_of(E.bits(E.no_chance_mask(seen)))))   # 1m only via {2,3}
        seen = [0] * 34
        seen[K("5m")] = 4
        self.assertEqual(E.no_chance_mask(seen), 0)          # every tile still has an open pattern
        seen = [0] * 34
        seen[K("2m")] = 4
        seen[K("4m")] = 4
        nc = E.no_chance_mask(seen)
        self.assertEqual(self.names(nc), ["1m", "2m", "3m"])   # 3m: {4,5} and {1,2} both blocked; 1m: only {2,3}
        seen = [0] * 34
        seen[K("4m")] = 4
        nc = E.no_chance_mask(seen)
        self.assertEqual(self.names(nc), ["2m"])            # 2m only has {3,4}; 3m still has {1,2}; 6m has {7,8}
        seen = [0] * 34
        seen[K("8m")] = 4
        # 9m: only {7,8}; 6m keeps {4,5}; 7m {9}? {8,9} blocked, {5,6} open
        self.assertEqual(self.names(E.no_chance_mask(seen)), ["9m"])
        self.assertFalse(E.no_chance_mask(seen) >> K("E") & 1)

    def test_sequence_suji_end(self):
        m = Meld("chi", tuple(parse_tile(t) for t in ("3m", "4m", "5m")), parse_tile("3m"), 1, 0)
        v = make_view(["1m", "2m"], "open")
        env = {"X": 1, "M": ("meld", m)}
        self.assertEqual(self.names(eval_tiles(v, {"of": "X", "fn": "sequence_suji_end", "meld": "M"}, env)), ["5m"])
        v = make_view(["1m", "6m"], "open")
        self.assertEqual(self.names(eval_tiles(v, {"of": "X", "fn": "sequence_suji_end", "meld": "M"}, env)), ["3m"])
        v = make_view(["1m", "7m"], "open")
        self.assertEqual(eval_tiles(v, {"of": "X", "fn": "sequence_suji_end", "meld": "M"}, env), 0)


class TornTests(unittest.TestCase):
    def counts(self, tiles):
        c = [0] * 34
        for t in tiles:
            c[K(t)] += 1
        return c

    def torn(self, hand_after, discard):
        return E.torn_scalar(self.counts(hand_after), K(discard))

    def test_ryanmen(self):
        self.assertEqual(self.torn(["4m", "9p"], "5m") & E.TORN_RYANMEN, E.TORN_RYANMEN)    # 4 5 two-sided
        self.assertEqual(self.torn(["6m"], "5m") & E.TORN_RYANMEN, E.TORN_RYANMEN)
        self.assertEqual(self.torn(["2m"], "1m") & E.TORN_RYANMEN, 0)                        # 1 2 is penchan
        self.assertEqual(self.torn(["3m"], "2m") & E.TORN_RYANMEN, E.TORN_RYANMEN)           # 2 3 smaller=2
        self.assertEqual(self.torn(["8m"], "9m") & E.TORN_RYANMEN, 0)
        self.assertEqual(self.torn(["7m"], "8m") & E.TORN_RYANMEN, E.TORN_RYANMEN)           # 7 8 smaller=7
        self.assertEqual(self.torn(["4m", "5m"], "3m") & E.TORN_RYANMEN, 0)                 # 3 4 5 is a group
        self.assertEqual(self.torn(["3m", "3m", "4m"], "3m") & E.TORN_RYANMEN, 0)          # c[3]=3 -> group
        self.assertEqual(self.torn(["4m", "4m"], "5m") & E.TORN_RYANMEN, E.TORN_RYANMEN)
        self.assertEqual(self.torn(["5m"], "5m") & E.TORN_RYANMEN, 0)                        # c[X]=2 -> not single

    def test_kanchan_penchan_pair_group(self):
        self.assertEqual(self.torn(["3m"], "1m") & E.TORN_KANCHAN, E.TORN_KANCHAN)
        self.assertEqual(self.torn(["2m", "3m"], "1m") & E.TORN_KANCHAN, 0)                 # in group 123
        self.assertEqual(self.torn(["2m", "3m"], "4m") & E.TORN_KANCHAN, 0)                 # 234 group
        # 1 _ 3 : 2 and the neighbours absent
        self.assertEqual(self.torn(["3m", "4m"], "1m") & E.TORN_KANCHAN, E.TORN_KANCHAN)
        self.assertEqual(self.torn(["4m", "5m"], "6m") & E.TORN_KANCHAN, 0)
        self.assertEqual(self.torn(["3m"], "5m") & E.TORN_KANCHAN, E.TORN_KANCHAN)
        self.assertEqual(self.torn(["2m"], "1m") & E.TORN_PENCHAN, E.TORN_PENCHAN)
        self.assertEqual(self.torn(["1m"], "2m") & E.TORN_PENCHAN, E.TORN_PENCHAN)
        self.assertEqual(self.torn(["9m"], "8m") & E.TORN_PENCHAN, E.TORN_PENCHAN)
        self.assertEqual(self.torn(["8m"], "9m") & E.TORN_PENCHAN, E.TORN_PENCHAN)
        self.assertEqual(self.torn(["3m"], "2m") & E.TORN_PENCHAN, 0)
        self.assertEqual(self.torn(["E"], "E") & E.TORN_PAIR, E.TORN_PAIR)
        self.assertEqual(self.torn([], "E") & E.TORN_PAIR, 0)
        self.assertEqual(self.torn(["E", "E"], "E") & E.TORN_GROUP, E.TORN_GROUP)
        self.assertEqual(self.torn(["5m"], "5m") & E.TORN_PAIR, E.TORN_PAIR)
        # 5 5 6: no sequence uses a 5
        self.assertEqual(self.torn(["5m", "6m"], "5m") & E.TORN_PAIR, E.TORN_PAIR)
        self.assertEqual(self.torn(["5m", "4m", "6m"], "5m") & E.TORN_PAIR, 0)             # 456 uses a 5
        self.assertEqual(self.torn(["4m", "6m"], "5m") & E.TORN_GROUP, E.TORN_GROUP)
        self.assertEqual(self.torn(["5m", "5m"], "5m") & E.TORN_GROUP, E.TORN_GROUP)

    def test_vector_matches_scalar(self):
        rng = random.Random(7)
        hands, kinds, want = [], [], []
        for _ in range(4000):
            c = [0] * 34
            for _ in range(rng.randint(8, 13)):
                k = rng.choice(list(range(0, 9)) + list(range(9, 12)) + list(range(27, 31)) + list(range(18, 21)))
                if c[k] < 4:
                    c[k] += 1
            k = rng.choice(list(range(0, 12)) + list(range(18, 23)) + list(range(27, 34)))
            if c[k] >= 4:
                continue
            hands.append(c)
            kinds.append(k)
            want.append(E.torn_scalar(c, k))
        got = E.torn_vector(np.array(hands, dtype=np.uint8), np.array(kinds))
        self.assertEqual(list(got), want)
        self.assertGreaterEqual(len({w for w in want}), 6)


class WhenTests(unittest.TestCase):
    def cols(self, **kw):
        base = {"decl_turn": np.array([8, 3, 12]), "is_first": np.array([True, False, True]),
                "double": np.array([False, True, False]), "dealer": np.array([True, False, False]),
                "round_wind": np.array([0, 1, 0]), "own_idx": np.array([4, 7, 14]),
                "n_open_melds": np.array([3, 2, 1]), "after_call": np.array([1, 2, 0]),
                "meld_kind_bits": np.array([0b0011, 0b0110, 0b0010]),
                "meld_kinds_present": np.array([E.mask_of([K("3m"), K("4m")]), E.mask_of([K("1m"), K("E")]),
                                                E.mask_of([K("E")])], dtype=np.uint64),
                "last_meld_yakuhai": np.array([False, True, True]), "dora_is_yakuhai": np.array([True, False, True]),
                "extra_ted_last": np.array([0, 1, 3])}
        base.update(kw)
        return base

    def mask(self, when):
        return list(when_mask(when, self.cols(), 3))

    def test_keys(self):
        self.assertEqual(self.mask({"decl_turn": [6, 99]}), [True, False, True])
        self.assertEqual(self.mask({"riichi_kind": "first"}), [True, False, True])
        self.assertEqual(self.mask({"riichi_kind": "chase"}), [False, True, False])
        self.assertEqual(self.mask({"double_riichi": True}), [False, True, False])
        self.assertEqual(self.mask({"dealer": True, "round_wind": "E"}), [True, False, False])
        self.assertEqual(self.mask({"round_wind": "S"}), [False, True, False])
        self.assertEqual(self.mask({"own_idx": [1, 6]}), [True, False, False])
        self.assertEqual(self.mask({"melds_count": [2, 3]}), [True, True, False])
        self.assertEqual(self.mask({"melds_all_kinds": ["pon", "daiminkan", "kakan"]}), [False, True, True])
        self.assertEqual(self.mask({"melds_all_kinds": ["chi", "pon"]}), [True, False, True])
        self.assertEqual(self.mask({"after_call": "chi"}), [True, False, False])
        self.assertEqual(self.mask({"after_call": "pon"}), [False, True, False])
        self.assertEqual(self.mask({"after_call": "none"}), [False, False, True])
        self.assertEqual(self.mask({"last_meld_yakuhai": True}), [False, True, True])
        self.assertEqual(self.mask({"dora_is_yakuhai": True}), [True, False, True])
        self.assertEqual(self.mask({"meld_tiles_all": {"kind": "number", "num": [2, 3, 4, 5, 6, 7, 8]}}),
                         [True, False, False])
        self.assertEqual(self.mask({"meld_tiles_any": {"kind": "yaochu"}}), [False, True, True])
        self.assertEqual(self.mask({"row_melds_cell": [[1, 3], [2, 2], [3, 1]]}), [True, True, True])
        self.assertEqual(self.mask({"row_melds_cell": [[1, 3]]}), [True, False, False])
        with self.assertRaises(ValueError):
            when_mask({"nonsense": 1}, self.cols(), 3)


class VariantExtensionTests(unittest.TestCase):
    """Words of the language that rule variants use."""

    def hit(self, clue, river, scope="riichi", **kw):
        return evaluate_clue(CompiledClue(clue), make_view(river, scope, **kw))

    def ok(self, spec, tile, v=None, p=0, env=None):
        v = v or make_view(["1m"])
        return Flt(spec).ok(v, parse_tile(tile), p, env or {})

    def names(self, mask):
        return sorted(E.tile_name(k) for k in E.bits(mask))

    def test_filter_words(self):
        v = make_view(["1m"], dora=["7p"])
        self.assertTrue(self.ok({"dora_or_red": True}, "5pr", v=v))
        self.assertTrue(self.ok({"dora_or_red": True}, "7p", v=v))
        self.assertFalse(self.ok({"dora_or_red": True}, "6p", v=v))
        self.assertFalse(self.ok({"dora_or_red": True}, "5p", v=v))            # an ordinary five is neither
        self.assertFalse(self.ok({"dora": True}, "5pr", v=v))                   # `dora` alone ignores the red flag
        self.assertTrue(self.ok({"suit_is": 2}, "5s"))
        self.assertFalse(self.ok({"suit_is": 2}, "5m"))
        self.assertFalse(self.ok({"suit_is": 2}, "E"))
        self.assertTrue(self.ok({"num_ge": 7}, "7m"))
        self.assertFalse(self.ok({"num_ge": 7}, "6m"))
        self.assertFalse(self.ok({"num_ge": 7}, "E"))
        self.assertTrue(self.ok({"num_le": 3}, "3p"))
        self.assertFalse(self.ok({"num_le": 3}, "4p"))
        self.assertTrue(self.ok({"kind_in": ["E", "P"]}, "P"))
        self.assertFalse(self.ok({"kind_in": ["E", "P"]}, "F"))
        self.assertTrue(self.ok({"num_not": [4, 5, 6]}, "3m"))
        self.assertFalse(self.ok({"num_not": [4, 5, 6]}, "5mr"))
        self.assertFalse(self.ok({"num_not": [4, 5, 6]}, "E"))                 # an honour has no number
        vv = make_view(["E", "E"])
        vv.visible_fn = lambda q: [1, 3][q]
        self.assertFalse(self.ok({"visible_ge": 2}, "E", v=vv, p=0))
        self.assertTrue(self.ok({"visible_ge": 2}, "E", v=vv, p=1))
        vv.genbutsu_fn = lambda q: q == 1
        self.assertFalse(self.ok({"genbutsu_all": True}, "E", v=vv, p=0))
        self.assertTrue(self.ok({"genbutsu_all": True}, "E", v=vv, p=1))
        self.assertFalse(self.ok({"genbutsu_all": True}, "E", v=make_view(["E"]), p=0))   # no function: never safe

    def test_span_with_tsumogiri_mode(self):
        span = {"idx": [1, 6], "per_suit": True, "min_width": 3}
        ted = {"slots": {"Z": {"span": span, "tsu": "tedashi"}}}
        self.assertTrue(self.hit(ted, ["3s", "9s"]).hit)
        self.assertFalse(self.hit(ted, ["3s", "9s*"]).hit)                      # the tsumogiri 9s is not counted
        tsu = {"slots": {"Z": {"span": span, "tsu": "tsumogiri"}}}
        self.assertFalse(self.hit(tsu, ["3s", "9s*"]).hit)                      # only 9s counts: width 0
        self.assertTrue(self.hit(tsu, ["3s*", "9s*"]).hit)

    def test_scan_before_meld_takes_any_earlier_discard(self):
        river = ["3m", "E", "S*", "5m"]
        melds = [{"after_idx": 3, "kind": "pon"}]
        scan = {"slots": {"M": {"meld": "last", "kind": "pon"},
                          "X": {"at": {"scan": {"before_meld": "M", "pick": "last"}}, "tile": {"kind": "number"},
                                "tsu": "tedashi"}}}
        r = self.hit(scan, river, "open", melds=melds)
        # the last tedashi number before the claim, not only the one just before it
        self.assertEqual([a["X"] for a in r.assignments], [0])
        adjacent = {"slots": {"M": {"meld": "last", "kind": "pon"},
                              "X": {"at": {"before_meld": "M", "pick": "last"}, "tile": {"kind": "number"},
                                    "tsu": "tedashi"}}}
        self.assertFalse(self.hit(adjacent, river, "open", melds=melds).hit)

    def test_same_suit_relation(self):
        clue = {"slots": {"S": {"suit_by": {"fn": "melds_single_suit", "min_melds_with_suit": 1}},
                          "D": {"suit_by": {"fn": "other_two_suits_dominate", "idx": [1, 6], "min_count": 2}}},
                "require": [{"same_suit": {"a": "S", "b": "D"}}]}
        v = make_view(["1m", "2p"], "open")                              # sou is the only suit never discarded
        v.melds = [Meld("chi", tuple(parse_tile(t) for t in ("3s", "4s", "5s")), parse_tile("3s"), 1, 0)]
        self.assertTrue(evaluate_clue(CompiledClue(clue), v).hit)
        v.melds = [Meld("chi", tuple(parse_tile(t) for t in ("3p", "4p", "5p")), parse_tile("3p"), 1, 0)]
        self.assertFalse(evaluate_clue(CompiledClue(clue), v).hit)

    def test_follow_any_seat_and_call_seen_kamicha(self):
        v = make_view(["1m", "2m"])
        v.follow_fn = lambda any_seat = False: 5 if any_seat else 1
        self.assertFalse(evaluate_clue(CompiledClue({"require": [{"follow_count": {"ge": 2}}]}), v).hit)
        self.assertTrue(evaluate_clue(CompiledClue({"require": [{"follow_count": {"ge": 2, "any_seat": True}}]}),
                                      v).hit)
        m = Meld("chi", tuple(parse_tile(t) for t in ("6m", "7m", "8m")), parse_tile("6m"), 1, 0)
        v2 = make_view(["1m", "2m"], "open")
        v2.melds = [m]
        v2.call_seen_fn = lambda meld, k, kam = False: (1 if kam else 3) if k == K("3m") else 0
        clue = lambda extra: {"slots": {"M": {"meld": "last", "kind": "chi"}},
                              "require": [{"visible_before_call": {"meld": "M", "tile": {"kind": "number", "num": [3]},
                                                                   "ge": 2, **extra}}]}
        self.assertTrue(evaluate_clue(CompiledClue(clue({})), v2).hit)
        self.assertFalse(evaluate_clue(CompiledClue(clue({"kamicha_only": True})), v2).hit)

    def test_last3_patterns_and_distance_variants(self):
        for river, want in ((["2p", "5m", "4p"], True), (["2p", "5p", "4p"], False), (["2p", "5m"], False),
                            (["2p", "5m", "5p"], False), (["E", "2p", "5m", "1m*", "4p"], True)):
            self.assertEqual(E.pattern_crossed_kanchan_last3(make_view(river)), want, river)
        for river, kw, want in ((["8s", "4s", "1s"], (2, 3), True), (["8s", "6s", "1s"], (2, 3), True),
                                (["8s", "6s", "1s"], (3, 3), False), (["8s", "4s", "9s", "5s"], (3, 4), True),
                                (["8s", "4s", "9s", "7s"], (3, 4), False), (["8s", "4s", "1m"], (2, 3), False)):
            self.assertEqual(E.pattern_scattered_same_suit_last4(make_view(river), *kw), want, (river, kw))
        self.assertTrue(self.hit({"require": [{"pattern": "scattered_same_suit_last3"}]}, ["8s", "6s", "1s"]).hit)
        self.assertFalse(self.hit({"require": [{"pattern": "scattered_same_suit_last3_d3"}]}, ["8s", "6s", "1s"]).hit)
        self.assertTrue(self.hit({"require": [{"pattern": "scattered_same_suit_last4_d3"}]},
                                 ["8s", "4s", "9s", "5s"]).hit)
        self.assertTrue(self.hit({"require": [{"pattern": "crossed_kanchan_last3"}]}, ["2p", "5m", "4p"]).hit)
        with self.assertRaises(ValueError):
            CompiledClue({"require": [{"pattern": "nonsense"}]})

    def test_tile_functions_outer2_around1_and_not_near_dora(self):
        tiles = lambda fn, river: self.names(eval_tiles(make_view(river), {"of": "X", "fn": fn}, {"X": 0}))
        self.assertEqual(tiles("outer2", ["5m"]), ["3m", "7m"])
        self.assertEqual(tiles("outer2", ["3m"]), ["1m"])
        self.assertEqual(tiles("outer2", ["7m"]), ["9m"])
        self.assertEqual(tiles("outer2", ["2m"]), [])                         # there is no 0
        self.assertEqual(tiles("outer2", ["8m"]), [])                         # there is no 10
        self.assertEqual(tiles("around1", ["5m"]), ["4m", "6m"])
        self.assertEqual(tiles("around1", ["1m"]), ["2m"])
        self.assertEqual(tiles("around1", ["E"]), [])
        v = make_view(["4m", "E"], dora=["2m"])
        plain = eval_tiles(v, {"fn": "suji_protected"}, {})
        near = eval_tiles(v, {"fn": "suji_protected", "not_near_dora": True}, {})
        self.assertEqual(self.names(plain), ["1m", "7m"])
        # 1m lies within two numbers of the dora 2m
        self.assertEqual(self.names(near), ["7m"])

    def test_when_after_kan_and_melds_has_chi(self):
        cols = {"after_kan": np.array([True, False, False]), "after_call": np.array([2, 1, 0]),
                "meld_kind_bits": np.array([0b0011, 0b0110, 0b0010])}
        self.assertEqual(list(when_mask({"after_call": "kan"}, cols, 3)), [True, False, False])
        self.assertEqual(list(when_mask({"melds_has_chi": True}, cols, 3)), [True, False, False])
        self.assertEqual(list(when_mask({"melds_has_chi": False}, cols, 3)), [False, True, True])

    def test_terminal_edge_sequence(self):
        v = make_view(["1m", "5m"], "open")
        slot = {"slots": {"M": {"meld": "last", "kind": "chi", "edge_sequence": "terminal"}}}
        for tiles, want in ((("1m", "2m", "3m"), True), (("7m", "8m", "9m"), True), (("2m", "3m", "4m"), False),
                            (("6m", "7m", "8m"), False), (("4m", "5m", "6m"), False)):
            v.melds = [Meld("chi", tuple(parse_tile(t) for t in tiles), parse_tile(tiles[0]), 1, 0)]
            self.assertEqual(evaluate_clue(CompiledClue(slot), v).hit, want, tiles)
        v.melds = [Meld("pon", tuple(parse_tile(t) for t in ("1m",) * 3), parse_tile("1m"), 1, 0)]
        self.assertFalse(evaluate_clue(CompiledClue({"slots": {"M": {"meld": "last", "edge_sequence": "terminal"}}}),
                                       v).hit)


class RoundWindTests(unittest.TestCase):
    """Each round wind selects its own rounds; anything else is an error (west used to be read as south)."""

    def test_every_wind(self):
        cols = {"round_wind": np.array([0, 1, 2, 3])}
        for i, wind in enumerate("ESWN"):
            self.assertEqual(list(when_mask({"round_wind": wind}, cols, 4)), [j == i for j in range(4)], wind)
        with self.assertRaises(ValueError):
            when_mask({"round_wind": "X"}, cols, 4)


class ExampleRuleFileTests(unittest.TestCase):
    """The example rules load and point at the tiles their sentences say."""

    def test_example_rules(self):
        rules = E.load_rules(Path(E.__file__).with_name("example_rules.yaml"))
        self.assertEqual(list(rules), ["EX-001", "EX-002", "EX-003"])
        v = make_view(["3m", "E", "7s"], dora=["7s"])
        v.seen = [0] * 34
        v.seen[K("2p")] = 4
        found = {}
        for rid, rule in rules.items():
            result = evaluate_clue(CompiledClue(rule["clue"]), v, rule["conclusion"]["tiles"])
            found[rid] = sorted(E.tile_name(k) for k in E.bits(result.tiles)) if result.hit else []
        self.assertEqual(found["EX-001"], ["2m", "8s"])
        self.assertEqual(found["EX-002"], ["1p"])
        self.assertEqual(found["EX-003"], ["4s"])


if __name__ == "__main__":
    unittest.main()
