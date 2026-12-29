"""Interpreter for a small language of reading rules.

A rule names conditions on one sample (``when``, ``slots``, ``require``) and the tiles its conclusion points at.  The
engine turns the clue into a filter over one sample (a ``View`` of one player's discards, melds and table state) and the
conclusion into the set of exposed tile kinds.  The statistics are in ``riichiaudit.rules.stats``.

Conventions
-----------
* A position p is a 0-based index into the target's own discards up to the sample discard ``c`` (own_idx = p + 1).
* Tiles are physical codes 0..36 (34..36 are the red fives); kinds are the 34 base kinds 0..33.
* Tile sets are Python ints used as bit masks over the 34 kinds.
* Slot instances: int = position; ("suit", s, lo, hi); ("kind", k); ("meld", Meld).
* In rule files tiles are written as in mjai ("5m", "5mr", "E"); a trailing "*" in a river marks a tsumogiri."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Callable

import numpy as np
import yaml

N_KIND = 34
BASE = tuple(range(34)) + (4, 13, 22)
HONOR_NAMES = "ESWNPFC"
SUIT_CHARS = "mps"
WINDS = {"E": 0, "S": 1, "W": 2, "N": 3}
CALL_PRE = (2, 3)                    # pre_kind values of a discard right after chi / pon
FULL34 = (1 << 34) - 1
NUMBER_MASK = (1 << 27) - 1
HONOR_MASK = FULL34 & ~NUMBER_MASK
MELD_KIND_NAMES = ("chi", "pon", "daiminkan", "kakan")
MELD_KIND_CODE = {"chi": 1, "pon": 2, "daiminkan": 3, "kakan": 4, "ankan": 5}


# ----------------------------------------------------------------------------------------------
# tile helpers
# ----------------------------------------------------------------------------------------------
def suit_of(kind: int) -> int:
    return kind // 9 if kind < 27 else -1


def num_of(kind: int) -> int:
    return kind % 9 + 1 if kind < 27 else 0


def bits(mask: int):
    while mask:
        low = mask & -mask
        yield low.bit_length() - 1
        mask ^= low


def mask_of(kinds) -> int:
    out = 0
    for k in kinds:
        if k is not None:
            out |= 1 << k
    return out


def parse_tile(text: str) -> int:
    """"5m" -> 4, "5pr" or "0p" -> the red five (physical code 35), "E" -> 27."""
    if len(text) == 1 and text in HONOR_NAMES:
        return 27 + HONOR_NAMES.index(text)
    red = text.endswith("r") or text.startswith("0")
    digit = 5 if text.startswith("0") else int(text[0])
    suit = SUIT_CHARS.index(text[1])
    if red:
        if digit != 5:
            raise ValueError(f"only fives are red: {text!r}")
        return 34 + suit
    return suit * 9 + digit - 1


def parse_river(items) -> tuple[list[int], list[bool]]:
    """["5m", "1p*", "5mr"] -> (physical tiles, tsumogiri flags); a trailing "*" marks a tsumogiri."""
    tiles, tsu = [], []
    for item in items:
        is_tsu = item.endswith("*")
        tiles.append(parse_tile(item.rstrip("*")))
        tsu.append(is_tsu)
    return tiles, tsu


def tile_name(kind: int) -> str:
    if kind >= 27:
        return HONOR_NAMES[kind - 27]
    return f"{num_of(kind)}{SUIT_CHARS[suit_of(kind)]}"


def kind_in(suit: int, digit: int) -> int | None:
    return suit * 9 + digit - 1 if 1 <= digit <= 9 else None


# ----------------------------------------------------------------------------------------------
# rule loading and vocabulary
# ----------------------------------------------------------------------------------------------
def load_rules(*paths) -> dict[str, dict]:
    """Rules of one or more YAML files (``rules: [{rule_id: ..., clue: ..., conclusion: ...}]``), keyed by rule id."""
    out: dict[str, dict] = {}
    for path in paths:
        doc = yaml.safe_load(Path(path).read_text(encoding="utf-8"))
        for rule in doc["rules"]:
            if rule["rule_id"] in out:
                raise ValueError(f"duplicate rule id {rule['rule_id']}")
            out[rule["rule_id"]] = rule
    return out


# ----------------------------------------------------------------------------------------------
# sample view
# ----------------------------------------------------------------------------------------------
@dataclass
class Meld:
    kind: str                 # chi / pon / daiminkan / kakan (public melds only)
    tiles: tuple              # physical codes (claimed tile first)
    called: int               # physical code of the claimed tile (kakan: the added tile), -1 if none
    step: int                 # own discards made when the meld was claimed (= position of the discard after it)
    event: int = 0            # event index (ordering)
    from_seat: int = -1

    @property
    def kinds(self) -> list[int]:
        return [BASE[t] for t in self.tiles]

    @property
    def called_kind(self) -> int:
        return BASE[self.called] if self.called >= 0 else BASE[self.tiles[0]]

    @property
    def seq_start(self) -> int:
        """Lowest kind of a chi."""
        return min(self.kinds)


class View:
    """Everything the interpreter may look at for one sample (one time point of one target)."""

    def __init__(self, scope: str, tiles, tsu, pre=None, *, seat_wind=0, round_wind=0, dealer=None,
                 first=True, n_prior=0, double=False, dora_kinds=(), seen=None, melds=(), torn=None,
                 tags=None, jpos=None, tenpai_before_call=None, hand13=None, ev=None, hand_after=None):
        self.scope = scope
        self.tile = list(tiles)
        self.kind = [BASE[t] for t in self.tile]
        self.tsu = list(tsu)
        self.n = len(self.tile)
        self.c = self.n - 1
        self.pre = list(pre) if pre is not None else [0] * self.n
        self.seat_wind = seat_wind
        self.round_wind = round_wind
        self.dealer = (seat_wind == 0) if dealer is None else dealer
        self.first = first
        self.n_prior = n_prior
        self.double = double
        self.dora_kinds = frozenset(dora_kinds)
        self.yakuhai = frozenset({31, 32, 33, 27 + seat_wind, 27 + round_wind})
        self.seen = list(seen) if seen is not None else None
        self.melds = list(melds)
        self.torn = torn
        self.tags = tags or {}
        self.jpos = jpos
        self.tenpai_before_call = tenpai_before_call
        self.hand13 = hand13
        self.ev = ev
        self.hand_after = hand_after          # list of 34-count lists (after each discard), optional
        self.others_fn: Callable | None = None  # others_fn(rel, hi) -> kinds of that seat's first hi discards
        self.passed_fn: Callable | None = None      # passed_fn() -> [(kind, own_turns, tedashi_since)]
        self.follow_fn: Callable | None = None      # follow_fn() -> number of follow-discards
        self.visible_fn: Callable | None = None  # visible_fn(p) -> seen count of kind[p] before that discard
        self.call_seen_fn: Callable | None = None   # call_seen_fn(meld, kind) -> seen before the claim
        self.genbutsu_fn: Callable | None = None  # genbutsu_fn(rel_list, p) -> kind is genbutsu for those seats
        self._ted = None
        self._genbutsu = None

    # --- derived
    @property
    def ted(self) -> list[int]:
        if self._ted is None:
            self._ted = [p for p in range(self.n) if not self.tsu[p]]
        return self._ted

    @property
    def genbutsu(self) -> int:
        if self._genbutsu is None:
            self._genbutsu = mask_of(self.kind)
        return self._genbutsu

    def lt(self, k: int) -> int | None:
        ted = self.ted
        return ted[-k] if len(ted) >= k else None

    def torn_bits(self, p: int) -> int:
        if self.torn is not None:
            return self.torn[p]
        if self.hand_after is None:
            raise ValueError("view has no hand data for truth predicates")
        return torn_scalar(self.hand_after[p], self.kind[p])

    def first_meld(self):
        return min(self.melds, key=lambda m: (m.step, m.event)) if self.melds else None

    def last_meld(self):
        return max(self.melds, key=lambda m: (m.event, m.step)) if self.melds else None


# ----------------------------------------------------------------------------------------------
# "torn" predicates: which part of the hand the discard broke up
# ----------------------------------------------------------------------------------------------
TORN_RYANMEN, TORN_KANCHAN, TORN_PENCHAN, TORN_PAIR, TORN_GROUP = 1, 2, 4, 8, 16
TORN_TAATSU = TORN_RYANMEN | TORN_KANCHAN | TORN_PENCHAN


def torn_scalar(hand_after, kind: int) -> int:
    """Reference implementation, straight from the definitions.  hand_after: 34 counts after the discard,
    kind: the discarded kind (so the hand before the discard is hand_after + one `kind`)."""
    c = list(hand_after)
    c[kind] += 1
    bits_ = 0
    if kind >= 27:
        if c[kind] == 2:
            bits_ |= TORN_PAIR
        if c[kind] >= 3:
            bits_ |= TORN_GROUP
        return bits_
    suit, dig = kind // 9, kind % 9 + 1

    def cnt(d):
        return c[suit * 9 + d - 1] if 1 <= d <= 9 else 0

    seq_in = (cnt(dig - 2) >= 1 and cnt(dig - 1) >= 1) or (cnt(dig - 1) >= 1 and cnt(dig + 1) >= 1) \
        or (cnt(dig + 1) >= 1 and cnt(dig + 2) >= 1)
    in_group = cnt(dig) >= 3 or seq_in
    if in_group:
        bits_ |= TORN_GROUP
    if cnt(dig) == 1 and not in_group:
        ry = (cnt(dig + 1) >= 1 and 2 <= dig <= 7) or (cnt(dig - 1) >= 1 and 2 <= dig - 1 <= 7)
        if ry:
            bits_ |= TORN_RYANMEN
        if cnt(dig - 1) == 0 and cnt(dig + 1) == 0 and (cnt(dig - 2) >= 1 or cnt(dig + 2) >= 1):
            bits_ |= TORN_KANCHAN
        if (dig == 1 and cnt(2)) or (dig == 2 and cnt(1)) or (dig == 8 and cnt(9)) or (dig == 9 and cnt(8)):
            bits_ |= TORN_PENCHAN
    if cnt(dig) == 2 and not seq_in:
        bits_ |= TORN_PAIR
    return bits_


def torn_vector(hand_after: np.ndarray, kinds: np.ndarray) -> np.ndarray:
    """Vectorised torn bits.  hand_after: (P, 34) counts after each discard, kinds: (P,) discarded kinds.
    Returns (P,) uint8 with the TORN_* bits."""
    P = len(kinds)
    c = hand_after.astype(np.int16)
    rows = np.arange(P)
    c[rows, kinds] += 1
    is_num = kinds < 27
    kk = np.where(is_num, kinds, 0)
    dig = kk % 9 + 1
    base = (kk // 9) * 9

    def cnt(delta):
        d = dig + delta
        ok = is_num & (d >= 1) & (d <= 9)
        idx = np.where(ok, base + d - 1, 0)
        return np.where(ok, c[rows, idx], 0)

    c0 = c[rows, kinds]
    cm2, cm1, cp1, cp2 = cnt(-2), cnt(-1), cnt(1), cnt(2)
    seq_in = is_num & (((cm2 >= 1) & (cm1 >= 1)) | ((cm1 >= 1) & (cp1 >= 1)) | ((cp1 >= 1) & (cp2 >= 1)))
    in_group = np.where(is_num, (c0 >= 3) | seq_in, c0 >= 3)
    single = is_num & (c0 == 1) & ~in_group
    ry = single & (((cp1 >= 1) & (dig >= 2) & (dig <= 7)) | ((cm1 >= 1) & (dig >= 3) & (dig <= 8)))
    ka = single & (cm1 == 0) & (cp1 == 0) & ((cm2 >= 1) | (cp2 >= 1))
    pe = single & (((dig == 1) & (cp1 >= 1)) | ((dig == 2) & (cm1 >= 1)) | ((dig == 8) & (cp1 >= 1))
                   | ((dig == 9) & (cm1 >= 1)))
    pair = (c0 == 2) & ~seq_in
    out = (ry * TORN_RYANMEN) | (ka * TORN_KANCHAN) | (pe * TORN_PENCHAN) | (pair * TORN_PAIR) | (
        in_group * TORN_GROUP
    )
    return out.astype(np.uint8)


# ----------------------------------------------------------------------------------------------
# instances and references
# ----------------------------------------------------------------------------------------------
def inst_kind(v: View, inst) -> int | None:
    if isinstance(inst, int):
        return v.kind[inst]
    tag = inst[0]
    if tag == "kind":
        return inst[1]
    if tag == "meld":
        return inst[1].called_kind
    return None


def inst_suit(v: View, inst) -> int | None:
    if not isinstance(inst, int) and inst[0] == "suit":
        return inst[1]
    k = inst_kind(v, inst)
    return suit_of(k) if k is not None and k < 27 else None


def inst_digit(v: View, inst) -> int | None:
    k = inst_kind(v, inst)
    return num_of(k) if k is not None and k < 27 else None


def seen_before(v: View, p: int, kind: int) -> int:
    if v.visible_fn is None:
        raise ValueError("view has no visible_before data")
    return v.visible_fn(p)


# ----------------------------------------------------------------------------------------------
# tile filters
# ----------------------------------------------------------------------------------------------
def _filter_checks(spec: dict):
    checks = []
    refs = set()
    for key, val in spec.items():
        if key == "kind":
            if val == "number":
                checks.append(lambda v, t, p, env: BASE[t] < 27)
            elif val == "honor":
                checks.append(lambda v, t, p, env: BASE[t] >= 27)
            elif val == "yaochu":
                checks.append(lambda v, t, p, env: BASE[t] >= 27 or num_of(BASE[t]) in (1, 9))
            elif val == "any":
                pass
            else:
                raise ValueError(f"unknown kind {val}")
        elif key == "num":
            nums = frozenset(val)
            checks.append(lambda v, t, p, env, nums=nums: BASE[t] < 27 and num_of(BASE[t]) in nums)
        elif key == "suit":
            ((how, name),) = val.items()
            refs.add(name)
            if how == "same_as":
                def f(v, t, p, env, name=name):
                    s = inst_suit(v, env[name])
                    return BASE[t] < 27 and s is not None and suit_of(BASE[t]) == s
            else:
                def f(v, t, p, env, name=name):
                    s = inst_suit(v, env[name])
                    return BASE[t] < 27 and s is not None and suit_of(BASE[t]) != s
            checks.append(f)
        elif key == "num_rel":
            name, deltas = val["to"], frozenset(val["absdelta"])
            refs.add(name)

            def f(v, t, p, env, name=name, deltas=deltas):
                k = BASE[t]
                s, d = inst_suit(v, env[name]), inst_digit(v, env[name])
                return k < 27 and s is not None and suit_of(k) == s and abs(num_of(k) - d) in deltas
            checks.append(f)
        elif key == "inner_than":
            name = val
            refs.add(name)

            def f(v, t, p, env, name=name):
                k = BASE[t]
                d = inst_digit(v, env[name])
                return k < 27 and d is not None and abs(num_of(k) - 5) < abs(d - 5)
            checks.append(f)
        elif key == "honor":
            classes = frozenset(val)

            def f(v, t, p, env, classes=classes):
                k = BASE[t]
                if k < 27:
                    return False
                is_yaku = k in v.yakuhai
                guest = 27 <= k <= 30 and k != 27 + v.seat_wind and k != 27 + v.round_wind
                return (("yakuhai" in classes and is_yaku) or ("guest_wind" in classes and guest)
                        or ("non_yakuhai" in classes and not is_yaku))
            checks.append(f)
        elif key == "tiles":
            kinds = frozenset(parse_tile(x) for x in val)
            checks.append(lambda v, t, p, env, kinds=kinds: BASE[t] in kinds)
        elif key == "dora":
            want = bool(val)
            checks.append(lambda v, t, p, env, want=want: (BASE[t] in v.dora_kinds) == want)
        elif key == "red":
            want = bool(val)
            checks.append(lambda v, t, p, env, want=want: (t >= 34) == want)
        elif key == "dora_or_red":                  # variant: red fives count as dora
            checks.append(lambda v, t, p, env: (BASE[t] in v.dora_kinds) or t >= 34)
        elif key == "same_tile_as":
            name = val
            refs.add(name)
            checks.append(lambda v, t, p, env, name=name: BASE[t] == inst_kind(v, env[name]))
        elif key == "visible_before":
            lo, hi = val
            checks.append(lambda v, t, p, env, lo=lo, hi=hi: lo <= seen_before(v, p, BASE[t]) <= hi)
        elif key == "not_in_meld":
            name = val
            refs.add(name)

            def f(v, t, p, env, name=name):
                return BASE[t] not in env[name][1].kinds
            checks.append(f)
        elif key == "near_or_same_as":
            name = val
            refs.add(name)

            def f(v, t, p, env, name=name):
                k = BASE[t]
                rk = inst_kind(v, env[name])
                if k == rk:
                    return True
                if k >= 27 or rk >= 27:
                    return False
                return suit_of(k) == suit_of(rk) and abs(num_of(k) - num_of(rk)) in (1, 2)
            checks.append(f)
        # ---- extensions used by rule variants
        elif key == "suit_is":
            checks.append(lambda v, t, p, env, s=val: BASE[t] < 27 and suit_of(BASE[t]) == s)
        elif key == "num_ge":
            checks.append(lambda v, t, p, env, n=val: BASE[t] < 27 and num_of(BASE[t]) >= n)
        elif key == "num_le":
            checks.append(lambda v, t, p, env, n=val: BASE[t] < 27 and num_of(BASE[t]) <= n)
        elif key == "visible_ge":
            checks.append(lambda v, t, p, env, n=val: seen_before(v, p, BASE[t]) >= n)
        elif key == "genbutsu_all":       # safe against all three other seats at the time of that discard
            checks.append(lambda v, t, p, env: bool(v.genbutsu_fn and v.genbutsu_fn(p)))
        elif key == "kind_in":
            ks = frozenset(parse_tile(x) for x in val)
            checks.append(lambda v, t, p, env, ks=ks: BASE[t] in ks)
        elif key == "num_not":
            ns = frozenset(val)
            checks.append(lambda v, t, p, env, ns=ns: BASE[t] < 27 and num_of(BASE[t]) not in ns)
        else:
            raise ValueError(f"unknown tile filter key {key}")
    return checks, refs


class Flt:
    """Compiled tile filter."""

    def __init__(self, spec: dict | None):
        self.spec = spec or {}
        self.checks, self.refs = _filter_checks(self.spec)

    def ok(self, v: View, t: int, p: int, env: dict) -> bool:
        for chk in self.checks:
            if not chk(v, t, p, env):
                return False
        return True


def kinds_of_static_filter(spec: dict) -> int:
    """Kind mask of a filter that has no slot references and no context (used by `when`)."""
    flt = Flt(spec)
    if flt.refs:
        raise ValueError("filter has slot references")
    dummy = View("open", [0], [False])
    return mask_of(k for k in range(34) if flt.ok(dummy, k, 0, {}))


# ----------------------------------------------------------------------------------------------
# tile expressions
# ----------------------------------------------------------------------------------------------
def _digits_fn(fn: str, d: int) -> list[int]:
    if fn == "outer1":
        return [d - 1] if d < 5 else [d + 1] if d > 5 else [4, 6]
    if fn == "outer2":
        return [d - 2] if d < 5 else [d + 2] if d > 5 else [3, 7]
    if fn == "inner2":
        return [d + 2] if d < 5 else [d - 2] if d > 5 else []
    if fn == "around":
        return [d - 2, d - 1, d + 1, d + 2]
    if fn == "around1":
        return [d - 1, d + 1]
    if fn == "urasuji":
        return [d - 4, d - 1, d + 1, d + 4]
    if fn == "suji":
        return [d - 3, d + 3]
    if fn == "offset2":
        return [d - 2, d + 2]
    if fn == "penchan_wait":
        return [3] if d in (1, 2) else [7] if d in (8, 9) else []
    raise ValueError(f"unknown tile function {fn}")


def no_chance_mask(seen) -> int:
    """Kinds T (numbers) whose every two-tile wait pattern {T+1,T+2}, {T-2,T-1} (those that exist) has a kind seen 4."""
    out = 0
    for s in range(3):
        for d in range(1, 10):
            pats = []
            if d + 2 <= 9:
                pats.append((s * 9 + d, s * 9 + d + 1))           # kinds of digits d+1, d+2
            if d - 2 >= 1:
                pats.append((s * 9 + d - 3, s * 9 + d - 2))       # kinds of digits d-2, d-1
            if pats and all(seen[a] >= 4 or seen[b] >= 4 for a, b in pats):
                out |= 1 << (s * 9 + d - 1)
    return out


def suji_protected_mask(genbutsu: int) -> int:
    out = 0
    for s in range(3):
        for d in range(1, 10):
            k = s * 9 + d - 1
            if genbutsu >> k & 1:
                continue
            for dd in (d - 3, d + 3):
                if 1 <= dd <= 9 and genbutsu >> (s * 9 + dd - 1) & 1:
                    out |= 1 << k
                    break
    return out


def honors_set(v: View, name: str) -> int:
    seen = v.seen
    out = 0
    for k in range(27, 34):
        n = seen[k]
        yaku = k in v.yakuhai
        ok = {"any": True, "visible_0": n == 0, "visible_1": n == 1, "visible_0_or_2": n in (0, 2),
              "yakuhai_visible_0": yaku and n == 0, "non_yakuhai_visible_0": (not yaku) and n == 0}[name]
        if ok:
            out |= 1 << k
    return out


def eval_tiles(v: View, expr, env: dict) -> int:
    if isinstance(expr, list):
        out = 0
        for e in expr:
            out |= eval_tiles(v, e, env)
        return out
    if "honors" in expr:
        return honors_set(v, expr["honors"])
    if "all_number" in expr:
        return NUMBER_MASK & ~eval_tiles(v, expr["except"], env)
    if "suit_of" in expr:
        s = inst_suit(v, env[expr["suit_of"]])
        if s is None:
            return 0
        return mask_of(kind_in(s, n) for n in expr["nums"])
    of = expr.get("of")
    fn = expr.get("fn")
    fns = fn if isinstance(fn, list) else [fn] if fn else []
    if of is None:
        out = 0
        for f in fns:
            if f == "suji_protected":
                m_ = suji_protected_mask(v.genbutsu)
                if expr.get("not_near_dora"):
                    for dk in v.dora_kinds:
                        if dk < 27:
                            m_ &= ~mask_of(
                                kind_in(suit_of(dk), d) for d in range(num_of(dk) - 2, num_of(dk) + 3)
                            )
                out |= m_
            elif f == "no_chance":
                out |= no_chance_mask(v.seen)
            else:
                raise ValueError(f"function {f} needs a position")
        return out
    ofs = of if isinstance(of, list) else [of]
    insts = [env[o] for o in ofs]
    if not fns:                                   # `tiles: {of: T}` with a kind instance: the kind itself
        return mask_of(inst_kind(v, i) for i in insts if inst_kind(v, i) is not None)
    out = 0
    for f in fns:
        if f == "between":
            if len(insts) == 2:
                s0, s1 = inst_suit(v, insts[0]), inst_suit(v, insts[1])
                d0, d1 = inst_digit(v, insts[0]), inst_digit(v, insts[1])
                if s0 is not None and s0 == s1:
                    out |= mask_of(kind_in(s0, d) for d in range(min(d0, d1) + 1, max(d0, d1)))
            else:
                _, s, lo, hi = insts[0]
                out |= mask_of(kind_in(s, d) for d in range(lo + 1, hi))
        elif f == "outside":
            _, s, lo, hi = insts[0]
            out |= mask_of(kind_in(s, d) for d in list(range(1, lo)) + list(range(hi + 1, 10)))
        elif f == "suji" and expr.get("exclusive"):
            for inst in insts:
                s, d = inst_suit(v, inst), inst_digit(v, inst)
                if s is None:
                    continue
                mine = {kind_in(s, dd) for dd in (d - 3, d + 3) if 1 <= dd <= 9}
                others = set()
                for p in range(v.n):
                    if isinstance(inst, int) and p == inst:
                        continue
                    k = v.kind[p]
                    if k < 27:
                        for dd in (num_of(k) - 3, num_of(k) + 3):
                            kk = kind_in(suit_of(k), dd)
                            if kk is not None:
                                others.add(kk)
                out |= mask_of(k for k in mine if k not in others and not (v.genbutsu >> k & 1))
        elif f == "sequence_suji_end":
            meld = env[expr["meld"]][1]
            a = meld.seq_start
            for inst in insts:
                k = inst_kind(v, inst)
                if k is None or k >= 27 or suit_of(k) != suit_of(a):
                    continue
                if num_of(k) == num_of(a) - 1:
                    out |= 1 << (a + 2)
                elif num_of(k) == num_of(a) + 3:
                    out |= 1 << a
        elif f == "chi_pairs":
            raise ValueError("chi_pairs is not a tile set")
        else:
            for inst in insts:
                s, d = inst_suit(v, inst), inst_digit(v, inst)
                if s is None:
                    continue
                out |= mask_of(kind_in(s, dd) for dd in _digits_fn(f, d))
    return out


# ----------------------------------------------------------------------------------------------
# slots
# ----------------------------------------------------------------------------------------------
def _tsu_ok(mode: str, tsu: bool) -> bool:
    return mode == "any" or (mode == "tedashi" and not tsu) or (mode == "tsumogiri" and tsu)


def _in_range(rng, x) -> bool:
    return rng[0] <= x <= rng[1]


class Slot:
    def __init__(self, name: str, spec: dict):
        self.name = name
        self.spec = spec
        self.flt = Flt(spec.get("tile"))
        self.tsu_mode = spec.get("tsu", "any")
        self.refs = set(self.flt.refs)
        if "at" in spec:
            at = spec["at"]
            if isinstance(at, dict):
                if "scan" in at:
                    sc = at["scan"]
                    for key in ("before", "after", "before_meld"):
                        if key in sc:
                            self.refs.add(sc[key])
                if "before_meld" in at:
                    self.refs.add(at["before_meld"])
            self.kind = "at"
        elif "span" in spec:
            self.kind = "span"
        elif "others_early" in spec:
            self.kind = "others_early"
        elif "suit_by" in spec:
            self.kind = "suit_by"
        elif "tile_types" in spec:
            self.kind = "tile_types"
        elif "meld" in spec:
            self.kind = "meld"
        elif "passed" in spec:
            self.kind = "passed"
        else:
            raise ValueError(f"unknown slot {name}: {spec}")

    # -- evaluation
    def instances(self, v: View, env: dict) -> list:
        return getattr(self, "_inst_" + self.kind)(v, env)

    def _pos_ok(self, v: View, p: int, env: dict) -> bool:
        return _tsu_ok(self.tsu_mode, v.tsu[p]) and self.flt.ok(v, v.tile[p], p, env)

    def _inst_at(self, v: View, env: dict) -> list:
        at = self.spec["at"]
        if isinstance(at, str):
            if at == "decl":
                cand = [v.c] if v.scope == "riichi" else []
            elif at == "cur":
                cand = [v.c] if v.scope == "open" else []
            elif at in ("lt1", "lt2", "lt3", "lt4"):
                p = v.lt(int(at[2]))
                cand = [] if p is None else [p]
            elif at == "pre1":
                cand = [v.c - 1] if v.c >= 1 else []
            else:
                raise ValueError(f"unknown at {at}")
            return [p for p in cand if self._pos_ok(v, p, env)]
        if "before_meld" in at:
            m = env[at["before_meld"]][1]
            p = m.step - 1
            return [p] if 0 <= p <= v.c and self._pos_ok(v, p, env) else []
        sc = at["scan"]
        lo, hi = sc.get("idx", [1, 99])
        start, stop = max(lo - 1, 0), min(hi - 1, v.c)
        if "before" in sc:
            stop = min(stop, env[sc["before"]] - 1)
        if "before_meld" in sc:  # variant: any earlier discard, not only the one right before
            stop = min(stop, env[sc["before_meld"]][1].step - 1)
        if "after" in sc:
            start = max(start, env[sc["after"]] + 1)
        if sc.get("after_first_meld"):
            m = v.first_meld()
            start = max(start, m.step) if m else v.n
        if sc.get("after_last_meld"):
            m = v.last_meld()
            start = max(start, m.step) if m else v.n
        excl = sc.get("exclude_call_discard")
        out = []
        for p in range(start, stop + 1):
            if excl and v.pre[p] in CALL_PRE:
                continue
            if self._pos_ok(v, p, env):
                out.append(p)
        pick = sc.get("pick", "each")
        if pick == "first":
            return out[:1]
        if pick == "last":
            return out[-1:]
        return out

    def _inst_span(self, v: View, env: dict) -> list:
        sp = self.spec["span"]
        lo, hi = sp["idx"]
        out = []
        for s in range(3):
            digs = [num_of(v.kind[p]) for p in range(max(lo - 1, 0), min(hi - 1, v.c) + 1)
                    if v.kind[p] < 27 and suit_of(v.kind[p]) == s and _tsu_ok(self.tsu_mode, v.tsu[p])]
            if digs and max(digs) - min(digs) >= sp.get("min_width", 0):
                out.append(("suit", s, min(digs), max(digs)))
        return out

    def _inst_others_early(self, v: View, env: dict) -> list:
        oe = self.spec["others_early"]
        lo, hi = oe["idx"]
        seats = [set(v.others_fn(rel, hi)[max(lo - 1, 0):hi]) for rel in (1, 2, 3)]
        out = []
        for k in range(34):
            if sum(1 for s in seats if k in s) >= oe["min_seats"] and self.flt.ok(v, k, -1, env):
                out.append(("kind", k))
        return out

    def _inst_suit_by(self, v: View, env: dict) -> list:
        sb = self.spec["suit_by"]
        fn = sb["fn"]
        out = []
        if fn == "other_two_suits_dominate":
            lo, hi = sb["idx"]
            ks = [v.kind[p] for p in range(max(lo - 1, 0), min(hi - 1, v.c) + 1)]
            for s in range(3):
                mine = sum(1 for k in ks if k < 27 and suit_of(k) == s)
                others = sum(1 for k in ks if k < 27 and suit_of(k) != s)
                if mine == 0 and others >= sb["min_count"]:
                    out.append(("suit", s, 0, 0))
        elif fn == "suit_discarded_by_others":
            lo, hi = sb["idx"]
            tot = [0, 0, 0]
            for rel in (1, 2, 3):
                for k in v.others_fn(rel, hi)[max(lo - 1, 0):hi]:
                    if k < 27:
                        tot[suit_of(k)] += 1
            out = [("suit", s, 0, 0) for s in range(3) if tot[s] >= sb["min_count"]]
        elif fn == "melds_single_suit":
            suits, per = set(), {}
            for m in v.melds:
                ss = {suit_of(k) for k in m.kinds if k < 27}
                suits |= ss
                for s in ss:
                    per[s] = per.get(s, 0) + 1
            if len(suits) == 1:
                s = next(iter(suits))
                if per[s] >= sb.get("min_melds_with_suit", 1):
                    out = [("suit", s, 0, 0)]
        else:
            raise ValueError(fn)
        return out

    def _inst_tile_types(self, v: View, env: dict) -> list:
        lo, hi = self.spec["tile_types"]["visible_at_decl"]
        return [("kind", k) for k in range(34) if lo <= v.seen[k] <= hi]

    def _inst_meld(self, v: View, env: dict) -> list:
        m = v.last_meld()
        if m is None:
            return []
        sp = self.spec
        if "kind" in sp and m.kind != sp["kind"]:
            return []
        called = BASE[m.called] if m.called >= 0 else m.kinds[0]
        if "called" in sp and (called >= 27 or num_of(called) not in sp["called"]["num"]):
            return []
        if m.kind == "chi":
            ks = sorted(m.kinds)
            a = ks[0]
            if sp.get("via") == "ryanmen":
                digit_a = num_of(a)
                if called == a:
                    if not digit_a <= 6:
                        return []
                elif called == a + 2:
                    if not digit_a >= 2:
                        return []
                else:
                    return []
            if sp.get("edge_sequence") == "terminal" and num_of(a) not in (1, 7):
                return []
            if sp.get("edge_sequence") is True and num_of(a) not in (1, 2, 6, 7):
                return []
        elif sp.get("via") or sp.get("edge_sequence"):
            return []
        return [("meld", m)]

    def _inst_passed(self, v: View, env: dict) -> list:
        ps = self.spec["passed"]
        tr, ts = ps["own_turns"], ps["own_tedashi_since"]
        out = []
        for kind, turns, ted in v.passed_fn():
            ok_ted = (ted == ts) if isinstance(ts, int) else (ts[0] <= ted <= ts[1])
            if tr[0] <= turns <= tr[1] and ok_ted:
                out.append(("kind", kind))
        return out


# ----------------------------------------------------------------------------------------------
# require
# ----------------------------------------------------------------------------------------------
def _count_positions(
    v: View, tile_flt: Flt, tsu_mode: str, lo: int, hi: int, env: dict, lo_p=None, hi_p=None
):
    start, stop = max(lo - 1, 0), min(hi - 1, v.c)
    if lo_p is not None:
        start = max(start, lo_p)
    if hi_p is not None:
        stop = min(stop, hi_p)
    n = 0
    for p in range(start, stop + 1):
        if _tsu_ok(tsu_mode, v.tsu[p]) and tile_flt.ok(v, v.tile[p], p, env):
            n += 1
    return n


def _cmp(n, spec) -> bool:
    if "ge" in spec and n < spec["ge"]:
        return False
    if "le" in spec and n > spec["le"]:
        return False
    return True


def _pattern_last4(v: View):
    ted = v.ted
    if len(ted) < 4:
        return None
    return ted[-4:]


def pattern_crossed_kanchan_last4(v: View) -> bool:
    ps = _pattern_last4(v)
    if ps is None:
        return False
    k = [v.kind[p] for p in ps]                       # t4, t3, t2, t1
    if any(x >= 27 for x in k):
        return False
    t4, t3, t2, t1 = k
    return (suit_of(t4) == suit_of(t2) != suit_of(t3) == suit_of(t1)
            and abs(num_of(t4) - num_of(t2)) == 2 and abs(num_of(t3) - num_of(t1)) == 2)


def pattern_crossed_kanchan_last3(v: View) -> bool:
    """Variant: the last three tedashi t3, t2, t1 with t3 and t1 two tiles of one suit two ranks apart and t2 of
    another suit."""
    ted = v.ted
    if len(ted) < 3:
        return False
    t3, t2, t1 = (v.kind[p] for p in ted[-3:])
    if t3 >= 27 or t2 >= 27 or t1 >= 27:
        return False
    return suit_of(t3) == suit_of(t1) != suit_of(t2) and abs(num_of(t3) - num_of(t1)) == 2


def pattern_scattered_same_suit_last4(v: View, min_delta: int = 2, count: int = 4) -> bool:
    ted = v.ted
    if len(ted) < count:
        return False
    k = [v.kind[p] for p in ted[-count:]]
    if any(x >= 27 for x in k) or len({suit_of(x) for x in k}) != 1:
        return False
    return all(abs(num_of(a) - num_of(b)) >= min_delta for a, b in zip(k, k[1:]))


def _truth(v: View, spec: dict, env: dict) -> bool:
    fn = spec["fn"]
    want = spec.get("value", True)
    if fn in ("torn_ryanmen", "torn_kanchan", "torn_penchan", "torn_pair", "torn_group", "torn_taatsu"):
        bit = {"torn_ryanmen": TORN_RYANMEN, "torn_kanchan": TORN_KANCHAN, "torn_penchan": TORN_PENCHAN,
               "torn_pair": TORN_PAIR, "torn_group": TORN_GROUP, "torn_taatsu": TORN_TAATSU}[fn]
        p = env[spec["of"]] if "of" in spec else v.lt(1)
        res = p is not None and bool(v.torn_bits(p) & bit)
    elif fn == "torn_after":
        p0 = env[spec["of"]]
        res = any(v.torn_bits(p) & (TORN_TAATSU | TORN_PAIR) for p in v.ted if p > p0)
    elif fn in ("torn_ryanmen_any", "torn_group_any", "torn_taatsu_any"):
        bit = {
            "torn_ryanmen_any": TORN_RYANMEN, "torn_group_any": TORN_GROUP, "torn_taatsu_any": TORN_TAATSU
        }[fn]
        res = any(v.torn_bits(p) & bit for p in v.ted)
    elif fn == "torn_taatsu_after_last_meld":
        m = v.last_meld()
        res = m is not None and any(v.torn_bits(p) & TORN_TAATSU for p in v.ted
                                    if p >= m.step and v.pre[p] not in CALL_PRE)
    elif fn == "hand_tag_is":
        res = bool(v.tags[spec["tag"]])
    elif fn == "hand_all_2_8":
        res = bool(v.tags["hand_all_2_8"])
    elif fn == "tenpai_before_call":
        res = bool(v.tenpai_before_call)
    else:
        raise ValueError(fn)
    return res == bool(want)


def compile_require(req: dict, slot_names: set) -> tuple[set, Callable]:
    """-> (slot names the relation refers to, fn(view, env) -> bool)."""
    ((key, spec),) = req.items()
    if key == "count":
        flt = Flt(spec.get("tile"))
        mode = spec.get("tsu", "any")
        lo, hi = spec.get("idx", [1, 99])
        of, side = spec.get("of"), spec.get("side")
        refs = set(flt.refs) | ({of} if of else set())

        def fn(v, env):
            lo_p = hi_p = None
            if of and side:
                if side == "before":
                    hi_p = env[of] - 1
                else:
                    lo_p = env[of] + 1
            return _cmp(_count_positions(v, flt, mode, lo, hi, env, lo_p, hi_p), spec)
        return refs, fn
    if key == "ratio":
        flt = Flt(spec.get("tile"))
        mode = spec.get("tsu", "any")
        lo, hi = spec.get("idx", [1, 99])

        def fn(v, env):
            total = min(hi - 1, v.c) - max(lo - 1, 0) + 1
            if total <= 0:
                return False
            return _count_positions(v, flt, mode, lo, hi, env) / total >= spec["ge"]
        return set(flt.refs), fn
    if key == "gap":
        a, b = spec["between"]
        lo, hi = spec["discards"]
        return {a, b}, lambda v, env: lo <= abs(env[b] - env[a]) - 1 <= hi
    if key == "tedashi_after":
        s = spec["slot"]
        return {s}, lambda v, env: _cmp(sum(1 for p in v.ted if p > env[s]), spec)
    if key == "before_tenpai_origin":
        s = spec["slot"]
        return {s}, lambda v, env: v.jpos is not None and env[s] < v.jpos
    if key == "truth":
        return ({spec["of"]} if "of" in spec else set()), lambda v, env: _truth(v, spec, env)
    if key == "pattern":
        f = {"crossed_kanchan_last4": pattern_crossed_kanchan_last4,
             "crossed_kanchan_last3": pattern_crossed_kanchan_last3,
             "scattered_same_suit_last4": pattern_scattered_same_suit_last4,
             "scattered_same_suit_last3": lambda v: pattern_scattered_same_suit_last4(v, 2, 3),
             "scattered_same_suit_last4_d3": lambda v: pattern_scattered_same_suit_last4(v, 3, 4),
             "scattered_same_suit_last3_d3": lambda v: pattern_scattered_same_suit_last4(v, 3, 3)}.get(spec)
        if f is None:
            raise ValueError(spec)
        return set(), lambda v, env: f(v)
    if key == "k_of":
        subs = [compile_require(r, slot_names) for r in spec["of"]]
        refs = set().union(*[s[0] for s in subs]) if subs else set()
        return refs, lambda v, env: sum(1 for _, f in subs if f(v, env)) >= spec["k"]
    if key == "follow_count":
        any_seat = bool(spec.get("any_seat"))
        return set(), lambda v, env: v.follow_fn(any_seat) >= spec["ge"]
    if key == "same_suit":
        a, b = spec["a"], spec["b"]
        return {a, b}, lambda v, env: inst_suit(v, env[a]) is not None and inst_suit(v, env[a]) == inst_suit(
            v, env[b]
        )
    if key in ("extra_tedashi_since_first_meld", "extra_tedashi_since_last_meld"):
        first = key.endswith("first_meld")

        def fn(v, env):
            m = v.first_meld() if first else v.last_meld()
            if m is None:
                return False
            n = sum(1 for p in v.ted if p >= m.step and v.pre[p] not in CALL_PRE)
            return _cmp(n, spec)
        return set(), fn
    if key == "meld_discard":
        mn, dn = spec["meld"], spec["discard"]

        def fn(v, env):
            m = env[mn][1]
            k = inst_kind(v, env[dn])
            a = m.seq_start
            return (m.kind == "chi" and k is not None and k < 27 and suit_of(k) == suit_of(a)
                    and num_of(k) in (num_of(a) - 1, num_of(a) + 3))
        return {mn, dn}, fn
    if key == "visible_before_call":
        mn = spec["meld"]
        flt = Flt(spec["tile"])
        refs = {mn} | set(flt.refs)
        kam = bool(spec.get("kamicha_only"))

        def fn(v, env):
            m = env[mn][1]
            total = 0
            for k in range(34):
                if flt.ok(v, k, -1, env):
                    total += v.call_seen_fn(m, k, kam)
            return total >= spec["ge"]
        return refs, fn
    raise ValueError(f"unknown require {key}")


# ----------------------------------------------------------------------------------------------
# clue evaluation
# ----------------------------------------------------------------------------------------------
class CompiledClue:
    """slots + require of one rule (the `when` part is evaluated column-wise, see when_mask)."""

    def __init__(self, clue: dict):
        self.when = clue.get("when") or {}
        slot_specs = clue.get("slots") or {}
        self.slots = [Slot(n, s) for n, s in slot_specs.items()]
        names = {s.name for s in self.slots}
        self.requires = [compile_require(r, names) for r in (clue.get("require") or [])]
        # attach each relation to the earliest slot index at which all its refs are assigned
        order = {s.name: i for i, s in enumerate(self.slots)}
        self.stage: list[list[Callable]] = [[] for _ in range(len(self.slots) + 1)]
        for refs, fn in self.requires:
            at = max((order[r] for r in refs), default=-1) + 1
            self.stage[at].append(fn)
        self.has_clue = bool(self.slots or self.requires)

    def assignments(self, v: View) -> list[dict]:
        out: list[dict] = []
        env: dict = {}
        stage = self.stage
        slots = self.slots

        def rec(i):
            if i == len(slots):
                out.append(dict(env))
                return
            slot = slots[i]
            for inst in slot.instances(v, env):
                env[slot.name] = inst
                if all(f(v, env) for f in stage[i + 1]):
                    rec(i + 1)
            env.pop(slot.name, None)

        if all(f(v, env) for f in stage[0]):
            rec(0)
        return out


@dataclass
class ClueResult:
    hit: bool
    assignments: list
    tiles: int = 0                # union of the conclusion's tile set over all assignments
    first_positions: tuple = ()   # own_idx of the first slot's instances


def evaluate_clue(compiled: CompiledClue, v: View, tiles_expr=None) -> ClueResult:
    asg = compiled.assignments(v)
    if not asg:
        return ClueResult(False, [])
    mask = 0
    if tiles_expr is not None:
        for env in asg:
            mask |= eval_tiles(v, tiles_expr, env)
    first = ()
    if compiled.slots:
        name = compiled.slots[0].name
        vals = sorted({env[name] for env in asg if isinstance(env[name], int)})
        first = tuple(p + 1 for p in vals)
    return ClueResult(True, asg, mask, first)


# ----------------------------------------------------------------------------------------------
# `when`, evaluated column-wise
# ----------------------------------------------------------------------------------------------
def _range_mask(col, rng):
    return (col >= rng[0]) & (col <= rng[1])


def when_mask(when: dict, cols: dict, n: int) -> np.ndarray:
    """Boolean mask over n samples.  cols holds the sample-level columns:
    riichi: decl_turn, is_first, double, dealer, round_wind
    open  : own_idx, n_open_melds, after_call (0 none, 1 chi, 2 pon), meld_kind_bits (bit0 chi, bit1 pon,
            bit2 daiminkan, bit3 kakan), meld_kinds_present (kind mask of the public meld tiles),
            last_meld_yakuhai, dora_is_yakuhai, dealer, round_wind"""
    m = np.ones(n, dtype=bool)
    for key, val in (when or {}).items():
        if key == "decl_turn":
            m &= _range_mask(cols["decl_turn"], val)
        elif key == "riichi_kind":
            m &= cols["is_first"] if val == "first" else ~cols["is_first"]
        elif key == "double_riichi":
            m &= cols["double"] == bool(val)
        elif key == "dealer":
            m &= cols["dealer"] == bool(val)
        elif key == "round_wind":
            if val not in WINDS:
                raise ValueError(f"unknown round wind {val!r}")
            m &= cols["round_wind"] == WINDS[val]
        elif key == "own_idx":
            m &= _range_mask(cols["own_idx"], val)
        elif key == "melds_count":
            m &= _range_mask(cols["n_open_melds"], val)
        elif key == "melds_all_kinds":
            allowed = sum(1 << MELD_KIND_NAMES.index(k) for k in val)
            kb = cols["meld_kind_bits"].astype(np.int64)
            m &= (kb != 0) & ((kb & ~allowed) == 0)
        elif key in ("meld_tiles_all", "meld_tiles_any"):
            fs = kinds_of_static_filter(val)
            present = cols["meld_kinds_present"].astype(np.uint64)
            if key == "meld_tiles_all":
                m &= (present & np.uint64(~fs & FULL34)) == 0
            else:
                m &= (present & np.uint64(fs)) != 0
        elif key == "after_call":
            if val == "kan":
                m &= cols["after_kan"]
            else:
                code = {"none": 0, "chi": 1, "pon": 2}[val]
                m &= cols["after_call"] == code
        elif key == "melds_has_chi":
            m &= ((cols["meld_kind_bits"].astype(np.int64) & 1) != 0) == bool(val)
        elif key == "last_meld_yakuhai":
            m &= cols["last_meld_yakuhai"] == bool(val)
        elif key == "dora_is_yakuhai":
            m &= cols["dora_is_yakuhai"] == bool(val)
        elif key == "row_melds_cell":
            row = (cols["own_idx"] - 1) // 6 + 1
            ok = np.zeros(n, dtype=bool)
            for r, k in val:
                ok |= (row == r) & (cols["n_open_melds"] == k)
            m &= ok
        else:
            raise ValueError(f"unknown when key {key}")
    return m


def control_filter_mask(cf: dict, cols: dict, n: int, rule_when: dict) -> np.ndarray:
    """Restriction of the control pool given by ``baseline.control_filter`` (keys of the vocabulary)."""
    m = np.ones(n, dtype=bool)
    plain = {}
    for key, val in (cf or {}).items():
        if key in ("after_call", "last_meld_yakuhai", "meld_tiles_all", "melds_count"):
            plain[key] = val
        elif key == "same_row_melds_cell":
            if val:
                m &= when_mask({"row_melds_cell": rule_when["row_melds_cell"]}, cols, n)
        elif key == "melds_not_all_pon":
            kb = cols["meld_kind_bits"].astype(np.int64)
            m &= ((kb != 0) & ((kb & ~2) != 0)) if val else True
        elif key == "extra_tedashi_since_last_meld":
            m &= _range_mask(cols["extra_ted_last"], (cf[key].get("ge", -10**9), cf[key].get("le", 10**9)))
        elif key in ("truth_not", "truth_tag_not", "no_such_slot"):
            continue          # needs per-row truth or slot results; handled by the caller
        else:
            raise ValueError(f"unknown control_filter key {key}")
    if plain:
        m &= when_mask(plain, cols, n)
    return m
