"""Full-information records and a pure-Python replay of them under the Tenhou four-player rules.

A *record* is the complete, god-view description of a hand up to a decision:

* ``init_hands``  - the four 13-tile deals (tile names as in mjai, ``5mr`` = red five of man);
* ``live_wall``   - the 70 live-wall tiles in draw order (drawn and still undrawn ones);
* ``dead_wall``   - the 14 dead-wall tiles; ``[0..3]`` are the kan replacement tiles in draw order,
  ``[4 + 2k]`` is dora indicator ``k`` and ``[5 + 2k]`` the matching ura indicator;
* ``events``      - the mjai-style events from the first draw up to the decision point
  (``tsumo`` carries the tile for every seat);
* ``decision``    - who acts next and how (``discard`` after a draw or claim, ``call_response``
  after another seat's discard).

``replay`` covers the part of the rules that matters for such prefixes and reports violations with stable codes, each
mapped to one of the five constraints listed in ``riichiaudit.logs.legal``.  Only constraints 1 and 3 (and the
pure-Python half of 5) are decided here; 2 and 4 are about pairs and live in ``counterfactual``."""

from __future__ import annotations

import copy
import json
from collections import Counter
from dataclasses import dataclass, field
from typing import Any, Iterable, Sequence

from riichiaudit.tiles.codes import BASE, TILE_ID, TILES, dora_tile

# --------------------------------------------------------------------------------------
# Tile tokens
# --------------------------------------------------------------------------------------

HONOR_TOKENS = ("E", "S", "W", "N", "P", "F", "C")
RED_TOKENS = ("5mr", "5pr", "5sr")
FIVE_TYPES = (4, 13, 22)
PLAIN_TOKENS = tuple(TILES[:34])
TOKEN_TYPE: dict[str, int] = {token: BASE[index] for token, index in TILE_ID.items()}
RED_OF_TYPE = {4: "5mr", 13: "5pr", 22: "5sr"}
PLAIN_OF_TYPE = tuple(PLAIN_TOKENS)
TYPE_TO_PLAIN_TOKEN = PLAIN_OF_TYPE

# supply of every token in a 136-tile deck (red five = its own token)
SUPPLY: dict[str, int] = {}
for _type, _plain in enumerate(PLAIN_TOKENS):
    SUPPLY[_plain] = 3 if _type in FIVE_TYPES else 4
for _red in RED_TOKENS:
    SUPPLY[_red] = 1

ORIGIN = tuple  # ("i", seat, index) | ("l", index) | ("d", index)


def tok_type(token: str) -> int:
    """34-type index (0-8 man, 9-17 pin, 18-26 sou, 27-33 honors) of a token."""
    try:
        return TOKEN_TYPE[token]
    except KeyError as exc:
        raise ValueError(f"unknown tile token {token!r}") from exc


def is_red(token: str) -> bool:
    return token in RED_TOKENS


def plain_token(type_index: int) -> str:
    return PLAIN_TOKENS[type_index]


def type_suit_number(type_index: int) -> tuple[int, int]:
    """(suit, number): suit 0/1/2 = man/pin/sou with number 1-9, suit 3 = honors with number 1-7."""
    if type_index < 27:
        return type_index // 9, type_index % 9 + 1
    return 3, type_index - 26


def is_terminal_or_honor(type_index: int) -> bool:
    return type_index >= 27 or type_index % 9 in (0, 8)


def counts34(tokens: Iterable[str]) -> list[int]:
    out = [0] * 34
    for token in tokens:
        out[TOKEN_TYPE[token]] += 1
    return out


def dora_type_of_indicator(indicator: str) -> int:
    """Type index of the dora tile for an indicator token."""
    return BASE[dora_tile(TILE_ID[indicator])]


def parse_tiles(text: str) -> list[str]:
    """Tenhou notation -> tokens: ``"123m0p11z"``; ``0`` is the red five; ``1z..7z`` are E S W N P F C."""
    tokens: list[str] = []
    digits = ""
    for ch in text:
        if ch.isdigit():
            digits += ch
        elif ch in "mpsz":
            for d in digits:
                number = int(d)
                if ch == "z":
                    if not 1 <= number <= 7:
                        raise ValueError(f"honor number out of range in {text!r}")
                    tokens.append(HONOR_TOKENS[number - 1])
                elif number == 0:
                    tokens.append(f"5{ch}r")
                else:
                    tokens.append(f"{number}{ch}")
            digits = ""
        elif ch in " \t,_|":
            continue
        else:
            raise ValueError(f"unexpected character {ch!r} in tile string {text!r}")
    if digits:
        raise ValueError(f"tile string {text!r} ends without a suit letter")
    return tokens


def format_tiles(tokens: Iterable[str], *, sort: bool = True) -> str:
    """Tokens -> Tenhou notation (``0`` = red five, ``1z..7z`` = honors), grouped by suit."""
    items = list(tokens)
    if sort:
        items.sort(key=lambda t: (type_suit_number(tok_type(t))[0], tok_type(t), is_red(t)))
    out: list[str] = []
    group = ""
    group_suit = ""
    for token in items:
        t = tok_type(token)
        suit, number = type_suit_number(t)
        suit_char = "mpsz"[suit]
        digit = "0" if is_red(token) else str(number)
        if suit_char != group_suit and group:
            out.append(group + group_suit)
            group = ""
        group_suit = suit_char
        group += digit
    if group:
        out.append(group + group_suit)
    return "".join(out)


def deck_tokens() -> list[str]:
    deck: list[str] = []
    for token, supply in SUPPLY.items():
        deck.extend([token] * supply)
    return deck


# --------------------------------------------------------------------------------------
# shanten / waits through the ``mahjong`` library (independent of our replay)
# --------------------------------------------------------------------------------------


_SHANTEN = None


def _shanten_engine():
    global _SHANTEN
    if _SHANTEN is None:
        from mahjong.shanten import Shanten  # local import keeps module import cheap

        _SHANTEN = Shanten()
    return _SHANTEN


def shanten_of_counts(counts: Sequence[int]) -> int:
    """Shanten (-1 = complete, 0 = tenpai) of a 3k+1 / 3k+2 tile concealed hand (``mahjong`` library)."""
    return int(_shanten_engine().calculate_shanten(list(counts)))


def shanten_of_tokens(tokens: Iterable[str]) -> int:
    return shanten_of_counts(counts34(tokens))


def waits_of_counts(counts: Sequence[int]) -> list[int]:
    """Winning tile types of a 3k+1 tile concealed hand that is tenpai (empty if not tenpai)."""
    base = list(counts)
    if shanten_of_counts(base) != 0:
        return []
    out = []
    for t in range(34):
        if base[t] >= 4:
            continue
        base[t] += 1
        if shanten_of_counts(base) == -1:
            out.append(t)
        base[t] -= 1
    return out


# --------------------------------------------------------------------------------------
# Violations and the record
# --------------------------------------------------------------------------------------


RULE_NAMES = {
    1: "136-tile conservation and red fives",
    2: "the decider's view is unchanged",
    3: "every seat's history is legal",
    4: "minimal edit (one target predicate flips)",
    5: "rule engine check",
}


@dataclass(frozen=True)
class Violation:
    code: str
    rule: int
    message: str
    event: int | None = None

    def __str__(self) -> str:  # pragma: no cover - cosmetic
        where = f" @event {self.event}" if self.event is not None else ""
        return f"[{self.code}|rule {self.rule}]{where} {self.message}"


def layout_violations(tokens: Iterable[str]) -> list[Violation]:
    """Constraint 1 on a flat list of tiles: 136 tiles, exactly 4 per type, exactly one red five per suit."""
    items = list(tokens)
    counts = Counter(items)
    out: list[Violation] = []
    for token in counts:
        if token not in TOKEN_TYPE:
            out.append(Violation("LAYOUT_TOKEN", 1, f"unknown tile token {token!r}"))
    if out:
        return out
    if len(items) != 136:
        out.append(Violation("CONS_TOTAL", 1, f"{len(items)} tiles instead of 136"))
    for type_index in range(34):
        plain = plain_token(type_index)
        red = RED_OF_TYPE.get(type_index)
        type_total = counts.get(plain, 0) + (counts.get(red, 0) if red else 0)
        if type_total != 4:
            out.append(
                Violation("CONS_COUNT", 1, f"tile type {plain}: {type_total} copies, exactly 4 required")
            )
        elif red is not None and counts.get(red, 0) != 1:
            out.append(
                Violation(
                    "CONS_RED",
                    1,
                    f"{red}: {counts.get(red, 0)} red fives of this suit against exactly 1 required "
                    f"({counts.get(plain, 0)} plain copies)",
                )
            )
    return out


class IllegalStateError(AssertionError):
    """Raised by ``assert_legal_state``; ``violations`` lists every violation found."""

    def __init__(self, violations: Sequence[Violation]):
        self.violations = list(violations)
        super().__init__("; ".join(str(v) for v in self.violations[:6]) or "illegal state")

    @property
    def codes(self) -> list[str]:
        return [v.code for v in self.violations]

    @property
    def rules(self) -> set[int]:
        return {v.rule for v in self.violations}


@dataclass
class Record:
    meta: dict
    init_hands: list[list[str]]
    live_wall: list[str]
    dead_wall: list[str]
    events: list[dict]
    decision: dict

    def copy(self) -> "Record":
        return Record(
            copy.deepcopy(self.meta),
            copy.deepcopy(self.init_hands),
            list(self.live_wall),
            list(self.dead_wall),
            copy.deepcopy(self.events),
            copy.deepcopy(self.decision),
        )

    def to_dict(self) -> dict:
        return {
            "schema": "riichiaudit.legal_record.v1",
            "meta": copy.deepcopy(self.meta),
            "init_hands": copy.deepcopy(self.init_hands),
            "live_wall": list(self.live_wall),
            "dead_wall": list(self.dead_wall),
            "events": copy.deepcopy(self.events),
            "decision": copy.deepcopy(self.decision),
        }

    @staticmethod
    def from_dict(payload: dict) -> "Record":
        return Record(
            copy.deepcopy(payload["meta"]),
            copy.deepcopy(payload["init_hands"]),
            list(payload["live_wall"]),
            list(payload["dead_wall"]),
            copy.deepcopy(payload["events"]),
            copy.deepcopy(payload["decision"]),
        )

    def to_json(self, **kwargs: Any) -> str:
        return json.dumps(self.to_dict(), ensure_ascii=False, **kwargs)

    # convenience --------------------------------------------------------------------
    @property
    def oya(self) -> int:
        return int(self.meta["oya"])

    @property
    def decider(self) -> int:
        return int(self.decision["seat"])

    def layout_tokens(self) -> list[str]:
        tokens: list[str] = []
        for hand in self.init_hands:
            tokens.extend(hand)
        tokens.extend(self.live_wall)
        tokens.extend(self.dead_wall)
        return tokens

    def get_origin(self, origin: ORIGIN) -> str:
        kind = origin[0]
        if kind == "i":
            return self.init_hands[origin[1]][origin[2]]
        if kind == "l":
            return self.live_wall[origin[1]]
        return self.dead_wall[origin[1]]

    def set_origin(self, origin: ORIGIN, token: str) -> None:
        kind = origin[0]
        if kind == "i":
            self.init_hands[origin[1]][origin[2]] = token
        elif kind == "l":
            self.live_wall[origin[1]] = token
        else:
            self.dead_wall[origin[1]] = token


# --------------------------------------------------------------------------------------
# Replay
# --------------------------------------------------------------------------------------


LIVE_WALL_SIZE = 70
DEAD_WALL_SIZE = 14
MAX_KANS = 4


@dataclass
class Tile:
    tok: str
    org: ORIGIN
    seq: int = 0  # acquisition order inside a hand (earliest instance is used first)


@dataclass
class PondTile:
    tok: str
    org: ORIGIN
    tsumogiri: bool
    riichi: bool = False  # the declaration tile
    called_by: int | None = None
    event: int = -1  # index of the dahai event


@dataclass
class Meld:
    kind: str  # chi | pon | daiminkan | ankan | kakan
    tiles: list[Tile]
    called: Tile | None = None
    target: int | None = None
    pond_ref: tuple[int, int] | None = None  # (seat, pond index) of the claimed discard

    @property
    def is_open(self) -> bool:
        return self.kind != "ankan"


@dataclass
class Snapshot:
    hands: list[list[Tile]]
    drawn: list[Tile | None]
    ponds: list[list[PondTile]]
    melds: list[list[Meld]]
    live_remaining: list[tuple[int, str]]  # (live index, token) of undrawn live-wall tiles
    dead: list[str]
    dora_indicators: list[str]
    scores: list[int]
    kyotaku: int
    riichi_declared: list[bool]
    riichi_accepted: list[bool]
    riichi_event: list[int | None]  # event index of the declaration dahai
    riichi_pond_index: list[int | None]
    kans: int
    live_ptr: int
    phase: str
    turn: int
    last_discard: tuple[int, int] | None  # (seat, pond index)
    forbidden_types: set[int]
    ev_origins: list[dict]
    hand_origin_final: dict[ORIGIN, str]
    passed_types: list[set[int]] = field(default_factory=list)

    def hand_tokens(self, seat: int, *, with_drawn: bool = True) -> list[str]:
        tiles = self.hands[seat]
        return [t.tok for t in tiles]

    def pond_tokens(self, seat: int) -> list[str]:
        return [p.tok for p in self.ponds[seat]]


class _Stop(Exception):
    pass


def _forbidden_types_after_call(called_type: int, consumed_types: Sequence[int], kind: str) -> set[int]:
    out = {called_type}
    if kind == "chi":
        lo, hi = sorted(consumed_types)
        if called_type < lo and hi % 9 < 8:
            out.add(hi + 1)
        elif called_type > hi and lo % 9 > 0:
            out.add(lo - 1)
    return out


class Replayer:
    """Replay a ``Record`` and collect violations of constraints 1 (layout) and 3 (history)."""

    def __init__(self, rec: Record, *, upto: int | None = None, check_decision: bool = True):
        self.rec = rec
        self.upto = upto
        self.check_decision = check_decision
        self.violations: list[Violation] = []
        self.snapshot: Snapshot | None = None

    # ----------------------------------------------------------------------------
    def fail(self, code: str, message: str, event: int | None = None, rule: int = 3) -> None:
        self.violations.append(Violation(code, rule, message, event))
        raise _Stop

    def run(self) -> Snapshot | None:
        try:
            self._layout()
            self._play()
        except _Stop:
            return None
        return self.snapshot

    # ----------------------------------------------------------------------------
    def _layout(self) -> None:
        rec = self.rec
        if len(rec.init_hands) != 4 or any(len(h) != 13 for h in rec.init_hands):
            self.fail("LAYOUT_SIZE", "init_hands must be four lists of 13 tokens", rule=1)
        if len(rec.live_wall) != LIVE_WALL_SIZE:
            self.fail(
                "LAYOUT_SIZE", f"live_wall must hold {LIVE_WALL_SIZE} tokens, has {len(rec.live_wall)}",
                rule=1
            )
        if len(rec.dead_wall) != DEAD_WALL_SIZE:
            self.fail(
                "LAYOUT_SIZE", f"dead_wall must hold {DEAD_WALL_SIZE} tokens, has {len(rec.dead_wall)}",
                rule=1
            )
        for token in rec.layout_tokens():
            if token not in TOKEN_TYPE:
                self.fail("LAYOUT_TOKEN", f"unknown tile token {token!r}", rule=1)
        self.violations.extend(layout_violations(rec.layout_tokens()))
        if self.violations:
            raise _Stop

    # ----------------------------------------------------------------------------
    def _play(self) -> None:
        rec = self.rec
        meta = rec.meta
        oya = int(meta["oya"])
        self.hands: list[list[Tile]] = [
            [Tile(tok, ("i", seat, idx), idx) for idx, tok in enumerate(hand)] for seat,
            hand in enumerate(rec.init_hands)
        ]
        self._seq = 100
        self.drawn: list[Tile | None] = [None] * 4
        self.ponds: list[list[PondTile]] = [[] for _ in range(4)]
        self.melds: list[list[Meld]] = [[] for _ in range(4)]
        self.live_ptr = 0
        self.kans = 0
        self.dora_shown = 1
        self.scores = [int(s) for s in meta["scores"]]
        self.kyotaku = int(meta.get("kyotaku", 0))
        self.riichi_declared = [False] * 4
        self.riichi_accepted = [False] * 4
        self.riichi_event: list[int | None] = [None] * 4
        self.riichi_pond_index: list[int | None] = [None] * 4
        self.riichi_pending: int | None = None  # declared, discard not yet made
        self.accept_pending: int | None = None  # discarded, stick not yet paid
        self.phase = "draw"
        self.turn = oya
        self.last_discard: tuple[int, int] | None = None
        self.forbidden: set[int] = set()
        self.ev_origins: list[dict] = []
        self.passed_types: list[set[int]] = [set() for _ in range(4)]
        self.after_kan_dora_due = 0

        for index, ev in enumerate(rec.events):
            if self.upto is not None and index >= self.upto:
                break
            self.ev_origins.append({})
            handler = getattr(self, "_on_" + str(ev.get("type")), None)
            if handler is None:
                self.fail("EVENT_UNKNOWN", f"unsupported or terminal event type {ev.get('type')!r}", index)
            for key in ("pai", "dora_marker"):
                if key in ev and ev[key] not in TOKEN_TYPE:
                    self.fail(
                        "EVENT_TOKEN", f"event {index} carries the unknown tile token {ev[key]!r}", index
                    )
            for token in ev.get("consumed", []):
                if token not in TOKEN_TYPE:
                    self.fail("EVENT_TOKEN", f"event {index} carries the unknown tile token {token!r}", index)
            try:
                handler(index, ev)
            except (KeyError, TypeError, ValueError, IndexError, AttributeError) as exc:
                if isinstance(exc, _Stop):  # pragma: no cover - _Stop is not one of these
                    raise
                self.fail("EVENT_MALFORMED", f"event {index} ({ev.get('type')}) is malformed: {exc!r}", index)
        self._finish()

    # ---- helpers --------------------------------------------------------------
    def _concealed_target(self, seat: int) -> int:
        return 13 - 3 * len(self.melds[seat])

    def _take(self, seat: int, token: str, index: int, *, exclude: Tile | None = None) -> Tile:
        candidates = [t for t in self.hands[seat] if t.tok == token and t is not exclude]
        if not candidates:
            self.fail("HISTORY_TILE_NOT_IN_HAND", f"seat {seat} does not hold {token}", index)
        tile = min(candidates, key=lambda t: t.seq)
        self.hands[seat].remove(tile)
        return tile

    def _live_remaining(self) -> int:
        return LIVE_WALL_SIZE - self.kans - self.live_ptr

    def _settle_acceptance(self) -> None:
        if self.accept_pending is not None:
            seat = self.accept_pending
            self.accept_pending = None
            self.riichi_accepted[seat] = True
            self.scores[seat] -= 1000
            self.kyotaku += 1

    # ---- events ---------------------------------------------------------------
    def _on_tsumo(self, index: int, ev: dict) -> None:
        seat = int(ev["actor"])
        token = ev["pai"]
        if self.phase not in ("draw", "response", "rinshan"):
            self.fail(
                "HISTORY_ORDER",
                f"tsumo by seat {seat} while the previous player still has to act (phase {self.phase})", index
            )
        if self.phase == "response":
            assert self.last_discard is not None
            expected = (self.last_discard[0] + 1) % 4
            self._settle_acceptance()
            if self.riichi_pending is not None:  # pragma: no cover - defensive
                self.fail("HISTORY_ORDER", "riichi declared but no discard followed", index)
        elif self.phase == "draw":
            expected = self.turn
        else:
            expected = self.turn
        if seat != expected:
            self.fail(
                "HISTORY_TURN_ORDER", f"seat {seat} draws out of turn (expected seat {expected})", index
            )
        if len(self.hands[seat]) != self._concealed_target(seat):
            self.fail(
                "HISTORY_HAND_SIZE",
                f"seat {seat} holds {len(self.hands[seat])} concealed tiles before drawing, expected "
                f"{self._concealed_target(seat)}",
                index,
            )
        if self.phase == "rinshan":
            slot = self.kans - 1
            if slot < 0 or slot >= MAX_KANS:
                self.fail("HISTORY_KAN", "rinshan draw without a kan", index)
            origin: ORIGIN = ("d", slot)
            expected_token = self.rec.dead_wall[slot]
        else:
            if self._live_remaining() <= 0:
                self.fail("HISTORY_WALL_EMPTY", "draw from an exhausted live wall", index)
            origin = ("l", self.live_ptr)
            expected_token = self.rec.live_wall[self.live_ptr]
            self.live_ptr += 1
        if token != expected_token:
            self.fail(
                "HISTORY_DRAW_MISMATCH",
                f"seat {seat} draws {token} but the wall holds {expected_token} at {origin}",
                index,
            )
        self._seq += 1
        tile = Tile(token, origin, self._seq)
        self.hands[seat].append(tile)
        self.drawn[seat] = tile
        self.ev_origins[index] = {"pai": origin}
        self.phase = "discard"
        self.turn = seat
        self.last_discard = None
        self.forbidden = set()

    def _riichi_allowed(self, seat: int, index: int) -> None:
        if self.riichi_declared[seat]:
            self.fail("HISTORY_RIICHI_TWICE", f"seat {seat} declares riichi twice", index)
        if any(m.is_open for m in self.melds[seat]):
            self.fail("HISTORY_RIICHI_OPEN", f"seat {seat} declares riichi with an open meld", index)
        if self.scores[seat] < 1000:
            self.fail("HISTORY_RIICHI_POINTS", f"seat {seat} has {self.scores[seat]} points (< 1000)", index)
        if self._live_remaining() < 4:
            self.fail("HISTORY_RIICHI_WALL", "riichi needs at least 4 tiles left in the live wall", index)

    def _on_reach(self, index: int, ev: dict) -> None:
        seat = int(ev["actor"])
        if self.phase != "discard" or seat != self.turn:
            self.fail("HISTORY_TURN_ORDER", f"seat {seat} declares riichi out of turn", index)
        if self.riichi_pending is not None:
            self.fail("HISTORY_ORDER", "second riichi declaration before the first discard", index)
        self._riichi_allowed(seat, index)
        self.riichi_pending = seat

    def _on_reach_accepted(self, index: int, ev: dict) -> None:
        seat = int(ev["actor"])
        if self.accept_pending == seat:
            self._settle_acceptance()
        elif not (self.riichi_declared[seat] and self.riichi_accepted[seat]):
            self.fail(
                "HISTORY_RIICHI_ACCEPT", f"reach_accepted for seat {seat} without a pending riichi discard",
                index
            )
        # else: acceptance was already settled by the claim that followed the riichi discard

    def _on_dahai(self, index: int, ev: dict) -> None:
        seat = int(ev["actor"])
        token = ev["pai"]
        tsumogiri = bool(ev.get("tsumogiri", False))
        if self.phase != "discard" or seat != self.turn:
            self.fail(
                "HISTORY_TURN_ORDER",
                f"seat {seat} discards out of turn (phase {self.phase}, turn {self.turn})", index
            )
        if len(self.hands[seat]) != 14 - 3 * len(self.melds[seat]):
            self.fail(
                "HISTORY_HAND_SIZE",
                f"seat {seat} holds {len(self.hands[seat])} concealed tiles before discarding",
                index,
            )
        drawn = self.drawn[seat]
        if self.riichi_accepted[seat] or (self.riichi_declared[seat] and self.riichi_pending != seat):
            if not tsumogiri or drawn is None or drawn.tok != token:
                self.fail(
                    "HISTORY_RIICHI_LOCK", f"seat {seat} changes its hand after declaring riichi", index
                )
        if tsumogiri:
            if drawn is None or drawn.tok != token:
                self.fail(
                    "HISTORY_TSUMOGIRI", f"seat {seat}: tsumogiri flag set but {token} is not the drawn tile",
                    index
                )
            self.hands[seat].remove(drawn)
            tile = drawn
        else:
            if tok_type(token) in self.forbidden:
                self.fail(
                    "HISTORY_KUIKAE", f"seat {seat} discards {token}, forbidden right after the claim", index
                )
            tile = self._take(seat, token, index, exclude=drawn)
        self.ev_origins[index] = {"pai": tile.org}
        self.drawn[seat] = None
        riichi_here = self.riichi_pending == seat
        pond = PondTile(token, tile.org, tsumogiri, riichi=riichi_here, event=index)
        self.ponds[seat].append(pond)
        if riichi_here:
            # the declaration discard must leave a tenpai hand
            concealed = counts34(t.tok for t in self.hands[seat])
            try:
                shanten = shanten_of_counts(concealed)
            except ValueError as exc:  # pragma: no cover - defensive
                self.fail("HISTORY_RIICHI_HAND", f"cannot evaluate the riichi hand: {exc}", index)
            if shanten != 0:
                self.fail(
                    "HISTORY_RIICHI_NOT_TENPAI",
                    f"seat {seat} declares riichi with shanten {shanten} after discarding {token}",
                    index,
                )
            self.riichi_declared[seat] = True
            self.riichi_event[seat] = index
            self.riichi_pond_index[seat] = len(self.ponds[seat]) - 1
            self.accept_pending = seat
            self.riichi_pending = None
        # tiles passing seats that already declared riichi (genbutsu by passing)
        for other in range(4):
            if other != seat and self.riichi_declared[other]:
                self.passed_types[other].add(tok_type(token))
        self.last_discard = (seat, len(self.ponds[seat]) - 1)
        self.phase = "response"
        self.forbidden = set()

    def _call_common(self, index: int, ev: dict, kind: str) -> tuple[int, int, Tile]:
        seat = int(ev["actor"])
        target = int(ev["target"])
        token = ev["pai"]
        if self.phase != "response" or self.last_discard is None:
            self.fail("HISTORY_ORDER", f"{kind} by seat {seat} without a discard to claim", index)
        disc_seat, pond_index = self.last_discard
        if target != disc_seat or seat == disc_seat:
            self.fail(
                "HISTORY_CALL_TARGET",
                f"{kind} by seat {seat} targets seat {target}, last discarder is seat {disc_seat}", index
            )
        pond = self.ponds[disc_seat][pond_index]
        if pond.tok != token:
            self.fail("HISTORY_CALL_TILE", f"{kind} names {token} but the discard is {pond.tok}", index)
        if self.riichi_declared[seat]:
            self.fail("HISTORY_CALL_AFTER_RIICHI", f"seat {seat} claims after declaring riichi", index)
        if self.riichi_declared[disc_seat] and not self.riichi_accepted[disc_seat]:
            self._settle_acceptance()
        elif self.accept_pending is not None:
            self._settle_acceptance()
        if self._live_remaining() <= 0:
            self.fail("HISTORY_WALL_EMPTY", f"{kind} on the last discard (houtei)", index)
        return seat, disc_seat, Tile(pond.tok, pond.org)

    def _on_chi(self, index: int, ev: dict) -> None:
        seat, disc_seat, called = self._call_common(index, ev, "chi")
        if seat != (disc_seat + 1) % 4:
            self.fail(
                "HISTORY_CHI_SEAT", f"seat {seat} may only chi from its left player (seat {(seat - 1) % 4})",
                index
            )
        consumed = list(ev["consumed"])
        if len(consumed) != 2:
            self.fail("HISTORY_CALL_SIZE", "chi consumes exactly two tiles", index)
        types = sorted([tok_type(called.tok), *(tok_type(t) for t in consumed)])
        suits = {t // 9 if t < 27 else 9 for t in types}
        if len(suits) != 1 or 9 in suits or types[1] != types[0] + 1 or types[2] != types[1] + 1:
            self.fail("HISTORY_CHI_SHAPE", f"{consumed + [called.tok]} is not a sequence", index)
        taken = [self._take(seat, t, index) for t in consumed]
        self._apply_call(index, "chi", seat, disc_seat, called, taken)
        self.forbidden = _forbidden_types_after_call(
            tok_type(called.tok), [tok_type(t) for t in consumed], "chi"
        )
        self.phase = "discard"
        self.turn = seat
        self.drawn[seat] = None

    def _on_pon(self, index: int, ev: dict) -> None:
        seat, disc_seat, called = self._call_common(index, ev, "pon")
        consumed = list(ev["consumed"])
        if len(consumed) != 2 or any(tok_type(t) != tok_type(called.tok) for t in consumed):
            self.fail("HISTORY_PON_SHAPE", f"{consumed + [called.tok]} is not a triplet", index)
        taken = [self._take(seat, t, index) for t in consumed]
        self._apply_call(index, "pon", seat, disc_seat, called, taken)
        self.forbidden = {tok_type(called.tok)}
        self.phase = "discard"
        self.turn = seat
        self.drawn[seat] = None

    def _on_daiminkan(self, index: int, ev: dict) -> None:
        seat, disc_seat, called = self._call_common(index, ev, "daiminkan")
        consumed = list(ev["consumed"])
        if len(consumed) != 3 or any(tok_type(t) != tok_type(called.tok) for t in consumed):
            self.fail("HISTORY_KAN_SHAPE", f"{consumed + [called.tok]} is not a quad", index)
        if self.kans >= MAX_KANS:
            self.fail("HISTORY_KAN", "more than four kans", index)
        taken = [self._take(seat, t, index) for t in consumed]
        self._apply_call(index, "daiminkan", seat, disc_seat, called, taken)
        self.kans += 1
        self.phase = "rinshan"
        self.turn = seat
        self.drawn[seat] = None

    def _apply_call(
        self, index: int, kind: str, seat: int, disc_seat: int, called: Tile, taken: list[Tile]
    ) -> None:
        assert self.last_discard is not None
        pond = self.ponds[disc_seat][self.last_discard[1]]
        pond.called_by = seat
        self.ev_origins[index] = {"pai": pond.org, "consumed": [t.org for t in taken]}
        self.melds[seat].append(
            Meld(kind, [called, *taken], called, disc_seat, (disc_seat, self.last_discard[1]))
        )
        self.last_discard = None

    def _on_ankan(self, index: int, ev: dict) -> None:
        seat = int(ev["actor"])
        if self.phase != "discard" or seat != self.turn or self.drawn[seat] is None:
            self.fail("HISTORY_TURN_ORDER", f"ankan by seat {seat} out of turn", index)
        consumed = list(ev["consumed"])
        if len(consumed) != 4 or len({tok_type(t) for t in consumed}) != 1:
            self.fail("HISTORY_KAN_SHAPE", f"{consumed} is not four of a kind", index)
        if self.kans >= MAX_KANS:
            self.fail("HISTORY_KAN", "more than four kans", index)
        if self.riichi_declared[seat] and tok_type(consumed[0]) != tok_type(self.drawn[seat].tok):
            self.fail("HISTORY_KAN_RIICHI", "a riichi hand may only kan the tile it just drew", index)
        if self.riichi_pending == seat:
            self.fail("HISTORY_ORDER", "ankan between riichi declaration and discard", index)
        taken = [self._take(seat, t, index) for t in consumed]
        self.melds[seat].append(Meld("ankan", taken))
        self.ev_origins[index] = {"consumed": [t.org for t in taken]}
        self.kans += 1
        self.drawn[seat] = None
        self.phase = "rinshan"

    def _on_kakan(self, index: int, ev: dict) -> None:
        seat = int(ev["actor"])
        token = ev["pai"]
        if self.phase != "discard" or seat != self.turn or self.drawn[seat] is None:
            self.fail("HISTORY_TURN_ORDER", f"kakan by seat {seat} out of turn or without a draw", index)
        if self.riichi_declared[seat]:
            self.fail("HISTORY_KAN_RIICHI", "kakan after riichi", index)
        pon = None
        for meld in self.melds[seat]:
            if meld.kind == "pon" and tok_type(meld.tiles[0].tok) == tok_type(token):
                pon = meld
                break
        if pon is None:
            self.fail("HISTORY_KAKAN", f"seat {seat} has no pon of {token} to extend", index)
        if self.kans >= MAX_KANS:
            self.fail("HISTORY_KAN", "more than four kans", index)
        tile = self._take(seat, token, index)
        pon.tiles.append(tile)
        pon.kind = "kakan"
        self.ev_origins[index] = {"pai": tile.org}
        self.kans += 1
        self.drawn[seat] = None
        self.phase = "rinshan"

    def _on_dora(self, index: int, ev: dict) -> None:
        marker = ev.get("dora_marker")
        if self.dora_shown - 1 >= self.kans:
            self.fail("HISTORY_DORA", "dora indicator revealed without a kan", index)
        expected = self.rec.dead_wall[4 + 2 * self.dora_shown]
        if marker != expected:
            self.fail(
                "HISTORY_DORA", f"revealed indicator {marker} but the dead wall holds {expected}", index
            )
        self.ev_origins[index] = {"pai": ("d", 4 + 2 * self.dora_shown)}
        self.dora_shown += 1

    # ---- end ------------------------------------------------------------------
    def _finish(self) -> None:
        rec = self.rec
        decision = rec.decision
        seat = int(decision["seat"])
        kind = decision.get("kind", "discard")
        if not self.check_decision:
            kind = "none"
        if kind == "none":
            pass
        elif kind == "discard":
            if self.phase != "discard" or self.turn != seat:
                self.fail(
                    "DECISION_MISMATCH",
                    f"the record ends in phase {self.phase} (seat {self.turn}) but the decision is a discard by "
                    f"seat {seat}",
                    rule=3,
                )
        elif kind == "call_response":
            if self.phase != "response" or self.last_discard is None or self.last_discard[0] == seat:
                self.fail(
                    "DECISION_MISMATCH",
                    "call_response decision needs another seat's discard as the last event", rule=3
                )
            if not self._has_call_option(seat):
                self.fail(
                    "DECISION_NO_CALL_OPTION", f"seat {seat} has no legal chi/pon/kan on the offered discard",
                    rule=3
                )
        else:
            self.fail("DECISION_MISMATCH", f"unknown decision kind {kind!r}", rule=3)
        # tiles that left the wall must be distinct instances: final conservation (constraint 1, snapshot half)
        hand_origin_final: dict[ORIGIN, str] = {}
        for seat_i in range(4):
            for tile in self.hands[seat_i]:
                hand_origin_final[tile.org] = tile.tok
        live_remaining = [(i, rec.live_wall[i]) for i in range(self.live_ptr, LIVE_WALL_SIZE)]
        snap = Snapshot(
            hands=self.hands,
            drawn=self.drawn,
            ponds=self.ponds,
            melds=self.melds,
            live_remaining=live_remaining,
            dead=list(rec.dead_wall),
            dora_indicators=[rec.dead_wall[4 + 2 * k] for k in range(self.dora_shown)],
            scores=list(self.scores),
            kyotaku=self.kyotaku,
            riichi_declared=list(self.riichi_declared),
            riichi_accepted=list(self.riichi_accepted),
            riichi_event=list(self.riichi_event),
            riichi_pond_index=list(self.riichi_pond_index),
            kans=self.kans,
            live_ptr=self.live_ptr,
            phase=self.phase,
            turn=self.turn,
            last_discard=self.last_discard,
            forbidden_types=set(self.forbidden),
            ev_origins=self.ev_origins,
            hand_origin_final=hand_origin_final,
            passed_types=[set(s) for s in self.passed_types],
        )
        self.snapshot = snap
        self._snapshot_conservation(snap)

    def _has_call_option(self, seat: int) -> bool:
        assert self.last_discard is not None
        disc_seat, pond_index = self.last_discard
        offered = tok_type(self.ponds[disc_seat][pond_index].tok)
        if self.riichi_declared[seat]:
            return False
        counts = counts34(t.tok for t in self.hands[seat])
        if counts[offered] >= 2:
            return True
        if seat == (disc_seat + 1) % 4 and offered < 27:
            suit_base = (offered // 9) * 9
            def has(delta: int) -> bool:
                u = offered + delta
                return suit_base <= u < suit_base + 9 and counts[u] > 0
            if (has(-2) and has(-1)) or (has(-1) and has(1)) or (has(1) and has(2)):
                return True
        return False

    def _snapshot_conservation(self, snap: Snapshot) -> None:
        tokens: list[str] = []
        for seat in range(4):
            tokens.extend(t.tok for t in snap.hands[seat])
            for pond in snap.ponds[seat]:
                if pond.called_by is None:
                    tokens.append(pond.tok)
            for meld in snap.melds[seat]:
                tokens.extend(t.tok for t in meld.tiles)
        tokens.extend(tok for _, tok in snap.live_remaining)
        # the first ``kans`` dead-wall tiles have been drawn (they sit in hands/melds/ponds already);
        # the live-wall tail tiles that replenish the dead wall stay listed once, in live_remaining
        tokens.extend(snap.dead[snap.kans :])
        counts = Counter(tokens)
        for token, supply in SUPPLY.items():
            have = counts.get(token, 0)
            if have != supply:
                self.violations.append(
                    Violation(
                        "CONS_SNAPSHOT", 1,
                        f"after replay token {token} appears {have} times in hands/ponds/melds/walls, expected "
                        f"{supply}",
                    )
                )
        if self.violations:
            raise _Stop


def replay(
    rec: Record, *, upto: int | None = None, check_decision: bool = True
) -> tuple[Snapshot | None, list[Violation]]:
    """Replay the record (optionally only its first ``upto`` events); returns ``(snapshot or None, violations)``."""
    replayer = Replayer(rec, upto=upto, check_decision=check_decision)
    snapshot = replayer.run()
    return snapshot, replayer.violations


# --------------------------------------------------------------------------------------
# derived public facts
# --------------------------------------------------------------------------------------


def safe_types_against(snap: Snapshot, seat: int) -> set[int]:
    """Tile types that cannot be ronned by ``seat`` (own discards plus tiles that passed after its riichi)."""
    out = {tok_type(p.tok) for p in snap.ponds[seat]}
    out |= snap.passed_types[seat] if snap.riichi_declared[seat] else set()
    return out


def seat_wind(seat: int, oya: int) -> int:
    """0 = East ... 3 = North."""
    return (seat - oya) % 4


def hand_dora_count(tokens: Iterable[str], dora_types: Iterable[int]) -> int:
    dora_set = list(dora_types)
    total = 0
    for token in tokens:
        total += int(is_red(token))
        total += dora_set.count(tok_type(token))
    return total


def visible_counts(snap: Snapshot, viewer: int) -> list[int]:
    """How many tiles of each type ``viewer`` can see (own hand, all ponds, all melds, revealed indicators)."""
    out = [0] * 34
    for tile in snap.hands[viewer]:
        out[tok_type(tile.tok)] += 1
    for seat in range(4):
        for pond in snap.ponds[seat]:
            if pond.called_by is None:
                out[tok_type(pond.tok)] += 1
        for meld in snap.melds[seat]:
            # a concealed quad is public as a quad, the claimed tile of an open meld is already counted here
            for tile in meld.tiles:
                out[tok_type(tile.tok)] += 1
    for indicator in snap.dora_indicators:
        out[tok_type(indicator)] += 1
    return out


def layout_counts_ok(tokens: Iterable[str]) -> bool:
    counts = Counter(tokens)
    return all(
        counts.get(token, 0) == supply for token, supply in SUPPLY.items()
    ) and set(counts) <= set(SUPPLY)


# --------------------------------------------------------------------------------------
# mjai export
# --------------------------------------------------------------------------------------


def to_mjai_events(rec: Record, viewer: int | None = None, *, with_header: bool = True) -> list[dict]:
    """mjai event list for the record.

    ``viewer=None`` gives the god-view log; with a seat the other seats' initial hands and draws are masked
    with ``"?"`` exactly like the public prefixes the engine adapters consume.  ``reach_accepted`` events are
    inserted after every riichi discard (the record itself never holds a ron); when the last event is the
    riichi discard itself (a claim decision on it) the acceptance is not yet part of the prefix.
    """
    meta = rec.meta
    events: list[dict] = []
    if with_header:
        events.append({"type": "start_game"})
        tehais = []
        for seat, hand in enumerate(rec.init_hands):
            tehais.append(list(hand) if viewer is None or viewer == seat else ["?"] * 13)
        events.append(
            {
                "type": "start_kyoku",
                "bakaze": meta["bakaze"],
                "dora_marker": rec.dead_wall[4],
                "kyoku": int(meta["kyoku"]),
                "honba": int(meta.get("honba", 0)),
                "kyotaku": int(meta.get("kyotaku", 0)),
                "oya": int(meta["oya"]),
                "scores": [int(s) for s in meta["scores"]],
                "tehais": tehais,
            }
        )
    pending_accept: int | None = None
    previous: dict | None = None
    for ev in rec.events:
        etype = ev["type"]
        if etype == "reach_accepted":
            pending_accept = None
        elif pending_accept is not None and etype in ("tsumo", "chi", "pon", "daiminkan"):
            events.append({"type": "reach_accepted", "actor": pending_accept})
            pending_accept = None
        out = dict(ev)
        if etype == "tsumo" and viewer is not None and int(ev["actor"]) != viewer:
            out["pai"] = "?"
        events.append(out)
        if etype == "dahai" and previous is not None and previous["type"] == "reach" and previous[
            "actor"
        ] == ev[
            "actor"
        ]:
            pending_accept = int(ev["actor"])
        previous = ev
    return events
