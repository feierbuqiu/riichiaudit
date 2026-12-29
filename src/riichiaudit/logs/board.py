"""Public observation boundaries and hidden tile state for offline replay of mjai events.

``Board`` holds only what is visible at the table; ``PublicView`` pairs it with exactly one player's hand.
``normalized_events`` yields the events with their positions and settles one difference between log converters: where
a delayed kan dora indicator is written."""

from __future__ import annotations

from collections import Counter
from dataclasses import dataclass, field

from riichiaudit.tiles.codes import (  # noqa: F401  (re-exported)
    BASE, HONORS, SUITS, SUPPLY, TILE_ID, TILE_ORDER, TILES, YAOC, base_counts, bits, dora_tile, iter_bits,
    physical_counts,
)


CALLS = frozenset(("chi", "pon", "daiminkan", "kakan", "ankan"))
OPEN_KANS = frozenset(("daiminkan", "kakan"))


class ReplayError(ValueError):
    """The event stream contradicts itself or the rules."""


def normalized_events(events: list[dict], early_kan_dora: bool = False, audit: Counter | None = None):
    """(event number, event) pairs, with the indicator of a delayed kan dora placed at the cut between the discard
    and the responses to it.

    Some converters write the indicator before that discard (``early_kan_dora=True``); it is then held back until after
    the discard is chosen, but before any response.  Indicators of concealed quads keep their place, also when they are
    written before the draw from the dead wall.
    """
    due = []
    deferred = {}
    for index, event in enumerate(events):
        kind = event["type"]
        if kind == "start_kyoku":
            due.clear()
        elif kind in CALLS and kind not in ("chi", "pon"):
            due.append(kind)
        elif kind == "dora":
            if not due:
                raise ReplayError("dora_without_kan")
            kan = due.pop(0)
            if kan in OPEN_KANS:
                prev = events[index - 1]["type"]
                if audit is not None:
                    audit[f"{kan}_dora_previous_{prev}"] += 1
                if early_kan_dora and prev in ("tsumo", "reach", "dora"):
                    end = index + 1
                    while end < len(events) and events[end]["type"] in ("reach", "dora"):
                        end += 1
                    if end < len(events) and events[end]["type"] == "dahai":
                        deferred.setdefault(end, []).append((index, event))
                        if audit is not None:
                            audit[f"{kan}_dora_moved_to_response"] += 1
                        continue
        yield index, event
        if index in deferred:
            yield from deferred.pop(index)
    if deferred:
        raise AssertionError("Deferred marker escaped its response window")


@dataclass(frozen=True, slots=True)
class Meld:
    kind: str
    tiles: tuple[int, ...]
    target: int


@dataclass(frozen=True, slots=True)
class Discard:
    index: int
    seat: int
    turn: int
    tile: int
    tsumogiri: bool | None
    declared: bool
    after_acceptance: bool


@dataclass(slots=True)
class Board:
    """Only desk-visible state. Opponent hands and unexposed wall are absent."""

    wind: int
    number: int
    dealer: int
    first_dealer: int
    honba: int
    pot: int
    scores: list[int]
    markers: list[int]
    public: list[int]
    dora: list[int]
    melds: list[list[Meld]] = field(default_factory=lambda: [[], [], [], []])
    river: list[list[Discard]] = field(default_factory=lambda: [[], [], [], []])
    river_types: list[int] = field(default_factory=lambda: [0] * 4)
    passed_types: list[int] = field(default_factory=lambda: [0] * 4)
    declaration: list[Discard | None] = field(default_factory=lambda: [None] * 4)
    reached: list[int] = field(default_factory=list)
    ippatsu: list[bool] = field(default_factory=lambda: [False] * 4)
    double_reach: list[bool] = field(default_factory=lambda: [False] * 4)
    need_discard: int | None = None
    draw_tile: int | None = None
    offer: Discard | None = None
    pending_reach: int | None = None
    calls: int = 0
    draws_left: int = 70
    known_tsumogiri: list[int] = field(default_factory=lambda: [0] * 4)
    forbidden_discard: int = 0

    @classmethod
    def open(cls, event: dict, first_dealer: int) -> Board:
        marker = TILE_ID[event["dora_marker"]]
        dora = [0] * 34
        dora[dora_tile(marker)] += 1
        public = [0] * 37
        public[marker] = 1
        return cls(HONORS.index(event["bakaze"]), event["kyoku"], event["oya"], first_dealer,
                   event["honba"], event["kyotaku"], list(event["scores"]), [marker], public, dora)

    @property
    def round_code(self) -> str:
        return f"{HONORS[self.wind]}{self.number}"

    def genbutsu(self, seat: int) -> int:
        return self.river_types[seat] | self.passed_types[seat]

    def register_marker(self, tile: int) -> None:
        self.markers.append(tile)
        self.public[tile] += 1
        self.dora[dora_tile(tile)] += 1

    def settle_offer(self) -> None:
        if self.offer is None:
            return
        mask = 1 << BASE[self.offer.tile]
        for seat in self.reached:
            if seat != self.offer.seat:
                self.passed_types[seat] |= mask
        self.offer = None

    def discard(self, index: int, event: dict) -> Discard:
        seat = event["actor"]
        tile = TILE_ID[event["pai"]]
        river = self.river[seat]
        declared = self.pending_reach == seat
        discarded = Discard(index, seat, len(river) + 1, tile, event.get("tsumogiri"), declared,
                            seat in self.reached)
        self.public[tile] += 1
        river.append(discarded)
        self.river_types[seat] |= 1 << BASE[tile]
        self.known_tsumogiri[seat] += int(discarded.tsumogiri is not None)
        if declared:
            self.declaration[seat] = discarded
        elif seat in self.reached:
            self.ippatsu[seat] = False
        self.offer = discarded
        self.need_discard = self.draw_tile = None
        self.forbidden_discard = 0
        return discarded

    def accept_riichi(self, seat: int) -> None:
        self.reached.append(seat)
        self.ippatsu[seat] = True
        self.double_reach[seat] = self.calls == 0 and len(self.river[seat]) == 1
        self.pending_reach = None
        self.pot += 1
        self.scores[seat] -= 1000

    def apply_call(self, event: dict) -> tuple[int, ...]:
        seat, kind = event["actor"], event["type"]
        melds = self.melds[seat]
        consumed = tuple(TILE_ID[token] for token in event["consumed"])
        removed = consumed
        if kind == "ankan":
            melds.append(Meld(kind, consumed, seat))
        elif kind == "kakan":
            tile = TILE_ID[event["pai"]]
            slot = next(i for i, m in enumerate(melds) if m.kind == "pon" and BASE[m.tiles[0]] == BASE[tile])
            melds[slot] = Meld(kind, (*consumed, tile), melds[slot].target)
            removed = (tile,)
        else:
            tile = TILE_ID[event["pai"]]
            melds.append(Meld(kind, (tile, *consumed), event["target"]))
            if kind in ("chi", "pon"):
                self.forbidden_discard = forbidden_after_call(tile, consumed, kind)
        for tile in removed:
            self.public[tile] += 1
        self.calls += 1
        self.ippatsu[:] = (False, False, False, False)
        self.need_discard = seat if kind in ("chi", "pon") else None
        self.draw_tile = None
        return removed


def forbidden_after_call(tile: int, consumed: tuple[int, ...], kind: str) -> int:
    base = BASE[tile]
    mask = 1 << base
    if kind != "chi":
        return mask
    lo, hi = sorted(BASE[t] for t in consumed)
    if base < lo and hi % 9 < 8:
        mask |= 1 << (hi + 1)
    elif base > hi and lo % 9 > 0:
        mask |= 1 << (lo - 1)
    return mask


@dataclass(frozen=True, slots=True)
class PublicView:
    """A synchronous view of a public board and exactly one player's hand."""

    board: Board
    seat: int
    hand: tuple[int, ...]
    kind: str

    def discards(self) -> tuple[int, ...]:
        if self.kind != "discard":
            return ()
        if self.seat in self.board.reached:
            tile = self.board.draw_tile
            return () if tile is None else (tile,)
        forbidden = self.board.forbidden_discard
        return tuple(
            t for t in sorted(set(self.hand), key=TILE_ORDER.__getitem__) if not forbidden & (1 << BASE[t])
        )
