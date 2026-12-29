"""Replay every hand (kyoku) of a game and write one row per discard decision and per claim opportunity.

The public features come from ``riichiaudit.logs.features``; columns beginning with ``gt_`` are computed from the hidden
tiles and results and must never be used as inputs.

    for kyoku, phase in rounds_in_game(events):
        summary, rows = replay_round(phase, game, kyoku)

``events`` are the mjai events of one game; ``game`` is a dictionary with ``game_id``, ``first_dealer``,
``final_ranks`` and, optionally, ``source`` and ``rank_points`` (placement points per seat)."""

from __future__ import annotations

from collections import Counter
from dataclasses import dataclass
from itertools import combinations
import json

from riichienv._riichienv import Conditions, HandEvaluator

from riichiaudit.logs.board import (
    CALLS, Board, PublicView, ReplayError, forbidden_after_call, normalized_events,
)
from riichiaudit.logs.features import (
    WINDS, honor_yaku_types, is_middle, score_evaluator, symbolic_features, visible_inventory,
)
from riichiaudit.tiles.codes import BASE, SUPPLY, TILE_ID, base_counts, bits
from riichiaudit.tiles.shape import discard_values, shape_and_waits, wait_shapes


CALL_KIND = {"chi": 1, "pon": 2, "daiminkan": 4}
EVENT_TOKEN = {
    "tsumo": "t", "dahai": "d", "chi": "c", "pon": "p", "daiminkan": "m", "kakan": "k",
    "ankan": "a", "dora": "b", "reach": "r", "reach_accepted": "s",
}


def call_options(view: PublicView) -> tuple[int, bytes]:
    """Publicly available chi/pon/daiminkan variants at a live offer."""
    board, seat, hand = view.board, view.seat, view.hand
    offer = board.offer
    if offer is None or seat in board.reached or board.draws_left == 0:
        return 0, b""
    tile = offer.tile
    base = BASE[tile]
    matching = [t for t in hand if BASE[t] == base]
    options = set()
    counts = Counter(hand)
    other_tiles = counts.keys()
    if len(matching) >= 2 and any(BASE[t] != base for t in other_tiles):
        options.update((2, *sorted(consumed)) for consumed in combinations(matching, 2))
    if len(matching) == 3 and sum(
        m.kind in ("daiminkan", "kakan", "ankan") for ms in board.melds for m in ms
    ) < 4:
        options.add((4, *sorted(matching)))
    if base < 27 and seat == (offer.seat + 1) % 4:
        by_base = {}
        for token in other_tiles:
            by_base.setdefault(BASE[token], []).append(token)
        for lo in (base - 2, base - 1, base):
            if lo < 0 or lo // 9 != base // 9 or lo % 9 > 6:
                continue
            a, b = [t for t in range(lo, lo + 3) if t != base]
            for ca in by_base.get(a, ()):
                for cb in by_base.get(b, ()):
                    restriction = forbidden_after_call(tile, (ca, cb), "chi")
                    if any(
                        counts[t] > (t == ca) + (t == cb) and not restriction & (1 << BASE[t])
                            for t in other_tiles
                    ):
                        options.add((1, ca, cb))
    mask = 0
    choices = bytearray()
    for option in sorted(options):
        mask |= option[0]
        choices.extend(option)
    return mask, bytes(choices)


def rankable_first_honor(
    view: PublicView, inventory, legal: tuple[int, ...]
) -> tuple[int | None, int | None, str | None]:
    board, seat = view.board, view.seat
    if view.kind != "discard" or board.river[seat] or board.draw_tile is None or board.draws_left == 0:
        return None, None, None
    threats = []
    honors = tuple(
        t for t in legal if 27 <= t < 34 and inventory.counts[t] == 1 and inventory.table_base[t] == 0
    )
    if not honors:
        return None, None, None
    for target in range(4):
        if target == seat or target in board.reached:
            continue
        wind = (target - board.dealer) % 4
        tie_position = (target - seat) % 4
        if board.wind == wind == 0 and 27 in honors:
            threats.append((0, 0, 27, tie_position, target, "double_east"))
        suited = [BASE[t] // 9 for m in board.melds[target] if m.kind != "ankan" for t in m.tiles[:1]
                  if BASE[t] < 27]
        if len(suited) >= 2 and len(set(suited)) == 1:
            value_honors = honor_yaku_types(board.wind, wind)
            for tile in honors:
                if tile in value_honors:
                    threats.append((1, -len(suited), tile, tie_position, target, "apparent_flush"))
    if threats:
        _, _, tile, _, target, reason = min(threats)
        return tile, target, reason
    return None, None, None


@dataclass(slots=True)
class PrivateRound:
    board: Board
    hands: list[list[int]]
    temp_furiten: int = 0
    missed_riichi: int = 0
    stable: list[tuple[int, int] | None] | None = None

    def __post_init__(self):
        self.stable = [None] * 4

    def view(self, seat: int, kind: str) -> PublicView:
        return PublicView(self.board, seat, tuple(self.hands[seat]), kind)

    def check_stock(self) -> tuple[int, ...]:
        totals = self.board.public.copy()
        for hand in self.hands:
            for tile in hand:
                totals[tile] += 1
        remainder = tuple(n - k for n, k in zip(SUPPLY, totals, strict=True))
        if min(remainder) < 0 or sum(totals) + sum(remainder) != 136:
            raise ValueError("The physical tile inventory failed")
        # Prior to settlement only hidden wall tiles are unaccounted for.
        if sum(remainder) != self.board.draws_left + 14 - len(self.board.markers):
            raise ValueError("The hidden wall size and observed draw/dora ledger differ")
        return remainder

    def shape(self, seat: int) -> tuple[int, int]:
        state = self.stable[seat]
        if state is None:
            c = bytes(base_counts(self.hands[seat]))
            state = shape_and_waits(c, len(self.board.melds[seat]))
            self.stable[seat] = state
        return state

    def ron_value(self, seat: int, tile: int, *, chankan: bool = False) -> int:
        board = self.board
        _, waits = self.shape(seat)
        if not (waits & (1 << BASE[tile])):
            return 0
        if (self.temp_furiten | self.missed_riichi) & (1 << seat) or board.river_types[seat] & waits:
            return 0
        own = tuple(sorted(self.hands[seat]))
        melds = tuple(board.melds[seat])
        hand_ids, fixed, ids = score_evaluator(own, melds)
        if ids[tile] is None:
            return 0
        reached = seat in board.reached
        flags = Conditions(
            riichi=reached, double_riichi=board.double_reach[seat], ippatsu=board.ippatsu[seat],
            houtei=board.draws_left == 0 and not chankan, chankan=chankan,
            player_wind=WINDS[(seat - board.dealer) % 4], round_wind=WINDS[board.wind], honba=board.honba
        )
        value = HandEvaluator([*hand_ids, ids[tile]], fixed).calc(
            ids[tile], [4 * BASE[t] for t in board.markers], [], flags
        )
        return value.ron_agari if value.is_win else 0

    def mark_missed(self, source: int, tile: int, winners: set[int], *, ankan=False) -> None:
        for seat in range(4):
            if seat == source or seat in winners:
                continue
            _, waits = self.shape(seat)
            if not waits & (1 << BASE[tile]):
                continue
            if ankan and (
                self.board.melds[seat]
                    or not wait_shapes(bytes(base_counts(self.hands[seat])), 0, waits)[1] == "kokushi"
            ):
                continue
            self.temp_furiten |= 1 << seat
            if seat in self.board.reached:
                self.missed_riichi |= 1 << seat

    def draw(self, seat: int, tile: int) -> None:
        self.board.settle_offer()
        self.board.draws_left -= 1
        self.board.need_discard = seat
        self.board.draw_tile = tile
        self.hands[seat].append(tile)
        self.stable[seat] = None

    def discard(self, index: int, event: dict):
        seat = event["actor"]
        self.hands[seat].remove(TILE_ID[event["pai"]])
        self.stable[seat] = None
        self.temp_furiten &= ~(1 << seat)
        return self.board.discard(index, event)

    def call(self, event: dict) -> None:
        self.board.settle_offer()
        seat = event["actor"]
        for tile in self.board.apply_call(event):
            self.hands[seat].remove(tile)
        self.stable[seat] = None


def private_labels(state: PrivateRound, seat: int, choices: tuple[int, ...], actual_tile: int | None) -> dict:
    waits, masks, points = [0] * 4, [0] * 4, [0] * 4
    tenpai = 0
    for other in range(4):
        if other == seat:
            continue
        value, wait_mask = state.shape(other)
        tenpai |= (value == 0) << other
        waits[other] = wait_mask
        if wait_mask:
            for tile in choices:
                delivered = state.ron_value(other, tile)
                if delivered:
                    masks[other] |= 1 << tile
                    if tile == actual_tile:
                        points[other] = delivered
    return {"gt_opp_tenpai_mask": tenpai, "gt_opp_wait_mask": waits,
            "gt_opp_legal_ron_mask": masks, "gt_discard_legal_ron_points_by_seat": points}


def before_discard(state: PrivateRound, step: int, event: dict, declared: bool,
                   choice_followup: list[dict], game: dict, kyoku_idx: int, trace,
                   *, compute_improvements: bool = True) -> dict | None:
    seat = event["actor"]
    view = state.view(seat, "discard")
    board = state.board
    turn = len(board.river[seat]) + 1
    actual = TILE_ID[event["pai"]]
    legal = view.discards()
    if actual not in legal:
        raise ReplayError(f"actual_discard_excluded_at_{step}")
    # Apply the row filter using only the public state. An observed declaration
    # must satisfy the same self-tenpai predicate, so it cannot open the filter.
    ready = (turn == 1 or turn >= 14 or board.round_code == "S4"
             or any(other != seat for other in board.reached) or board.draw_tile is None)
    if not ready:
        counts = bytes(base_counts(view.hand))
        best, _, _ = discard_values(counts, len(board.melds[seat]), bits(BASE[t] for t in legal))
        ready = best <= 1
    if not ready:
        return None
    inventory = visible_inventory(view)
    public = symbolic_features(view, inventory, legal, compute_improvements)
    if trace is not None:
        trace(state, view, step, public)
    known_shape = shape_detail = good = structural = points_class = None
    ron = [e for e in choice_followup if e["type"] == "hora" and e["actor"] != seat and e["target"] == seat]
    if declared or public.values[actual] == 0:
        counts = bytearray(inventory.counts)
        counts[BASE[actual]] -= 1
        _, structural = shape_and_waits(bytes(counts), len(board.melds[seat]))
        known_shape, shape_detail, good = wait_shapes(bytes(counts), len(board.melds[seat]), structural)
        if declared and known_shape is None:
            raise ReplayError(f"reach_without_tenpai_at_{step}")
    if declared:
        target = next((s for s in board.reached if s != seat), None)
        if target is None:
            target = max(((seat + off) % 4 for off in (1, 2, 3)),
                         key=lambda s: sum(m.kind != "ankan" for m in board.melds[s]))
        genbutsu = bool(board.genbutsu(target) & (1 << BASE[actual])) if board.river[target] else None
    else:
        target = genbutsu = None
    honor, honor_target, threat = rankable_first_honor(view, inventory, legal)
    row = {
        "game_id": game["game_id"], "source": game.get("source"), "kyoku_idx": kyoku_idx, "step_idx": step,
        "seat": seat, "decision_kind": "draw_discard" if board.draw_tile is not None else "post_call_discard",
        **public.features, **public.context,
        "public_ref_dama_furiten": (
            bool(
                (
                    board.river_types[seat] | (1 << BASE[public.reference])
                ) & public.context["public_ref_wait_mask"] or state.temp_furiten & (1 << seat)
                    or state.missed_riichi & (1 << seat)
            ) if public.reference is not None and public.context["public_ref_wait_mask"] is not None else None
        ),
        "public_call_mask": None, "public_call_variants": None, "public_first_honor_tile": honor,
        "public_first_honor_target": honor_target, "public_first_honor_threat": threat,
        "action_type": "riichi_discard" if declared else "discard", "action_tile": actual,
        "action_tsumogiri": event.get("tsumogiri"), "action_discard_shanten": public.values[actual],
        "action_riichi_risk_target": target, "action_riichi_discard_is_genbutsu": genbutsu,
        "action_is_genbutsu_mask": bits(
            s for s in range(4) if s != seat and board.genbutsu(s) & (1 << BASE[actual])
        ),
        "gt_action_wait_shape": known_shape, "gt_action_wait_shape_detail": shape_detail,
        "gt_action_goodshape": good, "gt_action_wait_mask": structural, "gt_discard_is_ron": bool(ron),
        "gt_ron_points": sum(-e["deltas"][seat] for e in ron),
        "gt_ron_winner_mask": bits(e["actor"] for e in ron), **private_labels(state, seat, legal, actual),
    }
    if ron:
        # Legal wait uses markers available in the reaction window. The
        # observed settlement is allowed to contain subsequently revealed ura.
        for hit in ron:
            other = hit["actor"]
            if not row["gt_opp_wait_mask"][other] & (1 << BASE[actual]):
                raise ReplayError(f"observed_ron_shape_error_at_{step}")
    return row


def after_discard(state: PrivateRound, followup: list[dict], game: dict, kyoku_idx: int, t: int,
                  trace, *, compute_improvements: bool = True):
    board, offer = state.board, state.board.offer
    call = next((e for e in followup if e["type"] in CALL_KIND), None)
    winners = {e["actor"] for e in followup if e["type"] == "hora" and e["target"] == offer.seat}
    for off in (1, 2, 3):
        seat = (offer.seat + off) % 4
        view = state.view(seat, "call")
        call_mask, variants = call_options(view)
        did_call = call is not None and call["actor"] == seat
        if not call_mask:
            if did_call:
                raise ReplayError(f"observed_call_excluded_at_{t}")
            continue
        public = symbolic_features(view, compute_improvements=compute_improvements)
        if trace is not None:
            trace(state, view, t, public)
        action = call[
            "type"
        ] if did_call else "ron" if seat in winners else "censored" if winners or call else "pass"
        yield {
            "game_id": game["game_id"], "source": game.get("source"), "kyoku_idx": kyoku_idx, "step_idx": t,
            "seat": seat, "decision_kind": "call_response", **public.features, **public.context,
            "public_call_mask": call_mask, "public_call_variants": variants, "action_type": action,
            "action_tile": offer.tile, "action_tsumogiri": None, "gt_discard_is_ron": None,
            "gt_ron_points": None, "gt_ron_winner_mask": bits(winners),
            **private_labels(state, seat, (), None),
        }
    state.mark_missed(offer.seat, offer.tile, winners)


def settlement_candidates(events: list[tuple[int, dict]], index: int) -> list[dict]:
    result = []
    while index < len(events):
        event = events[index][1]
        index += 1
        kind = event["type"]
        if kind in ("dora", "reach_accepted"):
            continue
        if kind in CALL_KIND:
            result.append(event)
        elif kind == "hora":
            result.append(event)
            continue
        break
    return result


def public_event(index: int, event: dict) -> list:
    kind = event["type"]
    data = [index, EVENT_TOKEN[kind]]
    if kind == "dora":
        return [*data, TILE_ID[event["dora_marker"]]]
    data.append(event["actor"])
    if kind != "tsumo" and "pai" in event:
        data.append(TILE_ID[event["pai"]])
    if kind == "dahai":
        data.append(event.get("tsumogiri"))
    if kind in CALLS:
        data.append(event.get("target"))
        data.append([TILE_ID[tile] for tile in event["consumed"]])
    return data


def replay_round(events: list[tuple[int, dict]], game: dict, kyoku_idx: int, trace=None,
                 *, compute_improvements: bool = True) -> tuple[dict, list[dict]]:
    opening_idx, opening = events[0]
    board = Board.open(opening, game["first_dealer"])
    state = PrivateRound(board, [[TILE_ID[t] for t in hand] for hand in opening["tehais"]])
    rows = []
    declarations = {}
    first = None
    pending_index = None
    target_actor = None
    timeline = []
    held_at_early_discard = []
    tenpai_on_discard = []
    winners, ron_from = [], []
    score_deltas = [0] * 4
    result = None
    i = 1
    while i < len(events):
        index, event = events[i]
        kind = event["type"]
        if kind in EVENT_TOKEN:
            timeline.append(public_event(index, event))
        if kind == "tsumo":
            state.draw(event["actor"], TILE_ID[event["pai"]])
        elif kind == "reach":
            pending_index, target_actor = index, event["actor"]
        elif kind == "dahai":
            step, declared = (pending_index, True) if pending_index is not None else (index, False)
            if declared and target_actor != event["actor"]:
                raise ReplayError("inconsistent_riichi_discard_actor")
            followup = settlement_candidates(events, i + 1)
            row = before_discard(state, step, event, declared, followup, game, kyoku_idx, trace,
                                 compute_improvements=compute_improvements)
            if row is not None:
                rows.append(row)
            if declared:
                if row is None:
                    raise ReplayError("declared_riichi_missing_decision")
                declarations[event["actor"]] = row
                board.pending_reach = target_actor
                pending_index = target_actor = None
            discard = state.discard(index, event)
            tenpai_on_discard.append([index, int(state.shape(discard.seat)[0] == 0)])
            if discard.turn <= 6 and not discard.after_acceptance and is_middle(BASE[discard.tile]):
                held_at_early_discard.append([index, bits(BASE[t] for t in state.hands[discard.seat])])
            while i + 1 < len(events) and events[i + 1][1]["type"] == "dora":
                i += 1
                marker_idx, marker = events[i]
                timeline.append(public_event(marker_idx, marker))
                board.register_marker(TILE_ID[marker["dora_marker"]])
            rows.extend(after_discard(state, followup, game, kyoku_idx, index, trace,
                                      compute_improvements=compute_improvements))
        elif kind == "reach_accepted":
            seat = event["actor"]
            board.accept_riichi(seat)
            candidate = declarations[seat]
            candidate["gt_riichi_accepted"] = True
            if first is None:
                first = candidate
        elif kind == "dora":
            board.register_marker(TILE_ID[event["dora_marker"]])
        elif kind in CALLS:
            state.call(event)
            if kind in ("kakan", "ankan"):
                tile = TILE_ID[event["pai"] if kind == "kakan" else event["consumed"][0]]
                wins = {e["actor"] for e in settlement_candidates(events, i + 1) if e["type"] == "hora"}
                state.mark_missed(event["actor"], tile, wins, ankan=kind == "ankan")
        elif kind in ("hora", "ryukyoku"):
            result = kind
            score_deltas = [a + b for a, b in zip(score_deltas, event["deltas"], strict=True)]
            if kind == "hora":
                winners.append(event["actor"])
                ron_from.append(event["target"] if event["actor"] != event["target"] else None)
        i += 1
    for candidate in declarations.values():
        candidate.setdefault("gt_riichi_accepted", False)
    for row in rows:
        seat = row["seat"]
        settled = board.scores[seat] + score_deltas[seat]
        row["gt_kyoku_delta_pts"] = settled - opening["scores"][seat]
        row["gt_hanchan_final_rank"] = game["final_ranks"][seat]
        row["gt_hanchan_rank_points"] = game.get("rank_points", [None] * 4)[seat]
    summary = {
        "game_id": game["game_id"], "source": game.get("source"), "kyoku_idx": kyoku_idx,
        "kyoku_round": board.round_code, "dealer": board.dealer, "honba": board.honba,
        "opening_kyotaku": opening["kyotaku"], "opening_scores": opening["scores"],
        "opening_dora": TILE_ID[opening["dora_marker"]], "start_step_idx": opening_idx,
        "end_step_idx": events[-1][0], "first_riichi_seat": first["seat"] if first else None,
        "first_riichi_turn": first["self_turn"] if first else None,
        "first_riichi_step_idx": first["step_idx"] if first else None,
        "gt_first_riichi_wait_shape": first["gt_action_wait_shape"] if first else None,
        "gt_first_riichi_goodshape": first["gt_action_goodshape"] if first else None,
        "gt_first_riichi_won": first["seat"] in winners if first else None, "gt_result_type": result,
        "gt_hora_seats": winners, "gt_ron_from_seats": ron_from,
        "gt_deltas": [board.scores[s] + score_deltas[s] - opening["scores"][s] for s in range(4)],
        "public_timeline": json.dumps(timeline, separators=(",", ":")),
        "gt_early_discard_held_masks": json.dumps(held_at_early_discard, separators=(",", ":")),
        "gt_tenpai_on_discard": json.dumps(tenpai_on_discard, separators=(",", ":")),
    }
    return summary, rows


def rounds_in_game(events: list[dict], early_kan_dora: bool = False, fix_fourth_riichi: bool = False):
    """(hand number, [(event number, event)]) for every hand.

    ``early_kan_dora``: see ``board.normalized_events``.  ``fix_fourth_riichi``: some converters drop the fourth
    ``reach_accepted`` of a hand abandoned because all four declared riichi; the next hand's scores show it."""
    actual = list(normalized_events(events, early_kan_dora))
    start = None
    index = 0
    for i, (_, event) in enumerate(actual):
        kind = event["type"]
        if kind == "start_kyoku":
            start = i
        elif kind == "end_kyoku":
            phase = actual[start:i + 1]
            if fix_fourth_riichi and i + 1 < len(actual) and actual[i + 1][1]["type"] == "start_kyoku":
                fixes = four_reach_fix(phase, actual[i + 1][1])
                if fixes is not None:
                    phase.insert(-2, (phase[-2][0], {"type": "reach_accepted", "actor": fixes}))
            yield index, phase
            index += 1


def four_reach_fix(phase: list[tuple[int, dict]], following: dict) -> int | None:
    opening = phase[0][1]
    area = [e for _, e in phase]
    accepted = {e["actor"] for e in area if e["type"] == "reach_accepted"}
    if (len(accepted) != 3 or area[-2]["type"] != "ryukyoku" or area[-2].get("deltas") != [0] * 4
            or area[-3]["type"] != "dahai" or area[-4]["type"] != "reach"):
        return None
    actor = area[-3]["actor"]
    if actor in accepted or area[-4]["actor"] != actor or following["honba"] != opening["honba"] + 1:
        return None
    if any(following[key] != opening[key] for key in ("bakaze", "kyoku", "oya")):
        return None
    paid = accepted | {actor}
    if following["scores"] == [
        s - 1000 * int(i in paid) for i, s in enumerate(opening["scores"])
    ] and following["kyotaku"] == opening["kyotaku"] + 4:
        return actor
    return None
