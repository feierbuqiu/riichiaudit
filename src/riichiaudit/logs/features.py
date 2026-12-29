"""Forty deterministic features of a decision, computed from public information and the player's own hand.

For a discard or a claim opportunity: shanten, ukeire, value and yaku of the best discard, the danger class of a
candidate tile against one opponent (safe, suji, kabe, early outside, lines through the riichi declaration), and the
table state.  No hidden information is used; ``assert_no_gt_leakage`` guards feature lists against columns named
``gt_*`` and the like."""

from __future__ import annotations

from dataclasses import dataclass
from functools import lru_cache

from riichienv import Meld as EngineMeld, MeldType, Wind
from riichienv._riichienv import Conditions, HandEvaluator

from riichiaudit.guards.leakage import assert_no_gt_leakage
from riichiaudit.logs.board import Discard, Meld, PublicView
from riichiaudit.tiles.codes import BASE, SUPPLY, TILE_ORDER, YAOC, bits, iter_bits
from riichiaudit.tiles.shape import discard_values, effective, shape_and_waits, tenpai_exchanges, wait_shapes


PUBLIC_FEATURE_TYPES = {
    "game_variant": "string",
    "self_turn": "int8",
    "turn_bucket": "string",
    "draws_remaining": "int8",
    "kyoku_round": "string",
    "self_is_dealer": "bool",
    "self_meld_count": "int8",
    "self_shanten": "int8",
    "self_wait_count": "int8",
    "self_ukeire_count": "int16",
    "self_min_han_estimate": "int8",
    "self_visible_dora_count": "int8",
    "score_rank": "int8",
    "score_gap_to_nearest_rank": "int32",
    "num_riichi_opponents": "int8",
    "riichi_opp_is_dealer": "bool",
    "has_first_riichi_opponent": "bool",
    "must_discard_non_genbutsu_to_keep_tenpai": "bool",
    "has_genbutsu_fold_option": "bool",
    "discard_danger_class": "string",
    "one_shanten_options": "string",
    "prior_open_calls_or_kans": "int8",
    "has_yaochuu_and_middle_discards": "bool",
    "has_isolated_honor_and_number_discards": "bool",
    "known_opponent_tsumogiri_count": "int8",
    "target_discard_turn": "int8",
    "target_discard_is_middle": "bool",
    "target_discard_is_tsumogiri": "bool",
    "target_is_riichi": "bool",
    "target_meld_count": "int8",
    "candidate_tile_class": "string",
    "candidate_suji_class": "string",
    "candidate_is_genbutsu": "bool",
    "candidate_visibility_count": "int8",
    "candidate_wall_class": "string",
    "self_riichi_wait_shape": "string",
    "opponent_open_meld_count": "int8",
    "self_dama_ron_yaku_class": "string",
    "self_wait_improvement_count": "int8",
    "score_gap_to_rank_below": "int32",
}
PUBLIC_FEATURE_COLUMNS = tuple(PUBLIC_FEATURE_TYPES)
RISK_SEQUENCE = (
    "genbutsu", "suji_full", "suji_partial", "wall_all", "wall_one_side", "early_outer",
    "aida4ken", "urasuji", "cross_suji", "live_honor", "seen_honor", "musuji_19", "musuji_28",
    "musuji_37", "musuji_456",
)
WINDS = (Wind.East, Wind.South, Wind.West, Wind.North)


def scores_to_ranks(scores: list[int] | tuple[int, ...], first_dealer: int) -> list[int]:
    """Rank 1-4 of each seat; ties go to the seat closer after the first dealer."""
    ranks = [0] * 4
    for rank, seat in enumerate(sorted(range(4), key=lambda s: (-scores[s], (s - first_dealer) % 4)), 1):
        ranks[seat] = rank
    return ranks


def load_public_feature_columns(schema) -> list[str]:
    """Select exactly the public feature columns, with no actions or outcomes."""
    names = schema.names if hasattr(schema, "names") else schema
    available = set(names)
    missing = [name for name in PUBLIC_FEATURE_COLUMNS if name not in available]
    if missing:
        raise ValueError(f"Missing public feature columns: {', '.join(missing)}")
    columns = list(PUBLIC_FEATURE_COLUMNS)
    assert_no_gt_leakage(columns)
    return columns


@dataclass(frozen=True, slots=True)
class Inventory:
    counts: bytes
    left: tuple[int, ...]
    left_base: tuple[int, ...]
    left_mask: int
    table_base: tuple[int, ...]


def visible_inventory(view: PublicView) -> Inventory:
    public = view.board.public
    own = [0] * 37
    for tile in view.hand:
        own[tile] += 1
    left = tuple(n - p - c for n, p, c in zip(SUPPLY, public, own, strict=True))
    if min(left) < 0:
        raise ValueError("Public inventory overtakes the physical tile stock")
    left_base = list(left[:34])
    table = public[:34]
    for red in (34, 35, 36):
        left_base[BASE[red]] += left[red]
        table[BASE[red]] += public[red]
        own[BASE[red]] += own[red]
    return Inventory(bytes(own[:34]), left, tuple(left_base),
                     bits(t for t, n in enumerate(left_base) if n), tuple(table))


def dora_value(tile: int, dora: list[int]) -> int:
    return (tile >= 34) + dora[BASE[tile]]


def held_dora(view: PublicView) -> int:
    dora = view.board.dora
    total = sum(dora_value(tile, dora) for tile in view.hand)
    return total + sum(dora_value(tile, dora) for meld in view.board.melds[view.seat] for tile in meld.tiles)


def availability_count(mask: int, quantities: tuple[int, ...]) -> int:
    return sum(quantities[tile] for tile in iter_bits(mask))


def physical_variants(tile: int) -> tuple[int, ...]:
    return (tile, 34 + tile // 9) if tile in (4, 13, 22) else (tile,)


def drop_tile(hand: tuple[int, ...], tile: int) -> tuple[int, ...]:
    i = hand.index(tile)
    return hand[:i] + hand[i + 1:]


_KINDS = {
    "chi": MeldType.Chi,
    "pon": MeldType.Pon,
    "daiminkan": MeldType.Daiminkan,
    "ankan": MeldType.Ankan,
    "kakan": MeldType.Kakan,
}


@lru_cache(maxsize=32000)
def score_evaluator(hand: tuple[int, ...], melds: tuple[Meld, ...]):
    """Assign distinct 136 tile IDs to the known tiles and leave a slot for the win tile."""
    copies = [1 if t in (4, 13, 22) else 0 for t in range(34)]
    red_used = [False] * 3

    def assign(tile: int) -> int:
        base = BASE[tile]
        if tile >= 34:
            red_used[tile - 34] = True
            return 4 * base
        instance = 4 * base + copies[base]
        copies[base] += 1
        return instance

    hand_ids = [assign(tile) for tile in hand]
    fixed = [EngineMeld(_KINDS[m.kind], [assign(t) for t in m.tiles], m.kind != "ankan", m.target)
             for m in melds]
    future = [4 * t + i if i < 4 else None for t, i in enumerate(copies)]
    future.extend(None if seen else 4 * BASE[i + 34] for i, seen in enumerate(red_used))
    return hand_ids, fixed, tuple(future)


@lru_cache(maxsize=96000)
def normal_value(hand: tuple[int, ...], melds: tuple[Meld, ...], tile: int,
                 markers: tuple[int, ...], seat_wind: int, wind: int, tsumo: bool) -> tuple[int, int]:
    hand_ids, fixed, ids = score_evaluator(hand, melds)
    if ids[tile] is None:
        return 0, 0
    flags = Conditions(tsumo=tsumo, player_wind=WINDS[seat_wind], round_wind=WINDS[wind])
    result = HandEvaluator([*hand_ids, ids[tile]], fixed).calc(
        ids[tile], [4 * BASE[t] for t in markers], [], flags,
    )
    if not result.is_win:
        return 0, 0
    return result.han, result.ron_agari


def dama_values(hand: tuple[int, ...], melds: tuple[Meld, ...], structural: int,
                left: tuple[int, ...], markers: tuple[int, ...], seat_wind: int, wind: int
                ) -> tuple[str | None, int, int]:
    rons = []
    hans = []
    for base in iter_bits(structural):
        # Dama class is per base kind. If both variants are unseen, retain the
        # lower value for the hand's minimum. Aka by itself supplies no yaku.
        for tile in physical_variants(base):
            if left[tile]:
                ron_han, ron_pt = normal_value(hand, melds, tile, markers, seat_wind, wind, False)
                tsumo_han, _ = normal_value(hand, melds, tile, markers, seat_wind, wind, True)
                rons.append(ron_pt)
                hans.append(min(ron_han, tsumo_han))
    if not rons:
        return None, 0, 0
    minimum = min(rons)
    category = "all" if minimum > 0 else "mixed" if max(rons) > 0 else "none"
    return category, minimum, min(hans)


def nonred_ron_han(hand: tuple[int, ...], melds: tuple[Meld, ...], structural: int,
                   left: tuple[int, ...], markers: tuple[int, ...], seat_wind: int, wind: int
                   ) -> tuple[int | None, int | None, int]:
    """Base-kind dama han, excluding the aka bonus on the hypothetical win tile."""
    values = []
    _, _, ids = score_evaluator(hand, melds)
    for base in iter_bits(structural):
        variants = physical_variants(base)
        if not any(left[t] for t in variants):
            continue
        tile = base if ids[base] is not None else variants[-1]
        han, score = normal_value(hand, melds, tile, markers, seat_wind, wind, False)
        values.append(han - (tile >= 34) if score > 0 else 0)
    if values:
        return min(values), max(values), len(values)
    return None, None, 0


def wait_improvements(hand: tuple[int, ...], counts: bytes, melds: tuple[Meld, ...],
                      waits: int, old_points: int, old_category: str | None,
                      inventory: Inventory, markers: tuple[int, ...], seat_wind: int, wind: int) -> int:
    total = 0
    closed = all(m.kind == "ankan" for m in melds)
    size = len(melds)
    exchanges = tenpai_exchanges(counts, size)
    patterns = {}
    for draw, amount in enumerate(inventory.left):
        if amount == 0:
            continue
        kind = BASE[draw]
        if waits & (1 << kind) and (
            closed or normal_value(hand, melds, draw, markers, seat_wind, wind, True)[0]
        ):
            continue
        discard_mask = exchanges[kind]
        if not discard_mask:
            continue
        left = list(inventory.left)
        left[draw] -= 1
        left = tuple(left)
        draw_hand = tuple(sorted((*hand, draw)))
        for discard_kind in iter_bits(discard_mask):
            if discard_kind == kind and kind not in (4, 13, 22):
                continue
            key = (kind, discard_kind)
            pattern = patterns.get(key)
            if pattern is None:
                drawn = bytearray(counts)
                drawn[kind] += 1
                drawn[discard_kind] -= 1
                new_counts = bytes(drawn)
                _, new_waits = shape_and_waits(new_counts, size)
                shape = wait_shapes(new_counts, size, new_waits)[0] if old_category != "ryanmen" else None
                pattern = patterns[key] = (new_waits, shape)
            new_waits, shape = pattern
            if not any(left[t] for base in iter_bits(new_waits) for t in physical_variants(base)):
                continue
            can_improve_shape = shape == "ryanmen"
            if can_improve_shape and old_points == 0:
                total += amount
                break
            lower_bound = old_points if can_improve_shape else max(1, old_points * 2)
            for discard in physical_variants(discard_kind):
                if discard == draw or discard not in draw_hand:
                    continue
                new_hand = drop_tile(draw_hand, discard)
                if all(normal_value(new_hand, melds, t, markers, seat_wind, wind, False)[1] >= lower_bound
                       for base in iter_bits(new_waits) for t in physical_variants(base) if left[t]):
                    break
            else:
                continue
            total += amount
            break
    return total


@lru_cache(maxsize=4)
def honor_yaku_types(wind: int, seat_wind: int) -> tuple[int, ...]:
    return 27 + wind, 27 + seat_wind, 31, 32, 33


def known_han(view: PublicView, dora: int) -> int:
    board, seat = view.board, view.seat
    honors = honor_yaku_types(board.wind, (seat - board.dealer) % 4)
    fixed = sum(honors.count(BASE[meld.tiles[0]]) for meld in board.melds[seat]
                if meld.kind in ("pon", "daiminkan", "kakan"))
    return fixed + dora if fixed else 0


def is_middle(tile: int) -> bool:
    return tile < 27 and 2 <= tile % 9 <= 6


def tile_class(tile: int) -> str:
    if tile >= 31:
        return "dragon"
    if tile >= 27:
        return "wind"
    rank = tile % 9
    return "terminal" if rank in (0, 8) else "near_terminal" if rank in (1, 7) else "middle_3_7"


def early_relation(source: int, candidate: int) -> str:
    if source >= 27 or candidate >= 27 or source // 9 != candidate // 9 or not is_middle(source):
        return "none"
    rank, distance = source % 9, candidate - source
    if rank == 4:
        return "outer1" if abs(distance) == 1 else "outer2" if abs(distance) == 2 else "none"
    toward_edge = distance if rank > 4 else -distance
    return {-1: "inner1", 1: "outer1", 2: "outer2"}.get(toward_edge, "none")


def early_anchor(river: list[Discard], tile: int) -> tuple[Discard | None, str]:
    fallback = None
    if tile < 27:
        for discard in reversed(river[:6]):
            index_tile = BASE[discard.tile]
            if discard.after_acceptance or not is_middle(index_tile) or index_tile // 9 != tile // 9:
                continue
            relation = early_relation(index_tile, tile)
            if relation != "none":
                return discard, relation
            if fallback is None:
                fallback = discard
    return fallback, "none"


def line_ends(index_tile: int, pairs: tuple[tuple[int, int], ...]) -> set[int]:
    if index_tile >= 27:
        return set()
    suit = index_tile // 9
    return {index_tile + end for left, right in pairs if (index_tile + left) // 9 == suit
            and (index_tile + right) // 9 == suit for end in (left, right)}


URASUJI = ((1, 4), (-1, -4))
CROSS_SUJI = ((-2, 1), (-1, 2))


def declaration_anchors(river: list[Discard], declaration: Discard | None, tile: int):
    if declaration is None or tile >= 27:
        return "none", None, False
    source = BASE[declaration.tile]
    ura = tile in line_ends(source, URASUJI)
    declaration_cross = tile in line_ends(source, CROSS_SUJI)
    aida = False
    last_cross = None
    for discard in reversed(river[:declaration.turn - 1]):
        t = BASE[discard.tile]
        if t // 9 != tile // 9:
            continue
        low = min(source, t)
        aida |= source // 9 == t // 9 and abs(source - t) == 5 and tile in (low + 1, low + 4)
        if last_cross is None and tile in line_ends(t, CROSS_SUJI):
            last_cross = discard.index
    return "aida4ken" if aida else "urasuji_only" if ura else "none", last_cross, declaration_cross


def sides(tile: int) -> tuple[tuple[int, int, int], ...]:
    rank = tile % 9
    left = ((tile - 3, tile - 2, tile - 1),) if rank >= 3 else ()
    right = ((tile + 3, tile + 1, tile + 2),) if rank <= 5 else ()
    return left + right


_SIDES = tuple(sides(t) for t in range(27))


def risk(view: PublicView, inventory: Inventory, target: int | None, tile: int | None) -> dict:
    if tile is None:
        return dict(discard_danger_class=None, candidate_tile_class=None, candidate_suji_class=None,
                    candidate_is_genbutsu=None, candidate_visibility_count=None, candidate_wall_class=None,
                    early=None, early_relation="none", declaration=None, declaration_relation="none",
                    cross_earlier_index=None, cross_declaration=False)
    board = view.board
    tile = BASE[tile]
    label = tile_class(tile)
    visible = 4 - inventory.left_base[tile]
    early = declaration = last_cross = None
    relation = decl_relation = "none"
    decl_cross = False
    genbutsu = None if target is None else bool(board.genbutsu(target) & (1 << tile))
    if target is not None:
        river = board.river[target]
        early, relation = early_anchor(river, tile)
        declaration = board.declaration[target] if target in board.reached else None
        decl_relation, last_cross, decl_cross = declaration_anchors(river, declaration, tile)
    if tile >= 27:
        suji = wall = "not_applicable"
        danger = "live_honor" if inventory.table_base[tile] == 0 else "seen_honor"
    else:
        possible = _SIDES[tile]
        blocked = sum(inventory.left_base[b] == 0 or inventory.left_base[c] == 0 for _, b, c in possible)
        wall = "all_sides" if blocked == len(possible) else "one_side" if blocked else "none"
        if target is None:
            suji = None
        else:
            safe = board.genbutsu(target)
            excluded = sum(bool(safe & (1 << other)) for other, _, _ in possible)
            suji = "suji_full" if excluded == len(possible) else "suji_partial" if excluded else "musuji"
        danger = None
        if suji in ("suji_full", "suji_partial"):
            danger = suji
        elif blocked:
            danger = "wall_all" if wall == "all_sides" else "wall_one_side"
        elif relation in ("outer1", "outer2"):
            danger = "early_outer"
        elif decl_relation != "none":
            danger = "aida4ken" if decl_relation == "aida4ken" else "urasuji"
        elif decl_cross or last_cross is not None:
            danger = "cross_suji"
        elif target is not None:
            danger = ("musuji_19" if label == "terminal" else "musuji_28" if label == "near_terminal"
                      else "musuji_37" if tile % 9 in (2, 6) else "musuji_456")
    return dict(discard_danger_class="genbutsu" if genbutsu else danger, candidate_tile_class=label,
                candidate_suji_class=suji, candidate_is_genbutsu=genbutsu, candidate_visibility_count=visible,
                candidate_wall_class=wall, early=early, early_relation=relation,
                declaration=declaration, declaration_relation=decl_relation,
                cross_earlier_index=last_cross, cross_declaration=decl_cross)


def _target(view: PublicView, tile: int | None) -> int | None:
    board, seat = view.board, view.seat
    if view.kind == "call" and board.offer is not None:
        return board.offer.seat
    if any(other != seat for other in board.reached):
        return next(other for other in board.reached if other != seat)
    if tile is None:
        return None
    options = [(discard.index, other) for other in range(4) if other != seat
               for discard, _ in (early_anchor(board.river[other], BASE[tile]),) if discard is not None]
    return max(options)[1] if options else None


def round_rank_features(view: PublicView) -> tuple[int, int, int | None]:
    board, seat = view.board, view.seat
    scores = board.scores
    ranks = scores_to_ranks(scores, board.first_dealer)
    rank = ranks[seat]
    above = scores[ranks.index(rank - 1)] if rank > 1 else None
    below = scores[ranks.index(rank + 1)] if rank < 4 else None
    gap = scores[seat] - below if below is not None else None
    nearest = scores[seat] - above if above is not None else gap
    if gap is not None and nearest is not None and gap < abs(nearest):
        nearest = gap
    if nearest is None:
        raise AssertionError("Four players require a neighboring rank")
    return rank, nearest, gap


@dataclass(slots=True)
class PublicResult:
    features: dict
    context: dict
    values: dict[int, int]
    reference: int | None


def symbolic_features(
    view: PublicView, inventory: Inventory | None = None, legal: tuple[int, ...] | None = None,
    compute_improvements: bool = True
) -> PublicResult:
    board, seat = view.board, view.seat
    inventory = visible_inventory(view) if inventory is None else inventory
    legal = view.discards() if legal is None else legal
    melds = tuple(board.melds[seat])
    n_melds = len(melds)
    counts = inventory.counts
    held = held_dora(view)
    markers = tuple(board.markers)
    seat_wind = (seat - board.dealer) % 4
    reached = [other for other in board.reached if other != seat]
    sole = reached[0] if len(reached) == 1 else None
    next_seat = (seat + 1) % 4 if view.kind == "discard" else (board.offer.seat + 1) % 4
    own_draws = (board.draws_left + 3 - (seat - next_seat) % 4) // 4
    turn = len(board.river[seat]) + 1
    first = view.kind == "discard" and turn == 1 and board.draw_tile is not None
    rank, nearest, below = round_rank_features(view)

    reference = None
    kept_mask = 0
    values = {}
    reference_hand = tuple(sorted(view.hand))
    reference_counts = counts
    if legal:
        min_shanten, scores, masks = discard_values(
            counts, n_melds, bits(BASE[t] for t in legal), inventory.left_mask
        )
        values = {tile: scores[BASE[tile]] for tile in legal}
        eligible = [t for t in legal if values[t] == min_shanten]
        kept_mask = bits(eligible)
        reference = min(eligible, key=lambda t: (-availability_count(masks[BASE[t]], inventory.left_base),
                                                dora_value(t, board.dora), TILE_ORDER[t]))
        ref_mask = masks[BASE[reference]]
        reference_hand = drop_tile(reference_hand, reference)
        mutable = bytearray(counts)
        mutable[BASE[reference]] -= 1
        reference_counts = bytes(mutable)
    else:
        min_shanten, _ = shape_and_waits(counts, n_melds)
        ref_mask = effective(counts, n_melds, min_shanten, inventory.left_mask)
    uptake = availability_count(ref_mask, inventory.left_base)
    shape = shape_detail = dama_class = improvements = dama_pts = None
    ref_min_han = ref_max_han = None
    ref_wait_kinds = 0
    if min_shanten == 0:
        _, waits = shape_and_waits(reference_counts, n_melds)
        shape, shape_detail, _ = wait_shapes(reference_counts, n_melds, waits)
        dama_class, dama_pts, han = dama_values(reference_hand, melds, waits, inventory.left,
                                               markers, seat_wind, board.wind)
        if shape == "ryanmen" and not reached and not any(m.kind != "ankan" for m in melds):
            ref_min_han, ref_max_han, ref_wait_kinds = nonred_ron_han(
                reference_hand, melds, waits, inventory.left, markers, seat_wind, board.wind,
            )
        if compute_improvements:
            improvements = 0 if seat in board.reached else wait_improvements(
                reference_hand, reference_counts, melds, waits, dama_pts, shape, inventory,
                markers, seat_wind, board.wind,
            )
    else:
        han = known_han(view, held - (dora_value(reference, board.dora) if reference is not None else 0))
    candidate = reference if view.kind == "discard" else board.offer.tile
    target = _target(view, candidate)
    details = risk(view, inventory, target, candidate)
    early = details.pop("early")
    declaration = details.pop("declaration")
    source = declaration or early
    if view.kind == "call" and board.offer.turn <= 6 and not board.offer.after_acceptance and is_middle(
        BASE[board.offer.tile]
    ):
        source = board.offer
    anchors = {
        key: details.pop(key) for key in (
            "early_relation", "declaration_relation", "cross_earlier_index", "cross_declaration"
        )
    }
    kept_safe = folding = kept_unsafe = False
    if sole is not None and values:
        safe = board.genbutsu(sole)
        for tile, value in values.items():
            is_safe = bool(safe & (1 << BASE[tile]))
            if value == min_shanten:
                kept_safe |= is_safe
                kept_unsafe |= not is_safe
            else:
                folding |= is_safe
    option = "none"
    if sole is not None and min_shanten == 1 and folding:
        option = (
            "both" if kept_safe and kept_unsafe else "mawashi_only" if kept_safe else "push_only"
                if kept_unsafe else "none"
        )
    any_middle = any(t < 27 and t not in YAOC for t in (BASE[x] for x in legal))
    any_number = any(BASE[t] < 27 for t in legal)
    can_riichi = (bool(legal) and not any(m.kind != "ankan" for m in melds) and seat not in board.reached
                  and board.scores[seat] >= 1000 and own_draws > 0 and min_shanten == 0)

    output = {
        "game_variant": "4p_red3", "self_turn": turn,
        "turn_bucket": "early" if turn <= 6 else "middle" if turn <= 12 else "late",
        "draws_remaining": own_draws, "kyoku_round": board.round_code, "self_is_dealer": seat == board.dealer,
        "self_meld_count": n_melds, "self_shanten": min_shanten,
        "self_wait_count": uptake if min_shanten == 0 else 0, "self_ukeire_count": uptake,
        "self_min_han_estimate": han, "self_visible_dora_count": held, "score_rank": rank,
        "score_gap_to_nearest_rank": nearest, "num_riichi_opponents": len(reached),
        "riichi_opp_is_dealer": (
            target == board.dealer if view.kind == "call" and target in reached else sole == board.dealer
                if sole is not None else None
        ),
        "has_first_riichi_opponent": bool(
            board.reached and board.reached[0] != seat and seat not in board.reached
                and board.pending_reach != seat
        ),
        "must_discard_non_genbutsu_to_keep_tenpai": min_shanten == 0 and kept_unsafe and not kept_safe,
        "has_genbutsu_fold_option": min_shanten == 0 and folding, "one_shanten_options": option,
        "prior_open_calls_or_kans": board.calls,
        "has_yaochuu_and_middle_discards": first and any_middle and any(BASE[t] in YAOC for t in legal),
        "has_isolated_honor_and_number_discards": first and any_number and any(
            BASE[t] >= 27 and counts[BASE[t]] == 1 for t in legal
        ),
        "known_opponent_tsumogiri_count": sum(board.known_tsumogiri) - board.known_tsumogiri[seat],
        "target_discard_turn": source.turn if source is not None else None,
        "target_discard_is_middle": is_middle(BASE[source.tile]) if source is not None else None,
        "target_discard_is_tsumogiri": source.tsumogiri if source is not None else None,
        "target_is_riichi": (target in board.reached) if target is not None else None,
        "target_meld_count": len(board.melds[target]) if target is not None else None, **details,
        "self_riichi_wait_shape": shape if can_riichi else None,
        "opponent_open_meld_count": sum(
            m.kind != "ankan" for other in range(4) if other != seat for m in board.melds[other]
        ),
        "self_dama_ron_yaku_class": dama_class, "self_wait_improvement_count": improvements,
        "score_gap_to_rank_below": below,
    }
    context = {
        "public_scores": tuple(board.scores), "public_honba": board.honba, "public_kyotaku": board.pot,
        "public_dora_markers": bytes(markers), "public_draws_left": board.draws_left,
        "public_genbutsu_masks": tuple(board.genbutsu(s) for s in range(4)),
        "public_meld_counts": tuple(len(ms) for ms in board.melds),
        "public_open_meld_counts": tuple(sum(m.kind != "ankan" for m in ms) for ms in board.melds),
        "public_riichi_mask": bits(board.reached), "public_legal_discard_mask": bits(legal),
        "public_min_shanten_discard_mask": kept_mask, "public_ref_discard": reference,
        "public_ref_ukeire_mask": ref_mask, "public_ref_wait_shape_detail": shape_detail,
        "public_ref_min_dama_ron_points": dama_pts,
        "public_ref_nonred_ron_min_han": ref_min_han, "public_ref_nonred_ron_max_han": ref_max_han,
        "public_ref_nonred_ron_wait_kinds": ref_wait_kinds,
        "public_ref_wait_mask": waits if min_shanten == 0 else None,
        "public_self_hand": bytes(reference_hand if reference is None else sorted(view.hand)),
        "public_unseen_base_counts": bytes(inventory.left_base),
        "public_legal_discard_shanten": bytes(values[t] for t in sorted(values)),
        "public_target_seat": target, "public_target_event_idx": source.index if source is not None else None,
        "public_early_event_idx": early.index if early is not None else None,
        "public_declaration_event_idx": declaration.index if declaration is not None else None,
        **{f"public_{key}": value for key, value in anchors.items()},
    }
    return PublicResult(output, context, values, reference)
