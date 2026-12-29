"""Abstract reconstruction: a legal full history synthesised backwards from the table at the decision point.

``build_scene`` takes a compact description of the table (the decider's hand, every seat's discards in order, the riichi
hands, the dora indicator, points, dealer) and invents the rest: deals, draw order, the undrawn wall and the dead wall.
The description is written by hand or by a generator, and the result is checked (replay, ``mahjong`` library,
RiichiEnv) before it is returned.  Histories without claims only."""

from __future__ import annotations

import random
from typing import Sequence

from riichiaudit.logs.legal.rules import (
    DEAD_WALL_SIZE,
    LIVE_WALL_SIZE,
    Record,
    counts34,
    dora_type_of_indicator,
    parse_tiles,
    tok_type,
    waits_of_counts,
)
from riichiaudit.logs.legal.scene import unseen_pool


def parse_pond(text: str) -> list[tuple[str | None, bool]]:
    """``"1z* 9s 0p* ?"`` -> ``[("E", True), ("9s", False), ("5pr", True), (None, False)]``.

    ``*`` marks a tsumogiri discard; ``?`` is a filler discard chosen at random by ``build_scene``.
    """
    items: list[tuple[str | None, bool]] = []
    for piece in text.split():
        tsumogiri = piece.endswith("*")
        if piece.rstrip("*") == "?":
            items.append((None, tsumogiri))
            continue
        tokens = parse_tiles(piece.rstrip("*"))
        if len(tokens) != 1:
            raise ValueError(f"pond item {piece!r} must hold exactly one tile")
        items.append((tokens[0], tsumogiri))
    return items


def _fill_placeholders(
    ponds: dict[int, list[tuple[str | None, bool]]],
    pool_tokens: list[str],
    avoid_types: set[int],
    rng: random.Random,
) -> tuple[dict[int, list[tuple[str, bool]]], list[str]]:
    """Replace every ``?`` discard by an unseen non-red tile whose type is not in ``avoid_types``."""
    remaining = list(pool_tokens)
    out: dict[int, list[tuple[str, bool]]] = {}
    for seat in range(4):
        row: list[tuple[str, bool]] = []
        for tok, tsumogiri in ponds[seat]:
            if tok is None:
                options = [
                    i for i,
                    t in enumerate(remaining) if tok_type(t) not in avoid_types and not t.endswith("r")
                ]
                if not options:
                    raise ValueError("no unseen tile left for a filler discard")
                tok = remaining.pop(rng.choice(options))
            row.append((tok, tsumogiri))
        out[seat] = row
    return out, remaining


def _remove_one(tokens: list[str], token: str) -> list[str]:
    out = list(tokens)
    out.remove(token)
    return out


def _synth_seat(
    h13: Sequence[str], discards: Sequence[tuple[str, bool]], rng: random.Random
) -> tuple[list[str], list[str]]:
    """Initial 13 tiles and draw sequence of a seat that ends with ``h13`` after making ``discards`` (no claims)."""
    tedashi = [tok for tok, tsumogiri in discards if not tsumogiri]
    if len(tedashi) > 13:
        raise ValueError("more than 13 hand discards cannot be explained without claims")
    pool = list(h13)
    rng.shuffle(pool)
    keep = 13 - len(tedashi)
    initial = tedashi + pool[:keep]
    leftover = pool[keep:]
    rng.shuffle(initial)
    draws: list[str] = []
    i = 0
    for tok, tsumogiri in discards:
        if tsumogiri:
            draws.append(tok)
        else:
            draws.append(leftover[i])
            i += 1
    return initial, draws


def build_scene(spec: dict, *, engines: Sequence[str] = ("library", "riichienv")) -> Record:
    """Synthesise a legal god-view record from a compact table description (no claims before the decision).

    ``spec`` keys: ``round`` (bakaze, kyoku, oya, honba, kyotaku), ``scores`` (start of the hand), ``dora`` (one
    indicator, Tenhou notation), ``decider``, ``kind`` (``discard`` or ``call_response``), ``hands`` (seat -> Tenhou
    notation; the decider's 14 tiles for a discard decision, its 13 tiles for a response to a claim chance; riichi
    seats need their tenpai 13 tiles; other seats are filled with random unseen tiles), ``draw`` (the decider's last
    drawn tile), ``ponds`` (seat -> ``"1z* 9s ..."`` in discard order, ``*`` = tsumogiri), ``riichi`` (seat -> pond
    index of the declaration), ``offered_by`` (claim decisions: the seat of the last discard) and ``seed``.
    """
    from riichiaudit.logs.legal.counterfactual import check_state

    rng = random.Random(spec.get("seed", 0))
    rd = spec["round"]
    oya = int(rd.get("oya", (int(rd["kyoku"]) - 1) % 4))
    decider = int(spec["decider"])
    kind = spec.get("kind", "discard")
    ponds_raw = {s: parse_pond(spec.get("ponds", {}).get(s, "")) for s in range(4)}
    ponds = ponds_raw
    riichi = {int(k): int(v) for k, v in spec.get("riichi", {}).items()}
    hands = {
        int(k): parse_tiles(v) if isinstance(v, str) else list(v) for k, v in spec.get("hands", {}).items()
    }
    indicator = parse_tiles(spec["dora"])
    if len(indicator) != 1:
        raise ValueError("exactly one dora indicator is supported")
    order = [(oya + i) % 4 for i in range(4)]
    counts = {s: len(ponds_raw[s]) for s in range(4)}
    offered_by = None
    if kind == "discard":
        n_dec = counts[decider]
        want = {s: (n_dec + 1 if order.index(s) < order.index(decider) else n_dec) for s in range(4)}
        draw = parse_tiles(spec["draw"])
        if len(draw) != 1:
            raise ValueError("draw must be one tile")
        draw_tok = draw[0]
        if decider not in hands or len(hands[decider]) != 14 or draw_tok not in hands[decider]:
            raise ValueError("a discard decision needs the decider's 14-tile hand containing the drawn tile")
    elif kind == "call_response":
        offered_by = int(spec["offered_by"])
        r = counts[offered_by]
        want = {s: (r if order.index(s) <= order.index(offered_by) else r - 1) for s in range(4)}
        draw_tok = None
        if decider not in hands or len(hands[decider]) != 13:
            raise ValueError("a claim decision needs the decider's 13-tile hand")
    else:
        raise ValueError(f"unknown kind {kind!r}")
    if counts != want:
        raise ValueError(
            f"discard counts {counts} do not fit a history without claims (expected {want}) for oya {oya}, "
            f"decider {decider}"
        )
    for seat, idx in riichi.items():
        if any(not tsumogiri for _, tsumogiri in ponds[seat][idx + 1 :]):
            raise ValueError(f"seat {seat} discards by hand after its riichi declaration")

    known: list[str] = []
    for s in range(4):
        known.extend(tok for tok, _ in ponds_raw[s] if tok is not None)
    for hand in hands.values():
        known.extend(hand)
    known.extend(indicator)
    pool = unseen_pool(known)
    expanded = [tok for tok, c in pool.items() for _ in range(c)]
    rng.shuffle(expanded)
    # filler discards keep clear of the types the scene is about: the decider's tiles, the dora types and every
    # winning tile of a riichi seat that was given explicitly
    avoid: set[int] = set(tok_type(t) for t in parse_tiles(spec.get("avoid", "")))
    if decider in hands:
        avoid.update(tok_type(t) for t in hands[decider])
    avoid.add(tok_type(indicator[0]))
    avoid.add(dora_type_of_indicator(indicator[0]))
    for seat in riichi:
        if seat in hands and len(hands[seat]) == 13:
            avoid.update(waits_of_counts(counts34(hands[seat])))
    ponds, expanded = _fill_placeholders(ponds_raw, expanded, avoid, rng)

    def take(n: int) -> list[str]:
        nonlocal expanded
        out, expanded = expanded[:n], expanded[n:]
        return out

    h13: dict[int, list[str]] = {}
    for s in range(4):
        if s == decider and kind == "discard":
            h13[s] = _remove_one(hands[s], draw_tok)
        elif s in hands:
            if len(hands[s]) != 13:
                raise ValueError(f"seat {s}: specified concealed hand must have 13 tiles")
            h13[s] = list(hands[s])
        else:
            h13[s] = take(13)
    init: dict[int, list[str]] = {}
    draws: dict[int, list[str]] = {}
    for s in range(4):
        init[s], draws[s] = _synth_seat(h13[s], ponds[s], rng)

    events: list[dict] = []
    prefix: list[str] = []
    max_round = max(counts.values()) + 1
    done = False
    for r in range(1, max_round + 1):
        for seat in order:
            if r <= counts[seat]:
                tok, tsumogiri = ponds[seat][r - 1]
                drew = draws[seat][r - 1]
                events.append({"type": "tsumo", "actor": seat, "pai": drew})
                prefix.append(drew)
                declared = riichi.get(seat) == r - 1
                if declared:
                    events.append({"type": "reach", "actor": seat})
                events.append({"type": "dahai", "actor": seat, "pai": tok, "tsumogiri": bool(tsumogiri)})
                last_is_offer = kind == "call_response" and seat == offered_by and r == counts[seat]
                if declared and not last_is_offer:
                    events.append({"type": "reach_accepted", "actor": seat})
                if last_is_offer:
                    done = True
                    break
            elif kind == "discard" and seat == decider and r == counts[seat] + 1:
                events.append({"type": "tsumo", "actor": seat, "pai": draw_tok})
                prefix.append(draw_tok)
                done = True
                break
        if done:
            break
    if not done:
        raise ValueError("the table description does not reach the decision point")
    dead = take(4) + [indicator[0]]
    while len(dead) < DEAD_WALL_SIZE:
        dead.append(take(1)[0])
    live = prefix + take(LIVE_WALL_SIZE - len(prefix))
    if expanded:
        raise ValueError(
            f"{len(expanded)} tiles left over: the table description does not account for the whole deck"
        )
    meta = {
        "bakaze": rd.get("bakaze", "E"),
        "kyoku": int(rd["kyoku"]),
        "honba": int(rd.get("honba", 0)),
        "kyotaku": int(rd.get("kyotaku", 0)),
        "oya": oya,
        "scores": [int(x) for x in spec.get("scores", [25000] * 4)],
        "rule": "tenhou_4p_red3",
    }
    rec = Record(
        meta=meta,
        init_hands=[init[s] for s in range(4)],
        live_wall=live,
        dead_wall=dead,
        events=events,
        decision={"seat": decider, "kind": kind},
    )
    violations = check_state(rec, engines=tuple(engines), require_no_win=True)
    if violations:
        raise ValueError("scene is not legal: " + "; ".join(str(v) for v in violations[:4]))
    return rec
