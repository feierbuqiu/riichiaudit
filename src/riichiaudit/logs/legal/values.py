"""Shanten, tenpai discards and ron values of the decider's hand (``mahjong`` library)."""

from __future__ import annotations

from typing import Sequence

from riichiaudit.logs.legal.engine_check import token_ids_for_hand
from riichiaudit.logs.legal.rules import (
    Record,
    Snapshot,
    counts34,
    plain_token,
    seat_wind,
    shanten_of_counts,
    tok_type,
    visible_counts,
    waits_of_counts,
)


def shanten14(tokens: Sequence[str]) -> int:
    return shanten_of_counts(counts34(tokens))


def tenpai_discards(rec: Record, snap: Snapshot) -> list[dict]:
    """For a 14-tile decider hand: every discard (by tile type) that leaves a tenpai hand, with its waits and the unseen
    copies of each.  ``furiten`` is true when a wait is a type the decider has already discarded or is discarding."""
    seat = rec.decider
    tokens = [t.tok for t in snap.hands[seat]]
    if len(tokens) != 14:
        return []
    vis = visible_counts(snap, seat)
    own_types = {tok_type(p.tok) for p in snap.ponds[seat]}
    out = []
    seen: set[int] = set()
    for tok in tokens:
        t = tok_type(tok)
        if t in seen:
            continue
        seen.add(t)
        rest = list(tokens)
        rest.remove(tok)
        if shanten14(rest) != 0:
            continue
        waits = waits_of_counts(counts34(rest))
        unseen = {w: 4 - vis[w] for w in waits}
        out.append({"discard": tok, "discard_type": t, "waits": waits, "unseen": unseen,
                    "unseen_total": sum(unseen.values()), "furiten": bool(set(waits) & (own_types | {t}))})
    return out


_HV = None


def _hand_calc():
    global _HV
    if _HV is None:
        from mahjong.hand_calculating.hand import HandCalculator
        from mahjong.hand_calculating.hand_config import HandConfig, OptionalRules

        _HV = (HandCalculator(), HandConfig, OptionalRules)
    return _HV


def hand_value(
    tokens14: Sequence[str],
    win_token: str,
    indicators: Sequence[str],
    *,
    seat_wind_index: int,
    round_wind_index: int = 0,
    tsumo: bool = False,
    riichi: bool = False,
):
    """Han, fu and cost of a concealed winning hand (red fives count; no kiriage mangan)."""
    from mahjong.constants import EAST

    calc, HandConfig, OptionalRules = _hand_calc()
    ids = token_ids_for_hand(list(tokens14))
    win_index = max(i for i, t in enumerate(tokens14) if t == win_token)
    ind_ids = token_ids_for_hand(list(indicators)) if indicators else []
    cfg = HandConfig(
        is_tsumo=tsumo,
        is_riichi=riichi,
        player_wind=EAST + seat_wind_index,
        round_wind=EAST + round_wind_index,
        options=OptionalRules(has_open_tanyao=True, has_aka_dora=True),
    )
    return calc.estimate_hand_value(ids, ids[win_index], melds=None, dora_indicators=ind_ids, config=cfg)


def round_wind_index(rec: Record) -> int:
    return "ESWN".index(rec.meta["bakaze"])


def dama_values(rec: Record, snap: Snapshot, discard_tok: str) -> list[dict]:
    """Ron value of the decider's tenpai hand after ``discard_tok``, one entry per winning tile type (without
    riichi)."""
    seat = rec.decider
    rest = [t.tok for t in snap.hands[seat]]
    rest.remove(discard_tok)
    out = []
    for w in waits_of_counts(counts34(rest)):
        win_tok = plain_token(w)
        res = hand_value(rest + [win_tok], win_tok, list(snap.dora_indicators),
                         seat_wind_index=seat_wind(seat, rec.oya), round_wind_index=round_wind_index(rec))
        out.append({"wait": win_tok, "han": int(res.han) if res.han else 0, "fu": int(res.fu) if res.fu else 0,
                    "cost": int(res.cost["total"]) if res.cost else 0,
                    "yaku": [y.name for y in res.yaku] if res.yaku else []})
    return out
