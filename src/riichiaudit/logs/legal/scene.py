"""Where baseline positions come from: RiichiEnv self-play.

``selfplay_decision_records`` plays hands in RiichiEnv with a seeded, mildly biased random policy and yields full
``Record`` objects at decision points.  Everything is deterministic given the seeds; no AI engine is used."""

from __future__ import annotations

import random
from collections import Counter
from typing import Iterator, Sequence

from riichiaudit.logs.legal.rules import (
    DEAD_WALL_SIZE,
    Record,
    deck_tokens,
    tok_type,
)

# --------------------------------------------------------------------------------------
# RiichiEnv self-play -> Record
# --------------------------------------------------------------------------------------

_KEEP_FIELDS = {
    "tsumo": ("actor", "pai"),
    "dahai": ("actor", "pai", "tsumogiri"),
    "reach": ("actor",),
    "reach_accepted": ("actor",),
    "chi": ("actor", "target", "pai", "consumed"),
    "pon": ("actor", "target", "pai", "consumed"),
    "daiminkan": ("actor", "target", "pai", "consumed"),
    "ankan": ("actor", "consumed"),
    "kakan": ("actor", "pai", "consumed"),
    "dora": ("dora_marker",),
}


def _clean_event(ev: dict) -> dict:
    keep = _KEEP_FIELDS[ev["type"]]
    return {k: ev[k] for k in ("type",) + tuple(keep) if k in ev}


def _env_initial_layout(env) -> tuple[list[list[str]], list[str], list[str]]:
    """God-view layout of a freshly reset RiichiEnv (the dealer already holds its first draw)."""
    from riichienv.convert import tid_to_mjai

    oya = int(env.oya)
    drawn = int(env.drawn_tile)
    hands = []
    for seat in range(4):
        ids = list(env.hands[seat])
        if seat == oya:
            ids.remove(drawn)
        hands.append([tid_to_mjai(t) for t in ids])
    wall = list(env.wall)
    dead = [tid_to_mjai(t) for t in wall[:DEAD_WALL_SIZE]]
    live = [tid_to_mjai(drawn)] + [tid_to_mjai(t) for t in reversed(wall[DEAD_WALL_SIZE:])]
    return hands, live, dead


def _meta_from_env(env) -> dict:
    wind = "ESW"[int(env.round_wind)] if int(env.round_wind) < 3 else "N"
    return {
        "bakaze": wind,
        "kyoku": int(env.kyoku_idx) + 1,
        "honba": int(env.honba),
        "kyotaku": int(env.riichi_sticks),
        "oya": int(env.oya),
        "scores": [int(s) for s in env.scores()],
        "rule": "tenhou_4p_red3",
    }


def selfplay_decision_records(
    seed: int,
    *,
    max_records: int = 8,
    rng_seed: int | None = None,
    riichi_prob: float = 0.85,
    call_prob: float = 0.2,
    greedy_prob: float = 0.85,
    max_steps: int = 260,
    want_kinds: Sequence[str] = ("discard", "call_response"),
    min_events: int = 8,
    yield_prob: float = 0.04,
    yield_prob_vs_riichi: float = 0.6,
    oya: int = 0,
) -> Iterator[Record]:
    """Yield god-view records at randomly chosen decision points of one self-play hand.

    The seeded policy takes the shanten-minimising discard with probability ``greedy_prob`` (random
    tie-break), declares riichi with probability ``riichi_prob`` when legal and claims chi/pon with
    probability ``call_prob``.  Decision points are sampled with ``yield_prob`` (``yield_prob_vs_riichi``
    while somebody else is in riichi).  Hands containing a kan are abandoned: the converter does not mirror
    the replenishment of the dead wall (the validator itself understands kan records).
    """
    from riichienv import ActionType, GameRule, RiichiEnv
    from riichienv.convert import tid_to_mjai

    from riichiaudit.logs.legal.rules import counts34, shanten_of_counts

    rng = random.Random(seed if rng_seed is None else rng_seed)
    env = RiichiEnv(game_mode="4p-red-half", seed=seed, rule=GameRule.default_tenhou())
    obs = env.reset(oya=oya)
    hands, live, dead = _env_initial_layout(env)
    meta = _meta_from_env(env)
    log_cursor = len(env.mjai_log)
    pending_events: list[dict] = [{"type": "tsumo", "actor": int(env.oya), "pai": live[0]}]
    produced = 0
    steps = 0

    def snapshot(kind: str, seat: int) -> Record:
        return Record(
            meta=dict(meta),
            init_hands=[list(h) for h in hands],
            live_wall=list(live),
            dead_wall=list(dead),
            events=[dict(e) for e in pending_events],
            decision={"seat": seat, "kind": kind},
        )

    def greedy_discard(o, legal):
        discards = [a for a in legal if a.action_type == ActionType.DISCARD]
        if not discards:
            return None
        hand = [tid_to_mjai(int(t)) for t in o.hand]
        best, best_key = [], None
        for a in discards:
            tok = tid_to_mjai(int(a.tile))
            rest = list(hand)
            rest.remove(tok)
            try:
                sh = shanten_of_counts(counts34(rest))
            except ValueError:
                sh = 9
            honor_first = 0 if tok_type(tok) >= 27 else 1
            key = (sh, honor_first)
            if best_key is None or key < best_key:
                best, best_key = [a], key
            elif key == best_key:
                best.append(a)
        return rng.choice(best)

    while not env.done() and steps < max_steps and produced < max_records:
        acts = {}
        anyone_in_riichi = any(env.riichi_declared)
        for pid, o in obs.items():
            legal = o.legal_actions()
            if not legal:
                continue
            kinds = {a.action_type for a in legal}
            if len(pending_events) >= min_events:
                p_now = yield_prob_vs_riichi if (
                    anyone_in_riichi and not env.riichi_declared[pid]
                ) else yield_prob
                if "discard" in want_kinds and str(env.phase).endswith(
                    "WaitAct"
                ) and pid == env.current_player:
                    if rng.random() < p_now:
                        yield snapshot("discard", pid)
                        produced += 1
                if "call_response" in want_kinds and str(env.phase).endswith("WaitResponse") and kinds & {
                    ActionType.CHI, ActionType.PON
                }:
                    if rng.random() < p_now:
                        yield snapshot("call_response", pid)
                        produced += 1
            pick = None
            riichi = [a for a in legal if a.action_type == ActionType.RIICHI]
            if riichi and rng.random() < riichi_prob:
                pick = rng.choice(riichi)
            calls = [a for a in legal if a.action_type in (ActionType.CHI, ActionType.PON)]
            if pick is None and calls and rng.random() < call_prob:
                pick = rng.choice(calls)
            if pick is None and rng.random() < greedy_prob:
                pick = greedy_discard(o, legal)
            if pick is None:
                non_kan = [
                    a for a in legal if a.action_type not in (
                        ActionType.ANKAN, ActionType.KAKAN, ActionType.DAIMINKAN
                    )
                ]
                pick = rng.choice(non_kan or legal)
            acts[pid] = pick
        if not acts:
            break
        obs = env.step(acts)
        steps += 1
        for ev in env.mjai_log[log_cursor:]:
            if ev["type"] in _KEEP_FIELDS:
                pending_events.append(_clean_event(ev))
            elif ev["type"] in ("hora", "ryukyoku", "end_kyoku", "end_game"):
                return
        log_cursor = len(env.mjai_log)
        if any(e["type"] in ("ankan", "kakan", "daiminkan") for e in pending_events):
            return


# --------------------------------------------------------------------------------------
# helpers shared with the scene builder
# --------------------------------------------------------------------------------------


def unseen_pool(used: Sequence[str]) -> Counter:
    """Deck minus ``used``; raises if some token is over-used."""
    pool = Counter(deck_tokens())
    for token in used:
        pool[token] -= 1
        if pool[token] < 0:
            raise ValueError(f"tile {token} is used more often than the 136-tile deck allows")
    return pool
