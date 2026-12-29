"""Games made by self-play in the engine, for the tests that need complete logs (no game records)."""

import random

from riichienv import ActionType, RiichiEnv

from riichiaudit.logs.corpus import evcore

CALLS = (ActionType.CHI, ActionType.PON, ActionType.DAIMINKAN, ActionType.ANKAN, ActionType.KAKAN)


def shanten_after(env, seat, tile):
    counts = [0] * 34
    for t in env.hands[seat]:
        counts[t // 4] += 1
    counts[tile // 4] -= 1
    return evcore.shape_and_waits(bytes(counts), len(env.melds[seat]))[0]


def play(seed: int, claims: float = 0.25) -> list[dict]:
    """A half game by players who mostly reduce shanten, riichi when they can and claim or declare a quad in the given
    share of their chances."""
    env = RiichiEnv(game_mode="4p-red-half", seed=seed)
    obs = env.reset()
    rng = random.Random(seed)
    while not env.done():
        actions = {}
        for seat, o in obs.items():
            legal = o.legal_actions()
            by = {}
            for a in legal:
                by.setdefault(a.action_type, []).append(a)
            win = by.get(ActionType.RON, []) + by.get(ActionType.TSUMO, [])
            calls = [a for t in CALLS for a in by.get(t, [])]
            if win and rng.random() < 0.7:
                actions[seat] = win[0]
            elif ActionType.RIICHI in by:
                actions[seat] = by[ActionType.RIICHI][0]
            elif calls and rng.random() < claims:
                actions[seat] = rng.choice(calls)
            elif ActionType.DISCARD in by:
                scored = [(shanten_after(env, seat, a.tile), rng.random(), i) for i,
                          a in enumerate(by[ActionType.DISCARD])]
                actions[seat] = by[ActionType.DISCARD][min(scored)[2]]
            else:
                actions[seat] = by.get(ActionType.PASS, legal)[0]
        obs = env.step(actions)
    return [dict(e) for e in env.mjai_log]
