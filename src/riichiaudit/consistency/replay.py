"""Replay one hand (kyoku) of an mjai log in the RiichiEnv engine, up to a chosen event.

The wall is laid out from the log itself: starting hands, live draws, rinshan draws and dora indicators at their places,
and every tile the log never shows filled in at random (their order does not change anything before the end of the
hand that is shown).  Needs ``riichienv`` (``pip install -e ".[logs]"``).
"""

from __future__ import annotations

import hashlib
from collections import Counter

import numpy as np
from riichienv import ActionType, GameRule, RiichiEnv
from riichienv.convert import tid_to_mjai

from riichiaudit.consistency.rewrite import KINDS

WIND = {"E": 0, "S": 1, "W": 2, "N": 3}
RED = (4, 13, 22)
KANS = ("daiminkan", "ankan", "kakan")
CALLS = ("chi", "pon", "daiminkan")


class ReplayMismatch(Exception):
    """The log and the engine disagree."""


def action_name(action) -> str:
    return str(action.action_type).split(".")[-1]


def deck() -> list[str]:
    out = []
    for k, kind in enumerate(KINDS):
        out += [kind + "r"] + [kind] * 3 if k in RED else [kind] * 4
    return out


def physical_ids(tiles: list[str]) -> list[int]:
    """Tile names -> the 136 physical ids (red fives are 16, 52, 88)."""
    pools = {}
    for k, kind in enumerate(KINDS):
        first = 4 * k
        if k in RED:
            pools[kind + "r"] = [first]
            pools[kind] = [first + 1, first + 2, first + 3]
        else:
            pools[kind] = [first + i for i in range(4)]
    out = []
    for name in tiles:
        pool = pools.get(name)
        if not pool:
            raise ReplayMismatch("more copies of " + name + " than there are")
        out.append(pool.pop(0))
    return out


def build_wall(events: list[dict], seed_key: str) -> tuple[list[int], int]:
    """(136 physical ids in dealing order, number of live draws in the log)."""
    start = events[0]
    hands = [list(h) for h in start["tehais"]]
    live, rinshan, kan_dora, ura = [], [], [], []
    after_kan = False
    for e in events[1:]:
        t = e["type"]
        if t in KANS:
            after_kan = True
        elif t == "tsumo":
            (rinshan if after_kan else live).append(e["pai"])
            after_kan = False
        elif t == "dora":
            kan_dora.append(e["dora_marker"])
        elif t == "hora" and not ura and e.get("ura_markers"):
            ura = list(e["ura_markers"])
    if len(rinshan) > 4 or len(kan_dora) > 4 or len(live) > 70:
        raise ReplayMismatch("impossible number of draws or indicators")
    dead = [None] * 14
    for i, tile in enumerate(rinshan):
        dead[i] = tile
    dead[4] = start["dora_marker"]
    for j, tile in enumerate(kan_dora):
        dead[6 + 2 * j] = tile
    for j, tile in enumerate(ura[:5]):
        dead[5 + 2 * j] = tile
    pool = Counter(deck())
    pool.subtract(Counter(t for h in hands for t in h) + Counter(live) + Counter(t for t in dead if t is not None))
    if any(v < 0 for v in pool.values()):
        raise ReplayMismatch("a fifth copy of a tile")
    unseen = sorted(t for t, c in pool.items() for _ in range(c))
    seed = int.from_bytes(hashlib.blake2b(seed_key.encode(), digest_size=8).digest(), "little")
    order = np.random.default_rng(np.random.SeedSequence([20261216, seed])).permutation(len(unseen))
    unseen = [unseen[i] for i in order]
    rest = iter(unseen[70 - len(live):])
    wall = [None] * 136
    dealer = int(start["oya"])
    for r in range(3):
        for k in range(4):
            seat = (dealer + k) % 4
            for j in range(4):
                wall[16 * r + 4 * k + j] = hands[seat][4 * r + j]
    for k in range(4):
        wall[48 + k] = hands[(dealer + k) % 4][12]
    for i, tile in enumerate(list(live) + unseen[:70 - len(live)]):
        wall[52 + i] = tile
    for i, tile in enumerate(t if t is not None else next(rest) for t in dead):
        wall[135 - i] = tile
    ids = physical_ids(wall)
    if sorted(ids) != list(range(136)):
        raise ReplayMismatch("the wall is not a full set")
    return ids, len(live)


def _pick_discard(obs, tile: str, tsumogiri: bool, drawn):
    options = [a for a in obs.legal_actions() if a.action_type == ActionType.DISCARD and tid_to_mjai(a.tile) == tile]
    if not options:
        return None
    if drawn is not None:
        for a in options:
            if (int(a.tile) == int(drawn)) == tsumogiri:
                return a
    return options[0]


def _pass(obs):
    return next((a for a in obs.legal_actions() if a.action_type == ActionType.PASS), None)


class Replay:
    """``events``: a hand from ``start_kyoku`` with every hand visible; ``wall``: from ``build_wall``."""

    def __init__(self, events: list[dict], wall: list[int]):
        start = events[0]
        self.env = RiichiEnv(game_mode="4p-red-half", seed=1, rule=GameRule.default_mjsoul())
        self.obs = self.env.reset(oya=int(start["oya"]), wall=wall, round_wind=WIND[start["bakaze"]],
                                  scores=[int(x) for x in start["scores"]], honba=int(start["honba"]),
                                  kyotaku=int(start["kyotaku"]))
        self.body = []
        for e in events[1:]:
            if e["type"] in ("hora", "ryukyoku", "end_kyoku"):
                break
            self.body.append(e)
        self.done = 0

    def step(self, actions: dict):
        self.obs = self.env.step(actions)

    def _resolve_calls(self):
        """After a discard (or extended quad), follow the log: the logged claim, or everybody passes."""
        for _ in range(8):
            if "WaitResponse" not in str(self.env.phase):
                return
            j = self.done
            while j < len(self.body) and self.body[j]["type"] in ("reach_accepted", "dora"):
                j += 1
            following = self.body[j] if j < len(self.body) else None
            if following is not None and following["type"] in CALLS:
                caller = int(following["actor"])
                call = self.obs[caller].select_action_from_mjai(
                    {k: v for k, v in following.items() if k != "tsumogiri"}) if caller in self.obs else None
                if call is None:
                    raise ReplayMismatch("the engine does not allow a logged claim")
                actions = {caller: call}
                for seat, obs in self.obs.items():
                    if seat != caller and _pass(obs) is not None:
                        actions[seat] = _pass(obs)
                self.step(actions)
                self.done = j + 1
            else:
                actions = {seat: _pass(obs) for seat, obs in self.obs.items() if _pass(obs) is not None}
                if not actions:
                    return
                self.step(actions)
        raise ReplayMismatch("the engine keeps waiting for responses")

    def advance(self, stop: int):
        """Play the first ``stop`` events after ``start_kyoku``."""
        env = self.env
        while self.done < stop:
            e = self.body[self.done]
            kind = e["type"]
            if kind in ("reach_accepted", "dora"):
                self.done += 1
                continue
            actor = int(e["actor"])
            if kind == "tsumo":
                if (int(env.current_player) != actor or "WaitAct" not in str(env.phase) or env.drawn_tile is None
                        or tid_to_mjai(env.drawn_tile) != e["pai"]):
                    raise ReplayMismatch("the engine draws another tile")
                self.done += 1
                continue
            if actor not in self.obs:
                raise ReplayMismatch("the player cannot act")
            if kind == "dahai":
                action = _pick_discard(self.obs[actor], e["pai"], bool(e.get("tsumogiri", False)), env.drawn_tile)
            else:
                action = self.obs[actor].select_action_from_mjai({k: v for k, v in e.items() if k != "tsumogiri"})
            if action is None:
                raise ReplayMismatch("an action of the log is not legal in the engine")
            self.step({actor: action})
            self.done += 1
            if kind in ("dahai", "kakan", "ankan"):
                self._resolve_calls()
