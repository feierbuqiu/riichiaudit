"""The rule check of the exchange test.

The hand is replayed twice in the engine, with the same wall except that the two tiles drawn by the next player and
by the player across trade places.  The exchange is rejected when, in either order, a forced turn would let anybody
win, claim a discard or declare a quad (kan), when it could change the payment of nagashi mangan, when the observer
would have no choice, or when some discard of the observer's would get different responses.  Otherwise the concealed
hands, the remaining wall, the scores and the legal moves are the same in both versions.
"""

from __future__ import annotations

from riichienv.convert import tid_to_mjai

from riichiaudit.consistency.replay import Replay, action_name, build_wall
from riichiaudit.consistency.rewrite import exchange

FORCED = 3  # forced discards between the observer's turns


def terminal_or_honour(tile: str) -> bool:
    return len(tile) == 1 or tile[0] in "19"


def _shape(action):
    tile = None if action.tile is None else tid_to_mjai(action.tile)
    return action_name(action), tile, tuple(sorted(tid_to_mjai(t) for t in action.consume_tiles))


def _discards(events):
    """(player, tile, drawn?) of every discard; the very first one ignores the drawn flag, which some records write
    differently for the dealer."""
    out = [(e["actor"], e["pai"], e["tsumogiri"]) for e in events if e["type"] == "dahai"]
    return [(a, p, None if i == 0 else t) for i, (a, p, t) in enumerate(out)]


def check_exchange(events: list[dict], observer: int, seed_key: str = "exchange") -> dict:
    """``events``: a hand (kyoku) with all tiles visible, ending with the observer's draw after three forced discards.

    Returns ``reasons`` (empty when the exchange is allowed), ``options`` (what a player could have done before the
    observer's turn instead of the forced discards: 0 for the recorded version or 1 for the exchanged one, the seat, the
    action) and, when the exchange is allowed, ``ron`` (discard -> the opponents, 1 next, 2 across, 3 previous, who
    would win on it) and ``legal`` (what the observer may do).
    """
    start = len(events) - 1 - 2 * FORCED  # the next player's draw
    wall, n_live = build_wall(events, seed_key)
    first = 52 + n_live - 1 - FORCED
    tiles = [events[start + 2 * j]["pai"] for j in range(FORCED)]
    players = [events[start + 2 * j]["actor"] for j in range(FORCED)]
    if any(tid_to_mjai(wall[first + j]) != t for j, t in enumerate(tiles)):
        raise ValueError("the forced draws are not where the wall puts them")
    reasons = set()
    if terminal_or_honour(tiles[0]) != terminal_or_honour(tiles[1]):
        for s in players[:2]:
            if not any(e["type"] == "dahai" and e["actor"] == s and not terminal_or_honour(e["pai"])
                       for e in events[:start]):
                reasons.add("possible_nagashi_change")
    reference = responses_before = None
    legal = None
    options = []
    for version, (order, path) in enumerate((((0, 1, 2), events), ((1, 0, 2), exchange(events)))):
        deal = list(wall)
        deal[first:first + FORCED] = [wall[first + i] for i in order]
        replay = Replay(path, deal)
        replay.advance(start)
        env = replay.env
        for j, player in enumerate(players):
            drawn = tiles[order[j]]
            if list(replay.obs) != [player] or tid_to_mjai(env.drawn_tile) != drawn:
                raise ValueError("unexpected turn in the forced turn rotation")
            actions = replay.obs[player].legal_actions()
            options += [(version, player, action_name(a)) for a in actions
                        if action_name(a) != "DISCARD" or a.tile != env.drawn_tile]
            replay.step({player: next(a for a in actions if action_name(a) == "DISCARD" and a.tile == env.drawn_tile)})
            while "WaitResponse" in str(env.phase):
                passes = {}
                for seat, obs in replay.obs.items():
                    for a in obs.legal_actions():
                        if action_name(a) == "PASS":
                            passes[seat] = a
                        else:
                            options.append((version, seat, action_name(a)))
                replay.step(passes)
        if list(replay.obs) != [observer] or tid_to_mjai(env.drawn_tile) != events[-1]["pai"]:
            raise ValueError("the observer does not draw next")
        if _discards(env.mjai_log) != _discards(path):
            raise ValueError("the replayed discards differ from the log")
        current = replay.obs[observer].legal_actions()
        state = (tuple(tuple(sorted(h)) for h in env.hands), tuple(env.wall), tuple(env.scores()), int(env.drawn_tile),
                 tuple(sorted(map(_shape, current))),
                 tuple(e["dora_marker"] for e in env.mjai_log if "dora_marker" in e),
                 tuple(e["actor"] for e in env.mjai_log if e["type"] == "reach_accepted"))
        if reference is None:
            reference = state
            if len(set(map(_shape, current))) < 2:
                reasons.add("no_choice")
            riichi = next((a for a in current if action_name(a) == "RIICHI"), None)
            after = [] if riichi is None else env.clone().step({observer: riichi})[observer].legal_actions()
            legal = {"discard": [tid_to_mjai(a.tile) for a in current if action_name(a) == "DISCARD"],
                     "riichi": riichi is not None,
                     "after_riichi": [tid_to_mjai(a.tile) for a in after if action_name(a) == "DISCARD"]}
        elif reference != state:
            raise ValueError("the exchange changes the state of the game")
        reasons.update(action for _, _, action in options)
        if reasons:
            continue
        responses = {}
        for a in current:
            if action_name(a) != "DISCARD":
                continue
            branch = env.clone()
            view = branch.step({observer: a})
            claims = []
            if "WaitResponse" in str(branch.phase):
                for seat, obs in view.items():
                    claims += [((seat - observer) % 4, _shape(x)) for x in obs.legal_actions()
                               if action_name(x) != "PASS"]
            responses[tid_to_mjai(a.tile)] = sorted(claims)
        if responses_before is None:
            responses_before = responses
        elif responses != responses_before:
            reasons.add("next_response_mismatch")
    if reasons:
        return {"reasons": sorted(reasons), "options": options}
    ron = {tile: sorted({who for who, shape in claims if shape[0] == "RON"}) for tile,
           claims in responses_before.items()}
    return {"reasons": [], "options": options, "ron": ron, "legal": legal}
