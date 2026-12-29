"""Rule-engine check of full records (constraint 5).

Two independent engines on top of the pure-Python replay in ``rules``:

* the ``mahjong`` library re-evaluates every riichi hand and the decider's hand, and RiichiEnv's own shanten
  calculator is compared with it;
* RiichiEnv replays the whole history: the deal and the wall of the record are loaded into a fresh ``RiichiEnv`` and
  every recorded event is fed back as an action.  Each action must be legal there at that moment, every draw must be the
  tile the record says, and at the end the decider must be the player who has to act."""

from __future__ import annotations

from typing import Sequence

from riichiaudit.logs.legal.rules import (
    Record,
    Snapshot,
    TOKEN_TYPE,
    Violation,
    counts34,
    format_tiles,
    shanten_of_counts,
    tok_type,
)

ENGINE_CODE = "ENGINE"


def _v(code: str, message: str, event: int | None = None) -> Violation:
    return Violation(code, 5, message, event)


# --------------------------------------------------------------------------------------
# mahjong library + RiichiEnv shanten cross-check
# --------------------------------------------------------------------------------------


def token_ids_for_hand(tokens: Sequence[str]) -> list[int]:
    """136-id list for a *set of distinct physical tiles* (used only to call RiichiEnv's shanten)."""
    used: dict[int, int] = {}
    ids: list[int] = []
    for token in tokens:
        type_index = tok_type(token)
        red = token.endswith("r")
        if red:
            ids.append(4 * type_index)
            continue
        start = 1 if type_index in (4, 13, 22) else 0
        k = used.get(type_index, 0)
        used[type_index] = k + 1
        ids.append(4 * type_index + start + k)
    return ids


def library_checks(
    rec: Record, snap: Snapshot, *, require_no_win: bool = True, cross_check: bool = True
) -> list[Violation]:
    out: list[Violation] = []
    for seat in range(4):
        if not snap.riichi_declared[seat]:
            continue
        concealed = [t.tok for t in snap.hands[seat]]
        if seat == snap.turn and snap.phase == "discard" and snap.drawn[seat] is not None:
            continue  # the riichi seat draws a tile of its own; tenpai was verified at the declaration
        shanten = shanten_of_counts(counts34(concealed))
        if shanten != 0:
            out.append(
                _v(
                    "ENGINE_RIICHI_HAND",
                    f"seat {seat} is in riichi but its concealed hand {format_tiles(concealed)} has shanten {shanten}"
                )
            )
    decider = int(rec.decision["seat"])
    tokens = [t.tok for t in snap.hands[decider]]
    shanten = shanten_of_counts(counts34(tokens))
    if require_no_win and shanten == -1:
        out.append(
            _v("ENGINE_DECIDER_ALREADY_WON", f"the decider's hand {format_tiles(tokens)} is already complete")
        )
    if cross_check:
        out.extend(_riichienv_shanten_cross(rec, snap))
    return out


def _riichienv_shanten_cross(rec: Record, snap: Snapshot) -> list[Violation]:
    try:
        from riichienv import calculate_shanten
    except Exception:  # pragma: no cover - RiichiEnv missing: layer is optional
        return []
    out: list[Violation] = []
    seats = [int(rec.decision["seat"])] + [s for s in range(4) if snap.riichi_declared[s]]
    for seat in dict.fromkeys(seats):
        if snap.melds[seat]:
            continue  # RiichiEnv's calculate_shanten takes a concealed hand only
        tokens = [t.tok for t in snap.hands[seat]]
        if len(tokens) not in (13, 14):
            continue
        ours = shanten_of_counts(counts34(tokens))
        theirs = int(calculate_shanten(token_ids_for_hand(tokens)))
        if ours != theirs:
            out.append(
                _v(
                    "ENGINE_SHANTEN_DISAGREE",
                    f"seat {seat}: mahjong library shanten {ours}, RiichiEnv shanten {theirs} for "
                    f"{format_tiles(tokens)}"
                )
            )
    return out


# --------------------------------------------------------------------------------------
# RiichiEnv replay
# --------------------------------------------------------------------------------------


def assign_ids(rec: Record) -> tuple[list[list[int]], list[int], list[int]]:
    """Give every token of the layout a concrete 136-id (red fives get 16 / 52 / 88)."""
    next_plain: dict[int, int] = {}
    red_used: set[int] = set()

    def new_id(token: str) -> int:
        type_index = TOKEN_TYPE[token]
        if token.endswith("r"):
            red_used.add(type_index)
            return 4 * type_index
        start = 1 if type_index in (4, 13, 22) else 0
        k = next_plain.get(type_index, 0)
        next_plain[type_index] = k + 1
        return 4 * type_index + start + k

    hands = [[new_id(t) for t in hand] for hand in rec.init_hands]
    live = [new_id(t) for t in rec.live_wall]
    dead = [new_id(t) for t in rec.dead_wall]
    return hands, live, dead


def riichienv_replay_check(rec: Record) -> list[Violation]:
    """Replay the whole history inside RiichiEnv; every recorded action must be legal there."""
    try:
        from riichienv import GameRule, RiichiEnv
        from riichienv.convert import tid_to_mjai
    except Exception as exc:  # pragma: no cover
        return [_v("ENGINE_UNAVAILABLE", f"RiichiEnv could not be imported: {exc}")]
    meta = rec.meta
    hands, live, dead = assign_ids(rec)
    env = RiichiEnv(game_mode="4p-red-half", seed=1, rule=GameRule.default_tenhou())
    env.reset(oya=int(meta["oya"]), honba=int(meta.get("honba", 0)))
    oya = int(meta["oya"])
    first_draw = live[0]
    start_hands = [list(h) for h in hands]
    start_hands[oya] = start_hands[oya] + [first_draw]
    env.hands = start_hands
    env.wall = list(dead) + list(reversed(live[1:]))
    env.dora_indicators = [dead[4]]
    env.drawn_tile = first_draw
    obs = {env.current_player: env.get_observations([env.current_player])[env.current_player]}
    out: list[Violation] = []

    def fail(code: str, message: str, index: int | None) -> list[Violation]:
        out.append(_v(code, message, index))
        return out

    def responders() -> dict:
        got = env.get_observations()
        return {pid: o for pid, o in got.items() if o.legal_actions()}

    def pick_pass(o):
        for action in o.legal_actions():
            if "PASS" in str(action.action_type).upper():
                return action
        return None

    events = rec.events
    i = 0
    n = len(events)
    live_cursor = 1
    while i < n:
        ev = events[i]
        etype = ev["type"]
        if etype in ("reach_accepted", "dora"):
            i += 1
            continue
        if etype == "tsumo":
            actor = int(ev["actor"])
            phase = str(env.phase)
            if env.current_player != actor or "WaitAct" not in phase:
                return fail(
                    "ENGINE_TURN",
                    f"RiichiEnv expects seat {env.current_player} (phase {phase}) but the record draws for "
                    f"seat {actor}",
                    i
                )
            drawn = env.drawn_tile
            after_kan = i > 0 and events[i - 1]["type"] in ("ankan", "kakan", "daiminkan", "dora")
            if after_kan:
                i += 1  # RiichiEnv refills its dead wall in its own order: kan-draw tiles are not compared
                continue
            if drawn is None or tid_to_mjai(int(drawn)) != ev["pai"]:
                got = tid_to_mjai(int(drawn)) if drawn is not None else None
                return fail(
                    "ENGINE_DRAW", f"RiichiEnv draws {got} for seat {actor}, the record says {ev['pai']}", i
                )
            i += 1
            continue
        phase = str(env.phase)
        if etype in ("reach", "dahai", "ankan", "kakan"):
            actor = int(ev["actor"])
            if "WaitAct" not in phase or env.current_player != actor:
                return fail(
                    "ENGINE_TURN",
                    f"{etype} by seat {actor} while RiichiEnv waits for seat {env.current_player} ({phase})",
                    i
                )
            o = env.get_observations([actor])[actor]
            action = o.select_action_from_mjai(
                ev if etype != "dahai" else {k: v for k, v in ev.items() if k != "tsumogiri"}
            )
            if action is None:
                return fail(
                    "ENGINE_ILLEGAL_ACTION",
                    f"{etype} {ev.get('pai') or ev.get('consumed')} by seat {actor} is not a legal action in RiichiEnv",
                    i
                )
            env.step({actor: action})
            i += 1
            if etype == "dahai":
                # responses: the next event is either a claim or the next draw
                while "WaitResponse" in str(env.phase):
                    resp = responders()
                    while i < n and events[i]["type"] in ("reach_accepted", "dora"):
                        i += 1  # bookkeeping events are produced by the environment itself
                    nxt = events[i] if i < n else None
                    if nxt is not None and nxt["type"] in ("chi", "pon", "daiminkan"):
                        caller = int(nxt["actor"])
                        if caller not in resp:
                            return fail(
                                "ENGINE_ILLEGAL_ACTION",
                                f"{nxt['type']} by seat {caller}: RiichiEnv offers no claim to that seat", i
                            )
                        call = resp[caller].select_action_from_mjai(nxt)
                        if call is None:
                            return fail(
                                "ENGINE_ILLEGAL_ACTION",
                                f"{nxt['type']} {nxt.get('consumed')} by seat {caller} is not a legal claim in "
                                "RiichiEnv",
                                i
                            )
                        step_actions = {caller: call}
                        for pid, ob in resp.items():
                            if pid != caller:
                                p = pick_pass(ob)
                                if p is not None:
                                    step_actions[pid] = p
                        env.step(step_actions)
                        i += 1
                    elif nxt is None:
                        break  # the decider answers this response window
                    else:
                        step_actions = {}
                        for pid, ob in resp.items():
                            p = pick_pass(ob)
                            if p is not None:
                                step_actions[pid] = p
                        if not step_actions:
                            break
                        env.step(step_actions)
                    if i >= n:
                        break
            continue
        return fail("ENGINE_EVENT", f"cannot drive RiichiEnv with event type {etype}", i)

    # the decision seat must be the one RiichiEnv asks
    kind = rec.decision.get("kind", "discard")
    seat = int(rec.decision["seat"])
    phase = str(env.phase)
    if kind == "discard":
        if env.current_player != seat or "WaitAct" not in phase:
            out.append(
                _v(
                    "ENGINE_DECISION",
                    f"RiichiEnv waits for seat {env.current_player} ({phase}), the record's decider is seat {seat}"
                )
            )
    else:
        resp = responders()
        if seat not in resp:
            out.append(
                _v("ENGINE_DECISION", f"RiichiEnv offers no response to seat {seat} at the end of the record")
            )
    return out
