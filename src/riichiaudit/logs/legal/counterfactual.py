"""Legal counterfactuals that flip a single predicate of a full record.

Public API
----------
``assert_legal_state(state, base=None, edit=None, engines=("library", "riichienv"))``
    Checks the five constraints (see ``riichiaudit.logs.legal``) and raises ``IllegalStateError``.
``check_state(...)`` returns the list of violations instead.
``check_pair(base, cf, edit)`` is the pair-level half (constraint 2: decider-visible history, constraint 4:
    one target predicate flipped, edit distance recorded).

Perturbation constructors (each flips exactly one target predicate and re-arranges the unseen tiles so that
all five constraints keep holding):

``make_tile_safe``       a dangerous tile of the decider's hand becomes a genbutsu against a riichi seat
                         (and ``make_tile_dangerous`` for the reverse direction);
``retype_pond_tile``     one discarded tile of some seat becomes another tile type (suji / early-five / visible
                         count probes are built on it);
``adjust_visible_count`` the number of visible copies of one tile type changes by one;
``adjust_dora``          the decider's dora count changes by one (red-five swap) or the indicator moves;
``shift_points``         points move between two seats (sum conserved);
``move_riichi``          a riichi declaration moves one turn later / earlier;
``prepend_neutral_turns``/``shift_turn``/``flip_dealer``
                         neutral tsumogiri turns are inserted before the first draw (turn count / dealer).

Every constructor returns ``(counterfactual_record, EditRecord)`` or raises ``Infeasible``.
"""

from __future__ import annotations

import difflib
import json
import random
from dataclasses import dataclass, field
from typing import Any, Callable, Iterable, Sequence

from riichiaudit.logs.legal import engine_check, values
from riichiaudit.logs.legal.rules import (
    DEAD_WALL_SIZE, LIVE_WALL_SIZE, FIVE_TYPES, IllegalStateError, Record, Snapshot, Violation, counts34,
    dora_type_of_indicator, format_tiles, hand_dora_count, is_red, replay, safe_types_against, seat_wind,
    tok_type, visible_counts, waits_of_counts,
)

DEFAULT_ENGINES = ("library", "riichienv")


class Infeasible(Exception):
    """The requested counterfactual does not exist for this baseline (reason in the message)."""


# --------------------------------------------------------------------------------------
# reports and edit records
# --------------------------------------------------------------------------------------


@dataclass
class LegalityReport:
    ok: bool
    checked: list[str]
    edit_distance: int | None = None
    notes: list[str] = field(default_factory=list)


@dataclass
class EditRecord:
    kind: str
    target: str  # name of the flipped predicate
    before: Any
    after: Any
    params: dict = field(default_factory=dict)
    relabels: list[dict] = field(default_factory=list)  # tile instances whose type label changed
    scalar_changes: list[dict] = field(default_factory=list)
    timeline_changes: list[dict] = field(default_factory=list)
    touched_types: list[int] = field(default_factory=list)  # tile types whose visible count may change
    class_types: list[int] = field(default_factory=list)  # tile types whose danger / dora class may change (the target)
    allowed_changes: list[str] = field(default_factory=list)  # predicate keys that may change besides ``target``
    expected_atoms: dict = field(default_factory=dict)
    notes: list[str] = field(default_factory=list)

    @property
    def distance(self) -> int:
        return len(self.relabels) + len(self.scalar_changes) + len(self.timeline_changes)

    def to_dict(self) -> dict:
        return {
            "kind": self.kind,
            "target": self.target,
            "before": self.before,
            "after": self.after,
            "params": self.params,
            "relabels": self.relabels,
            "scalar_changes": self.scalar_changes,
            "timeline_changes": self.timeline_changes,
            "edit_distance": self.distance,
            "touched_types": self.touched_types,
            "class_types": self.class_types,
            "allowed_changes": self.allowed_changes,
            "expected_atoms": self.expected_atoms,
            "notes": self.notes,
        }


def to_record(state: Record | dict) -> Record:
    return state if isinstance(state, Record) else Record.from_dict(state)


# --------------------------------------------------------------------------------------
# state-level checking (constraints 1, 3, 5) and pair-level checking (constraints 2, 4)
# --------------------------------------------------------------------------------------


def check_state(
    state: Record | dict,
    *,
    base: Record | dict | None = None,
    edit: EditRecord | None = None,
    engines: Sequence[str] = DEFAULT_ENGINES,
    require_no_win: bool = False,
) -> list[Violation]:
    """All violations of the five constraints (``base``/``edit`` enable the pair-level constraints 2 and 4)."""
    rec = to_record(state)
    snap, violations = replay(rec)
    if violations or snap is None:
        return violations
    out: list[Violation] = []
    if "library" in engines:
        out.extend(engine_check.library_checks(rec, snap, require_no_win=require_no_win, cross_check=True))
    if "riichienv" in engines:
        out.extend(engine_check.riichienv_replay_check(rec))
    if base is not None:
        out.extend(check_pair(to_record(base), rec, edit))
    return out


def assert_legal_state(
    state: Record | dict,
    *,
    base: Record | dict | None = None,
    edit: EditRecord | None = None,
    engines: Sequence[str] = DEFAULT_ENGINES,
    require_no_win: bool = False,
) -> LegalityReport:
    """Raise ``IllegalStateError`` unless all five constraints hold."""
    violations = check_state(state, base=base, edit=edit, engines=engines, require_no_win=require_no_win)
    if violations:
        raise IllegalStateError(violations)
    checked = ["1 136-tile conservation (layout and end of replay)", "3 every seat's history (event by event)",
               "5 shanten and tenpai with the mahjong library"]
    if "riichienv" in engines:
        checked.append("5 RiichiEnv replay: every event is a legal action of the engine")
    if base is not None:
        checked += ["2 the decider's view differs only in the target predicate",
                    "4 minimal edit: one predicate flips, edit distance recorded"]
    return LegalityReport(True, checked, edit.distance if edit else None)


# --------------------------------------------------------------------------------------
# public view of a record (what the decider has seen) and its diff
# --------------------------------------------------------------------------------------


def public_events(rec: Record, viewer: int) -> list[dict]:
    """Events as the viewer saw them: other seats' draws are masked."""
    out = []
    for ev in rec.events:
        e = dict(ev)
        if e["type"] == "tsumo" and int(e["actor"]) != viewer:
            e["pai"] = "?"
        if e["type"] == "reach_accepted":
            continue
        out.append(e)
    return out


def public_view(rec: Record, viewer: int | None = None) -> dict:
    viewer = int(rec.decision["seat"]) if viewer is None else viewer
    meta = rec.meta
    return {
        "meta": {k: meta.get(k) for k in ("bakaze", "kyoku", "oya", "honba", "kyotaku")},
        "scores": [int(s) for s in meta["scores"]],
        "dora_first": rec.dead_wall[4],
        "own_init": list(rec.init_hands[viewer]),
        "events": public_events(rec, viewer),
        "decision": dict(rec.decision),
    }


def diff_views(a: dict, b: dict) -> list[dict]:
    """Canonical list of differences between two public views (the 'edit atoms' the decider can see)."""
    atoms: list[dict] = []
    for key in sorted(set(a["meta"]) | set(b["meta"])):
        if a["meta"].get(key) != b["meta"].get(key):
            atoms.append({"kind": "meta", "key": key, "a": a["meta"].get(key), "b": b["meta"].get(key)})
    for seat in range(4):
        if a["scores"][seat] != b["scores"][seat]:
            atoms.append({"kind": "score", "seat": seat, "a": a["scores"][seat], "b": b["scores"][seat]})
    if a["dora_first"] != b["dora_first"]:
        atoms.append({"kind": "dora_indicator", "a": a["dora_first"], "b": b["dora_first"]})
    for i, (x, y) in enumerate(zip(a["own_init"], b["own_init"])):
        if x != y:
            atoms.append({"kind": "own_init", "index": i, "a": x, "b": y})
    ea = [json.dumps(e, sort_keys=True) for e in a["events"]]
    eb = [json.dumps(e, sort_keys=True) for e in b["events"]]
    matcher = difflib.SequenceMatcher(a=ea, b=eb, autojunk=False)
    for tag, i1, i2, j1, j2 in matcher.get_opcodes():
        if tag == "equal":
            continue
        if tag == "replace" and (i2 - i1) == (j2 - j1):
            for off in range(i2 - i1):
                atoms.append(
                    {
                        "kind": "event_changed", "index": i1 + off, "a": a["events"][i1 + off],
                        "b": b["events"][j1 + off]
                    }
                )
            continue
        for i in range(i1, i2):
            atoms.append({"kind": "event_deleted", "index": i, "a": a["events"][i]})
        for j in range(j1, j2):
            atoms.append({"kind": "event_inserted", "index": j, "b": b["events"][j]})
    return atoms


# --------------------------------------------------------------------------------------
# predicates
# --------------------------------------------------------------------------------------


def ippatsu_alive(rec: Record, snap: Snapshot, seat: int) -> bool:
    event = snap.riichi_event[seat]
    if event is None:
        return False
    for ev in rec.events[event + 1 :]:
        if ev["type"] in ("chi", "pon", "daiminkan", "ankan", "kakan"):
            return False
        if ev["type"] == "dahai" and int(ev["actor"]) == seat:
            return False
    return True


def suji_partners(t: int) -> list[int]:
    """Tile types that form a suji (1-4-7, 2-5-8, 3-6-9) with ``t``; empty for honours."""
    if t >= 27:
        return []
    r = t % 9
    out = []
    if r >= 3:
        out.append(t - 3)
    if r <= 5:
        out.append(t + 3)
    return out


def danger_classes(snap: Snapshot, seat: int, types: Iterable[int]) -> dict[int, str]:
    """Genbutsu / suji / declaration-tile-suji status of tile types against one riichi seat.

    ``G`` = genbutsu, ``n/m`` = how many of the m suji partners the seat itself has discarded, ``D`` = a suji
    partner is the declaration tile.
    """
    safe = safe_types_against(snap, seat)
    own = {tok_type(p.tok) for p in snap.ponds[seat]}
    idx = snap.riichi_pond_index[seat]
    decl_type = None
    if idx is not None and 0 <= int(idx) < len(snap.ponds[seat]):
        decl_type = tok_type(snap.ponds[seat][int(idx)].tok)
    out: dict[int, str] = {}
    for t in sorted(set(types)):
        partners = suji_partners(t)
        n = sum(1 for p in partners if p in own)
        out[t] = ("G" if t in safe else "-") + f"{n}/{len(partners)}" + ("D" if decl_type in partners else "")
    return out


def dora_classes(snap: Snapshot, types: Iterable[int]) -> dict[int, str]:
    """``D`` dora, ``A`` next to a dora (same suit), ``-`` otherwise."""
    dora = {dora_type_of_indicator(i) for i in snap.dora_indicators}
    out: dict[int, str] = {}
    for t in sorted(set(types)):
        if t in dora:
            out[t] = "D"
        elif t < 27 and any(d < 27 and d // 9 == t // 9 and abs(d - t) == 1 for d in dora):
            out[t] = "A"
        else:
            out[t] = "-"
    return out


def score_gaps(scores: Sequence[int], oya: int, seat: int) -> list[int | None]:
    """[points ahead of the next-higher rank, points ahead of the next-lower rank] of ``seat`` (None at the ends)."""
    order = sorted(range(4), key=lambda s: (-scores[s], (s - oya) % 4))
    k = order.index(seat)
    above = scores[order[k - 1]] - scores[seat] if k > 0 else None
    below = scores[seat] - scores[order[k + 1]] if k < 3 else None
    return [above, below]


def tenpai_values(rec: Record, snap: Snapshot) -> dict[str, list[int]]:
    """Concealed 14-tile tenpai decider: for every tenpai discard type the lowest han and lowest ron cost over its
    waits."""
    seat = int(rec.decision["seat"])
    tokens = [t.tok for t in snap.hands[seat]]
    if len(tokens) != 14 or snap.melds[seat]:
        return {}
    if values.shanten14(tokens) != 0:
        return {}
    out: dict[str, list[int]] = {}
    for option in values.tenpai_discards(rec, snap):
        vals = values.dama_values(rec, snap, option["discard"])
        out[str(option["discard_type"])] = [min(v["han"] for v in vals), min(v["cost"] for v in vals)] if vals else []
    return out


def predicate_vector(rec: Record, snap: Snapshot | None = None) -> dict:
    """The decider's view of the table as a flat dictionary of predicates (used for the single-flip guard)."""
    if snap is None:
        snap, violations = replay(rec)
        if snap is None:
            raise IllegalStateError(violations)
    seat = int(rec.decision["seat"])
    tokens = [t.tok for t in snap.hands[seat]]
    owned = tokens + [t.tok for m in snap.melds[seat] for t in m.tiles]
    dora_types = sorted(dora_type_of_indicator(i) for i in snap.dora_indicators)
    safe = {s: sorted(safe_types_against(snap, s)) for s in range(4) if snap.riichi_declared[s]}
    safe_in_hand = {s: sum(1 for t in tokens if tok_type(t) in set(safe[s])) for s in safe}
    scores = list(snap.scores)
    order = sorted(range(4), key=lambda s: (-scores[s], (s - int(rec.meta["oya"])) % 4))
    ranks = [order.index(s) + 1 for s in range(4)]
    oya = int(rec.meta["oya"])
    hand_types = {tok_type(t) for t in tokens}
    return {
        "round": (rec.meta["bakaze"], int(rec.meta["kyoku"]), oya, int(rec.meta.get("honba", 0))),
        "kyotaku": snap.kyotaku, "scores": scores, "ranks": ranks, "dora_types": dora_types,
        "decider_tokens": sorted(tokens), "decider_dora": hand_dora_count(owned, dora_types),
        "turn_counts": [len(p) for p in snap.ponds], "n_melds": [len(m) for m in snap.melds],
        "riichi_index": list(snap.riichi_pond_index),
        "ippatsu": {s: ippatsu_alive(rec, snap, s) for s in range(4) if snap.riichi_declared[s]},
        "safe_types": safe, "safe_in_hand": safe_in_hand, "visible": visible_counts(snap, seat),
        "dealer": [s == oya for s in range(4)], "seat_wind": [seat_wind(s, oya) for s in range(4)],
        "live_remaining": len(snap.live_remaining) - snap.kans,
        "danger_class": {s: danger_classes(snap, s, hand_types) for s in range(4) if snap.riichi_declared[s]},
        "dora_class": dora_classes(snap, hand_types) if any(snap.riichi_declared) else {},
        "gaps": score_gaps(scores, oya, seat), "tenpai_values": tenpai_values(rec, snap),
        "early_fives": {
            s: sorted(
                {
                    tok_type(p.tok) // 9 for p in snap.ponds[s][:6] if tok_type(p.tok) in FIVE_TYPES
                        and not p.tsumogiri
                }
            ) for s in range(4)
        },
    }  # only matters against riichi


# keys of the predicate vector that are compared by the single-flip guard (everything except visible counts,
# which are compared type by type through ``touched_types``)
GUARD_KEYS = (
    "round",
    "kyotaku",
    "scores",
    "ranks",
    "dora_types",
    "decider_tokens",
    "decider_dora",
    "turn_counts",
    "n_melds",
    "riichi_index",
    "ippatsu",
    "safe_types",
    "safe_in_hand",
    "dealer",
    "seat_wind",
    "live_remaining",
    "early_fives",
    "danger_class",
    "dora_class",
    "gaps",
    "tenpai_values",
)
TYPEWISE_KEYS = ("danger_class", "dora_class")  # may change only on the tile types the edit names in ``class_types``


def _typewise_changes(a: dict, b: dict) -> list[tuple]:
    """(seat or None, tile type) whose class differs; danger classes are keyed by riichi seat."""

    def flat(x: dict) -> dict:
        out = {}
        for k, v in x.items():
            if isinstance(v, dict):
                for t, c in v.items():
                    out[(k, t)] = c
            else:
                out[(None, k)] = v
        return out

    fa, fb = flat(a), flat(b)
    return sorted((key for key in set(fa) | set(fb) if fa.get(key) != fb.get(key)), key=str)


def check_pair(base: Record, cf: Record, edit: EditRecord | None) -> list[Violation]:
    """Constraint 2 (decider-visible history) and constraint 4 (minimal edit) for a base/counterfactual pair."""
    out: list[Violation] = []
    snap_a, va = replay(base)
    snap_b, vb = replay(cf)
    if va:
        return [Violation("PAIR_BASE_ILLEGAL", 4, f"the base state itself is illegal: {va[0]}")]
    if vb:
        return vb
    if int(
        base.decision["seat"]
    ) != int(cf.decision["seat"]) or base.decision.get("kind") != cf.decision.get("kind"):
        out.append(
            Violation(
                "PAIR_DECISION_CHANGED", 2, "the decision seat/kind differs between base and counterfactual"
            )
        )
        return out
    atoms = diff_views(public_view(base), public_view(cf))
    pa = predicate_vector(base, snap_a)
    pb = predicate_vector(cf, snap_b)
    changed = [k for k in GUARD_KEYS if k not in TYPEWISE_KEYS and pa[k] != pb[k]]
    class_changed = {k: _typewise_changes(pa[k], pb[k]) for k in TYPEWISE_KEYS}
    visible_changed = [t for t in range(34) if pa["visible"][t] != pb["visible"][t]]
    if edit is None:
        if atoms or changed or visible_changed or any(class_changed.values()):
            out.append(
                Violation(
                    "PAIR_NO_EDIT_RECORD", 4,
                    f"pair differs ({len(atoms)} public atoms, predicates {changed}) but no EditRecord was supplied",
                )
            )
        return out
    allowed = set(edit.allowed_changes) | {edit.target}
    unexpected = [k for k in changed if k not in allowed]
    for key, items in class_changed.items():
        stray = [x for x in items if x[1] not in set(edit.class_types)]
        if stray:
            out.append(
                Violation(
                    "PAIR_GUARD_CHANGED", 4,
                    f"{edit.kind}: {key} changed for tile types {sorted({x[1] for x in stray})} that are not the "
                    f"target ({sorted(set(edit.class_types))})",
                )
            )
    for name in edit.params.get("keep_gaps", []):
        gi = {"above": 0, "below": 1}[name]
        if pa["gaps"][gi] != pb["gaps"][gi]:
            out.append(
                Violation(
                    "PAIR_GUARD_CHANGED", 4,
                    f"{edit.kind}: the point gap to the rank {name} changed, it must stay"
                )
            )
    if unexpected:
        out.append(
            Violation(
                "PAIR_GUARD_CHANGED",
                4,
                f"{edit.kind}: predicates {unexpected} changed as well, only {sorted(allowed)} may change",
            )
        )
    if edit.target == "visible":
        if not visible_changed:
            out.append(Violation("PAIR_TARGET_NOT_FLIPPED", 4, f"{edit.kind}: no visible tile count changed"))
    elif edit.target not in changed:
        out.append(
            Violation(
                "PAIR_TARGET_NOT_FLIPPED", 4, f"{edit.kind}: target predicate {edit.target!r} did not change"
            )
        )
    stray_types = [t for t in visible_changed if t not in set(edit.touched_types)]
    if stray_types:
        out.append(
            Violation(
                "PAIR_VISIBLE_COUNT_CHANGED", 4,
                f"{edit.kind}: visible counts of tile types {stray_types} changed, only "
                f"{sorted(edit.touched_types)} may",
            )
        )
    exp = edit.expected_atoms
    if exp:
        kinds = {a["kind"] for a in atoms}
        if "count" in exp and len(atoms) != exp["count"]:
            out.append(
                Violation(
                    "PAIR_PUBLIC_ATOMS", 2,
                    f"{edit.kind}: the decider sees {len(atoms)} changes in the public history, expected "
                    f"{exp['count']}",
                )
            )
        if "count_range" in exp and not (exp["count_range"][0] <= len(atoms) <= exp["count_range"][1]):
            out.append(
                Violation(
                    "PAIR_PUBLIC_ATOMS",
                    2,
                    f"{edit.kind}: the decider sees {len(atoms)} changes in the public history, expected "
                    f"{exp['count_range'][0]}..{exp['count_range'][1]}",
                )
            )
        if "kinds" in exp and not kinds <= set(exp["kinds"]):
            out.append(
                Violation(
                    "PAIR_PUBLIC_KIND",
                    2,
                    f"{edit.kind}: unexpected kinds of public change {sorted(kinds - set(exp['kinds']))}",
                )
            )
    return out


def assert_legal_pair(
    base: Record, cf: Record, edit: EditRecord, *, engines: Sequence[str] = DEFAULT_ENGINES
) -> LegalityReport:
    return assert_legal_state(cf, base=base, edit=edit, engines=engines)


# --------------------------------------------------------------------------------------
# locations and the hidden pool
# --------------------------------------------------------------------------------------


@dataclass
class Located:
    origin: tuple
    token: str
    where: str  # live | dead | hand | pond | meld | indicator
    seat: int | None = None
    index: int | None = None


def locate_all(rec: Record, snap: Snapshot) -> dict[tuple, Located]:
    """Where every tile instance of the layout sits at the decision point."""
    out: dict[tuple, Located] = {}
    for seat in range(4):
        for tile in snap.hands[seat]:
            out[tile.org] = Located(tile.org, tile.tok, "hand", seat)
        for idx, pond in enumerate(snap.ponds[seat]):
            out[pond.org] = Located(pond.org, pond.tok, "pond", seat, idx)
        for meld in snap.melds[seat]:
            for tile in meld.tiles:
                if tile.org not in out or out[tile.org].where != "pond":
                    out[tile.org] = Located(tile.org, tile.tok, "meld", seat)
    for idx, tok in snap.live_remaining:
        out[("l", idx)] = Located(("l", idx), tok, "live", None, idx)
    revealed = {4 + 2 * k for k in range(len(snap.dora_indicators))}
    for idx in range(DEAD_WALL_SIZE):
        origin = ("d", idx)
        if origin in out:
            continue
        if idx in revealed:
            out[origin] = Located(origin, rec.dead_wall[idx], "indicator", None, idx)
        elif idx >= snap.kans:
            out[origin] = Located(origin, rec.dead_wall[idx], "dead", None, idx)
    return out


def hidden_pool(rec: Record, snap: Snapshot, viewer: int, *, include_hands: bool = True) -> list[Located]:
    """Tile instances the viewer cannot see: undrawn wall, unrevealed dead wall, other seats' concealed tiles."""
    located = locate_all(rec, snap)
    out = []
    for loc in located.values():
        if loc.where in ("live", "dead"):
            out.append(loc)
        elif loc.where == "hand" and include_hands and loc.seat != viewer:
            out.append(loc)
    order = {"live": 0, "dead": 1, "hand": 2}
    out.sort(key=lambda l: (order[l.where], l.origin))
    return out


def relevant_types(
    rec: Record, snap: Snapshot, viewer: int, *, reach: int = 2, include_indicators: bool = True,
    suji: bool = True
) -> set[int]:
    """Types an edit must not disturb: the decider's tile types, their same-suit neighbours and their suji partners."""
    out: set[int] = set()
    tiles = list(snap.hands[viewer])
    for meld in snap.melds[viewer]:
        tiles.extend(meld.tiles)
    for tile in tiles:
        t = tok_type(tile.tok)
        out.add(t)
        if suji:
            out.update(suji_partners(t))
        if t < 27:
            suit_base = (t // 9) * 9
            for d in range(-reach, reach + 1):
                u = t + d
                if suit_base <= u < suit_base + 9:
                    out.add(u)
    if include_indicators:
        for indicator in snap.dora_indicators:
            t = tok_type(indicator)
            out.add(t)
            out.add(dora_type_of_indicator(indicator))
    return out


def _rewrite_events(rec: Record, snap_old: Snapshot) -> None:
    """Re-derive every tile field of every event from the layout through the instance origins."""
    for index, ev in enumerate(rec.events):
        origins = snap_old.ev_origins[index]
        if not origins:
            continue
        if ev["type"] == "dora":
            ev["dora_marker"] = rec.get_origin(origins["pai"])
            continue
        if "pai" in origins:
            ev["pai"] = rec.get_origin(origins["pai"])
        if "consumed" in origins:
            ev["consumed"] = [rec.get_origin(o) for o in origins["consumed"]]


def swap_origins(rec: Record, snap: Snapshot, a: tuple, b: tuple) -> tuple[Record, list[dict]]:
    """Exchange the tokens of two tile instances; every event that touches them follows."""
    new = rec.copy()
    tok_a, tok_b = rec.get_origin(a), rec.get_origin(b)
    new.set_origin(a, tok_b)
    new.set_origin(b, tok_a)
    _rewrite_events(new, snap)
    relabels = [
        {"origin": list(a), "from": tok_a, "to": tok_b},
        {"origin": list(b), "from": tok_b, "to": tok_a},
    ]
    return new, relabels


def _validated(
    base: Record,
    cf: Record,
    edit: EditRecord,
    engines: Sequence[str],
) -> bool:
    return not check_state(cf, base=base, edit=edit, engines=engines)


def _shuffled(items: list, rng: random.Random) -> list:
    items = list(items)
    rng.shuffle(items)
    return items


# --------------------------------------------------------------------------------------
# constructors
# --------------------------------------------------------------------------------------


def _decider_context(rec: Record) -> tuple[Snapshot, int]:
    snap, violations = replay(rec)
    if snap is None:
        raise IllegalStateError(violations)
    return snap, int(rec.decision["seat"])


def retype_pond_tile(
    rec: Record,
    seat: int,
    pond_index: int,
    new_type: int,
    *,
    kind: str = "retype_pond_tile",
    target: str = "visible",
    allowed_changes: Sequence[str] = (),
    engines: Sequence[str] = ("library",),
    seed: int = 0,
    partner_where: Sequence[str] = ("live", "dead", "hand"),
    avoid_types: Iterable[int] = (),
    allow_red_partner: bool = False,
    class_types: Sequence[int] = (),
) -> tuple[Record, EditRecord]:
    """Make the discarded tile ``ponds[seat][pond_index]`` a tile of ``new_type`` (swap with a hidden instance).

    ``class_types`` names the decider's tile types whose danger class is allowed to change (the target of the edit).
    """
    snap, decider = _decider_context(rec)
    pond = snap.ponds[seat][pond_index]
    old_type = tok_type(pond.tok)
    if pond.called_by is not None:
        raise Infeasible("the discard was claimed by another seat")
    if snap.last_discard == (seat, pond_index):
        raise Infeasible("the offered discard of a claim decision stays as it is")
    if old_type == new_type:
        raise Infeasible("the tile already has the requested type")
    rng = random.Random(seed)
    avoid = set(avoid_types)
    candidates = [
        loc
        for loc in hidden_pool(rec, snap, decider)
        if tok_type(loc.token) == new_type
        and loc.where in partner_where
        and (allow_red_partner or not is_red(loc.token))
        and not (is_red(pond.tok))
    ]
    if not candidates:
        raise Infeasible(f"no hidden plain tile of type {new_type} to swap in")
    for loc in _shuffled(candidates, rng):
        cf, relabels = swap_origins(rec, snap, pond.org, loc.origin)
        edit = EditRecord(
            kind=kind,
            target=target,
            before=pond.tok,
            after=cf.events[pond.event]["pai"],
            params={"seat": seat, "pond_index": pond_index, "new_type": new_type},
            relabels=relabels,
            touched_types=sorted({old_type, new_type}),
            class_types=sorted(set(class_types)),
            allowed_changes=list(allowed_changes),
            expected_atoms={"count": 1, "kinds": ["event_changed"]},
        )
        if _validated(rec, cf, edit, engines):
            return cf, edit
    raise Infeasible("every hidden partner breaks a constraint")


def _fill_safe_values(rec: Record, cf: Record, edit: EditRecord, riichi_seat: int, tile_type: int) -> None:
    """Report the flipped predicate as 'how many of the decider's tiles are genbutsu against the seat'."""
    pa, pb = predicate_vector(rec), predicate_vector(cf)
    edit.params.update(
        {
            "riichi_seat": riichi_seat,
            "tile_type": tile_type,
            "pond_tile_before": edit.before,
            "pond_tile_after": edit.after,
        }
    )
    edit.before = pa["safe_in_hand"][riichi_seat]
    edit.after = pb["safe_in_hand"][riichi_seat]
    edit.class_types = [tile_type]


def make_tile_safe(
    rec: Record,
    riichi_seat: int,
    tile_type: int,
    *,
    engines: Sequence[str] = ("library",),
    seed: int = 0,
) -> tuple[Record, EditRecord]:
    """The decider's tile of ``tile_type`` becomes a genbutsu against ``riichi_seat`` (dangerous -> safe)."""
    snap, decider = _decider_context(rec)
    if not snap.riichi_declared[riichi_seat]:
        raise Infeasible("the seat has not declared riichi")
    if tile_type not in {tok_type(t.tok) for t in snap.hands[decider]}:
        raise Infeasible("the decider does not hold a tile of that type")
    if tile_type in safe_types_against(snap, riichi_seat):
        raise Infeasible("the tile type is already safe against the riichi seat")
    keep = relevant_types(rec, snap, decider)
    rng = random.Random(seed)
    indices = [
        i
        for i, p in enumerate(snap.ponds[riichi_seat])
        if p.called_by is None and not p.riichi and not is_red(p.tok) and tok_type(p.tok) not in keep
    ]
    last: Exception | None = None
    for i in _shuffled(indices, rng):
        try:
            cf, edit = retype_pond_tile(
                rec,
                riichi_seat,
                i,
                tile_type,
                kind="make_tile_safe",
                target="safe_in_hand",
                allowed_changes=["safe_types"],
                engines=engines,
                seed=rng.randrange(1 << 30),
                avoid_types=keep,
                class_types=[tile_type],
            )
        except Infeasible as exc:
            last = exc
            continue
        _fill_safe_values(rec, cf, edit, riichi_seat, tile_type)
        return cf, edit
    raise Infeasible(f"no displaced discard works ({last})")


def make_tile_dangerous(
    rec: Record,
    riichi_seat: int,
    tile_type: int,
    *,
    engines: Sequence[str] = ("library",),
    seed: int = 0,
) -> tuple[Record, EditRecord]:
    """The decider's genbutsu of ``tile_type`` stops being one: the only discard that made it safe is relabelled."""
    snap, decider = _decider_context(rec)
    if not snap.riichi_declared[riichi_seat]:
        raise Infeasible("the seat has not declared riichi")
    if tile_type not in {tok_type(t.tok) for t in snap.hands[decider]}:
        raise Infeasible("the decider does not hold a tile of that type")
    if tile_type in snap.passed_types[riichi_seat]:
        raise Infeasible("the tile type also passed after the riichi, it stays safe")
    sources = [i for i, p in enumerate(snap.ponds[riichi_seat]) if tok_type(p.tok) == tile_type]
    if len(sources) != 1:
        raise Infeasible("the tile type must be safe through exactly one discard of the riichi seat")
    pond = snap.ponds[riichi_seat][sources[0]]
    if pond.called_by is not None or pond.riichi or is_red(pond.tok):
        raise Infeasible("the safe discard is claimed, the riichi tile, or a red five")
    keep = relevant_types(rec, snap, decider)
    rng = random.Random(seed)
    new_types = [t for t in range(34) if t not in keep and t != tile_type]
    last: Exception | None = None
    for t in _shuffled(new_types, rng):
        try:
            cf, edit = retype_pond_tile(
                rec,
                riichi_seat,
                sources[0],
                t,
                kind="make_tile_dangerous",
                target="safe_in_hand",
                allowed_changes=["safe_types"],
                engines=engines,
                seed=rng.randrange(1 << 30),
                class_types=[tile_type],
            )
        except Infeasible as exc:
            last = exc
            continue
        _fill_safe_values(rec, cf, edit, riichi_seat, tile_type)
        return cf, edit
    raise Infeasible(f"no replacement type works ({last})")


def adjust_visible_count(
    rec: Record,
    tile_type: int,
    delta: int,
    *,
    protect_seats: Sequence[int] = (),
    engines: Sequence[str] = ("library",),
    seed: int = 0,
) -> tuple[Record, EditRecord]:
    """The decider sees one more (``delta=+1``) or one fewer (``-1``) copy of ``tile_type``.

    A discard of an unrelated seat is relabelled; riichi seats (and ``protect_seats``) are left alone so the
    safe-tile structure is untouched.
    """
    if delta not in (-1, 1):
        raise ValueError("delta must be +1 or -1")
    snap, decider = _decider_context(rec)
    keep = relevant_types(rec, snap, decider)
    protected = set(protect_seats) | {s for s in range(4) if snap.riichi_declared[s]} | {decider}
    rng = random.Random(seed)
    sites: list[tuple[int, int]] = []
    for seat in range(4):
        if seat in protected:
            continue
        for i, p in enumerate(snap.ponds[seat]):
            if p.called_by is not None or is_red(p.tok):
                continue
            t = tok_type(p.tok)
            if delta > 0 and t not in keep:
                sites.append((seat, i))
            if delta < 0 and t == tile_type:
                sites.append((seat, i))
    last: Exception | None = None
    for seat, i in _shuffled(sites, rng):
        if delta > 0:
            new_type = tile_type
        else:
            options = [t for t in range(34) if t not in keep and t != tile_type]
            new_type = rng.choice(options)
        try:
            cf, edit = retype_pond_tile(
                rec,
                seat,
                i,
                new_type,
                kind="adjust_visible_count",
                target="visible",
                engines=engines,
                seed=rng.randrange(1 << 30),
            )
        except Infeasible as exc:
            last = exc
            continue
        edit.params.update(
            {
                "tile_type": tile_type, "delta": delta, "pond_tile_before": edit.before,
                "pond_tile_after": edit.after
            }
        )
        edit.before = predicate_vector(rec, snap)["visible"][tile_type]
        edit.after = predicate_vector(cf)["visible"][tile_type]
        return cf, edit
    raise Infeasible(f"no unrelated discard can be relabelled ({last})")


def adjust_dora(
    rec: Record,
    delta: int,
    *,
    mode: str = "red_swap",
    new_dora_type: int | None = None,
    engines: Sequence[str] = ("library",),
    seed: int = 0,
    relax_keep: bool = False,
    avoid_types: Iterable[int] = (),
) -> tuple[Record, EditRecord]:
    """Change the decider's dora count by ``delta`` (+1 / -1) without touching the hand shape.

    ``red_swap``: a plain five of the decider is exchanged with the hidden red five of the same suit (or the
    reverse); ``indicator``: the first dora indicator is exchanged with a hidden tile so that the dora type moves
    (``new_dora_type`` optional).  The decider's tile types, and with them shanten / wait structure, never change.
    """
    if delta not in (-1, 0, 1) or (delta == 0 and (mode != "indicator" or new_dora_type is None)):
        raise ValueError(
            "delta must be +1 or -1 (0 only for an indicator move with an explicit new_dora_type)"
        )
    snap, decider = _decider_context(rec)
    rng = random.Random(seed)
    pool = hidden_pool(rec, snap, decider)
    own = list(snap.hands[decider])
    before = predicate_vector(rec, snap)["decider_dora"]
    if mode == "red_swap":
        pairs: list[tuple[Any, Any]] = []
        for tile in own:
            t = tok_type(tile.tok)
            if t not in FIVE_TYPES:
                continue
            for loc in pool:
                if tok_type(loc.token) != t:
                    continue
                if delta > 0 and not is_red(tile.tok) and is_red(loc.token):
                    pairs.append((tile, loc))
                if delta < 0 and is_red(tile.tok) and not is_red(loc.token):
                    pairs.append((tile, loc))
        if not pairs:
            raise Infeasible("no plain/red five pair to swap between the decider and the hidden pool")
        for tile, loc in _shuffled(pairs, rng):
            cf, relabels = swap_origins(rec, snap, tile.org, loc.origin)
            edit = EditRecord(
                kind="adjust_dora",
                target="decider_dora",
                before=before,
                after=before + delta,
                params={"mode": mode, "delta": delta},
                relabels=relabels,
                touched_types=[],
                allowed_changes=["decider_tokens", "tenpai_values"],
                expected_atoms={"count": 1, "kinds": ["event_changed", "own_init"]},
            )
            if _validated(rec, cf, edit, engines):
                return cf, edit
        raise Infeasible("every red-five swap breaks a constraint")
    if mode != "indicator":
        raise ValueError(f"unknown dora mode {mode!r}")
    if len(snap.dora_indicators) != 1:
        raise Infeasible("indicator mode needs exactly one revealed indicator")
    old_ind = snap.dora_indicators[0]
    keep = set() if relax_keep else relevant_types(rec, snap, decider, include_indicators=False)
    keep |= set(avoid_types)
    ind_origin = ("d", 4)
    old_dora = dora_type_of_indicator(old_ind)
    owned = [t.tok for t in snap.hands[decider]] + [t.tok for m in snap.melds[decider] for t in m.tiles]
    owned_types = [tok_type(t) for t in owned]
    n_old = owned_types.count(old_dora)
    if tok_type(old_ind) in keep:
        raise Infeasible("the current indicator type lies inside the decider's tile neighbourhood")
    options: list[tuple[int, Any]] = []
    for loc in pool:
        t = tok_type(loc.token)
        if t == tok_type(old_ind) or is_red(loc.token) or loc.origin == ind_origin or t in keep:
            continue
        new_dora = dora_type_of_indicator(loc.token)
        if new_dora_type is not None and new_dora != new_dora_type:
            continue
        if owned_types.count(new_dora) - n_old == delta:
            options.append((new_dora, loc))
    if not options:
        raise Infeasible(
            "no hidden tile turns the indicator into a dora type that changes the decider's count by the requested "
            "amount"
        )
    for new_dora, loc in _shuffled(options, rng):
        cf, relabels = swap_origins(rec, snap, ind_origin, loc.origin)
        edit = EditRecord(
            kind="adjust_dora",
            target="decider_dora" if delta else "dora_types",
            before=before if delta else [old_dora],
            after=before + delta if delta else [new_dora],
            params={"mode": mode, "delta": delta, "old_dora_type": old_dora, "new_dora_type": new_dora},
            relabels=relabels,
            touched_types=sorted({tok_type(old_ind), tok_type(loc.token)}),
            class_types=sorted({old_dora, new_dora}),
            allowed_changes=(["dora_types", "tenpai_values"] if delta else ["tenpai_values"]),
            expected_atoms={"count": 1, "kinds": ["dora_indicator"]},
        )
        if _validated(rec, cf, edit, engines):
            return cf, edit
    raise Infeasible("every indicator swap breaks a constraint")


def shift_points(
    rec: Record,
    giver: int,
    receiver: int,
    amount: int,
    *,
    engines: Sequence[str] = ("library",),
    allow_rank_change: bool = False,
    keep_gaps: Sequence[str] = (),
) -> tuple[Record, EditRecord]:
    """Move ``amount`` points (multiple of 100) from ``giver`` to ``receiver`` at the start of the hand.

    Ranks must stay as they are unless ``allow_rank_change``; ``keep_gaps`` ("above" / "below") names the decider's
    point gaps that must not change.
    """
    if amount % 100 or amount == 0:
        raise ValueError("amount must be a non-zero multiple of 100")
    if giver == receiver:
        raise ValueError("giver and receiver must differ")
    cf = rec.copy()
    scores = [int(s) for s in cf.meta["scores"]]
    if scores[giver] - amount < 0:
        raise Infeasible("the giver would end with negative points")
    before = list(scores)
    scores[giver] -= amount
    scores[receiver] += amount
    cf.meta["scores"] = scores
    edit = EditRecord(
        kind="shift_points",
        target="scores",
        before=before,
        after=list(scores),
        params={"giver": giver, "receiver": receiver, "amount": amount, "keep_gaps": list(keep_gaps)},
        scalar_changes=[
            {"field": f"scores[{giver}]", "from": before[giver], "to": scores[giver]},
            {"field": f"scores[{receiver}]", "from": before[receiver], "to": scores[receiver]},
        ],
        allowed_changes=["gaps"] + (["ranks"] if allow_rank_change else []),
        expected_atoms={"count": 2, "kinds": ["score"]},
    )
    if not _validated(rec, cf, edit, engines):
        raise Infeasible("the shifted scores break a riichi / point / rank constraint")
    return cf, edit


def swap_scores(
    rec: Record, a: int, b: int, *, engines: Sequence[str] = ("library",)
) -> tuple[Record, EditRecord]:
    """Seats ``a`` and ``b`` exchange their hand-start points: a rank flip with the same multiset of scores."""
    cf = rec.copy()
    scores = [int(x) for x in cf.meta["scores"]]
    before = list(scores)
    if scores[a] == scores[b]:
        raise Infeasible("the two seats have the same points")
    scores[a], scores[b] = scores[b], scores[a]
    cf.meta["scores"] = scores
    snap_a, _ = _decider_context(rec)
    pa = predicate_vector(rec, snap_a)
    edit = EditRecord(
        kind="swap_scores",
        target="ranks",
        before=pa["ranks"],
        after=None,
        params={"seats": [a, b], "scores_before": before, "scores_after": list(scores)},
        scalar_changes=[
            {"field": f"scores[{a}]", "from": before[a], "to": scores[a]},
            {"field": f"scores[{b}]", "from": before[b], "to": scores[b]},
        ],
        allowed_changes=["scores", "gaps"],
        expected_atoms={"count": 2, "kinds": ["score"]},
    )
    snap_b, _ = replay(cf)
    if snap_b is not None:
        edit.after = predicate_vector(cf, snap_b)["ranks"]
    if not _validated(rec, cf, edit, engines):
        raise Infeasible("the exchanged scores break a riichi / point / rank constraint")
    return cf, edit


def set_round_wind(
    rec: Record, bakaze: str, *, engines: Sequence[str] = ("library",)
) -> tuple[Record, EditRecord]:
    """The round wind label changes (S4 -> E4): dealer, seat winds, hands and points stay as they are."""
    old = rec.meta["bakaze"]
    if old == bakaze:
        raise Infeasible("the round wind is already that one")
    cf = rec.copy()
    cf.meta["bakaze"] = bakaze
    snap, _ = _decider_context(rec)
    edit = EditRecord(
        kind="set_round_wind",
        target="round",
        before=predicate_vector(rec, snap)["round"],
        after=None,
        params={"from": old, "to": bakaze},
        scalar_changes=[{"field": "bakaze", "from": old, "to": bakaze}],
        allowed_changes=[],
        expected_atoms={"count": 1, "kinds": ["meta"]},
    )
    snap_b, _ = replay(cf)
    if snap_b is not None:
        edit.after = predicate_vector(cf, snap_b)["round"]
    if not _validated(rec, cf, edit, engines):
        raise Infeasible(
            "the new round wind breaks a constraint (a wind tile in the decider's hand changes its value?)"
        )
    return cf, edit


def move_riichi(
    rec: Record,
    seat: int,
    delta: int,
    *,
    engines: Sequence[str] = ("library",),
) -> tuple[Record, EditRecord]:
    """Move the riichi declaration of ``seat`` by one own turn: ``+1`` later, ``-1`` earlier.

    Later: the seat was already tenpai and keeps the same hand; the next own turn (a tsumogiri after the
    riichi in the baseline) becomes the declaration.  Earlier: only possible when the declaration discard was a
    tsumogiri, i.e. the hand was already tenpai one turn before.  No other discard may change its tile.
    """
    if delta not in (-1, 1):
        raise ValueError("delta must be +1 or -1")
    snap, decider = _decider_context(rec)
    if not snap.riichi_declared[seat]:
        raise Infeasible("the seat has not declared riichi")
    discards = [i for i, ev in enumerate(rec.events) if ev["type"] == "dahai" and int(ev["actor"]) == seat]
    k_event = snap.riichi_event[seat]
    pos = discards.index(k_event)
    target_pos = pos + delta
    if target_pos < 0 or target_pos >= len(discards):
        raise Infeasible("the seat has no discard at the requested turn")
    new_event = discards[target_pos]
    cf = rec.copy()
    ev_list = cf.events
    # strip the old reach / reach_accepted markers
    old_reach = k_event - 1
    if ev_list[old_reach]["type"] != "reach":
        raise Infeasible("malformed record: no reach before the declaration discard")
    if delta > 0:
        for j in range(k_event + 1, new_event):
            if ev_list[j]["type"] in ("chi", "pon", "daiminkan", "ankan", "kakan"):
                raise Infeasible("a claim happens between the old and the new declaration")
    else:
        if not rec.events[k_event].get("tsumogiri", False):
            raise Infeasible(
                "the declaration discard was a tedashi: the hand was not tenpai one turn earlier"
            )
    # R's winning tiles must not appear in other seats' discards between the two declarations (no passed ron)
    hand_after = [t.tok for t in snap.hands[seat]]
    waits = set(waits_of_counts(counts34(hand_after)))
    lo, hi = sorted((k_event, new_event))
    for j in range(lo + 1, hi):
        e = rec.events[j]
        if e["type"] == "dahai" and int(e["actor"]) != seat and tok_type(e["pai"]) in waits:
            raise Infeasible("another seat discarded a winning tile of the riichi hand in between")
    new_events: list[dict] = []
    for j, e in enumerate(ev_list):
        if j == old_reach:
            continue
        if e["type"] == "reach_accepted" and int(e["actor"]) == seat:
            continue
        if j == new_event:
            new_events.append({"type": "reach", "actor": seat})
        new_events.append(e)
    cf.events = new_events
    # re-add reach_accepted right after the new declaration discard when the baseline had explicit ones
    had_accept = any(e["type"] == "reach_accepted" and int(e["actor"]) == seat for e in rec.events)
    if had_accept:
        out: list[dict] = []
        for j, e in enumerate(cf.events):
            out.append(e)
            if e["type"] == "dahai" and int(
                e["actor"]
            ) == seat and j > 0 and cf.events[j - 1]["type"] == "reach":
                out.append({"type": "reach_accepted", "actor": seat})
        cf.events = out
    before = snap.riichi_pond_index[seat]
    edit = EditRecord(
        kind="move_riichi",
        target="riichi_index",
        before=before,
        after=before + delta,
        params={"seat": seat, "delta": delta},
        timeline_changes=[
            {"event": "reach", "seat": seat, "from_discard": pos, "to_discard": target_pos},
        ],
        allowed_changes=["ippatsu", "safe_types", "safe_in_hand"],
        expected_atoms={"kinds": ["event_inserted", "event_deleted", "event_changed"]},
    )
    if not _validated(rec, cf, edit, engines):
        raise Infeasible("moving the declaration breaks a constraint")
    snap_b, _ = replay(cf)
    pa, pb = predicate_vector(rec, snap), predicate_vector(cf, snap_b)
    if pa["safe_in_hand"] != pb["safe_in_hand"]:
        raise Infeasible("moving the declaration changes which of the decider's tiles pass as safe")
    return cf, edit


# ---- neutral turns ---------------------------------------------------------------------


def _neutral_type_choices(rec: Record, seat: int, oya_after: int, banned: set[int]) -> list[int]:
    bakaze_index = "ESW".index(rec.meta["bakaze"]) if rec.meta["bakaze"] in "ESW" else 3
    yakuhai = {31, 32, 33, 27 + bakaze_index, 27 + seat_wind(seat, oya_after)}
    honors = [t for t in range(27, 31) if t not in yakuhai and t not in banned]
    terminals = [t for t in (0, 8, 9, 17, 18, 26) if t not in banned]
    others = [t for t in range(27) if t not in banned and t not in terminals]  # numbers far from the decider's tiles
    return honors + terminals + others


_WHERE_PRIORITY = {"live": 0, "dead": 1, "hand": 2}


def _prepend_attempt(
    rec: Record,
    snap: Snapshot,
    seats: Sequence[int],
    oya_after: int,
    rng: random.Random,
) -> tuple[Record, list[tuple[int, Located]]]:
    decider = rec.decider
    k = len(seats)
    if snap.kans:
        raise Infeasible("histories with kans are not supported by turn insertion")
    if snap.live_ptr > LIVE_WALL_SIZE - 2 * k:
        raise Infeasible("the live wall is nearly exhausted")
    banned = {tok_type(t.tok) for t in snap.hands[decider]}
    for meld in snap.melds[decider]:
        banned.update(tok_type(t.tok) for t in meld.tiles)
    for indicator in snap.dora_indicators:
        banned.add(tok_type(indicator))
        banned.add(dora_type_of_indicator(indicator))
    banned |= relevant_types(rec, snap, decider, reach=3)  # ukeire, neighbours and suji partners of the decider's tiles
    pool = [
        loc
        for loc in hidden_pool(rec, snap, decider)
        if not is_red(loc.token) and not (loc.where == "hand" and snap.riichi_declared[loc.seat])
    ]
    chosen: list[tuple[int, Located]] = []
    used: set[tuple] = set()
    used_types: set[int] = set()
    for seat in seats:
        options = _neutral_type_choices(rec, seat, oya_after, banned)
        rng.shuffle(options)
        options.sort(key=lambda t: t in used_types)
        picked = None
        for t in options:
            cands = [loc for loc in pool if tok_type(loc.token) == t and loc.origin not in used]
            if cands:
                best = min(_WHERE_PRIORITY[c.where] for c in cands)
                picked = rng.choice([c for c in cands if _WHERE_PRIORITY[c.where] == best])
                used_types.add(t)
                break
        if picked is None:
            raise Infeasible("no neutral hidden tile available for an inserted turn")
        used.add(picked.origin)
        chosen.append((seat, picked))
    tail_start = LIVE_WALL_SIZE - k
    borrowed_tail = {
        loc.origin[1] for _, loc in chosen if loc.origin[0] == "l" and loc.origin[1] >= tail_start
    }
    holes = [loc.origin for _, loc in chosen if not (loc.origin[0] == "l" and loc.origin[1] >= tail_start)]
    displaced = [rec.live_wall[i] for i in range(tail_start, LIVE_WALL_SIZE) if i not in borrowed_tail]
    if len(holes) != len(displaced):  # pragma: no cover - bookkeeping guard
        raise Infeasible("internal bookkeeping mismatch while re-homing displaced tail tiles")
    tmp = rec.copy()
    for origin, token in zip(holes, displaced):
        tmp.set_origin(origin, token)
    _rewrite_events(tmp, snap)
    cf = tmp.copy()
    cf.live_wall = [loc.token for _, loc in chosen] + tmp.live_wall[:tail_start]
    neutral: list[dict] = []
    for seat, loc in chosen:
        neutral.append({"type": "tsumo", "actor": seat, "pai": loc.token})
        neutral.append({"type": "dahai", "actor": seat, "pai": loc.token, "tsumogiri": True})
    cf.events = neutral + [dict(e) for e in tmp.events]
    return cf, chosen


def prepend_neutral_turns(
    rec: Record,
    seats: Sequence[int],
    *,
    new_oya: int | None = None,
    new_kyoku: int | None = None,
    kind: str = "prepend_neutral_turns",
    target: str = "turn_counts",
    allowed_changes: Sequence[str] = ("turn_counts", "live_remaining", "riichi_index"),
    engines: Sequence[str] = ("library",),
    seed: int = 0,
    tries: int = 30,
) -> tuple[Record, EditRecord]:
    """Insert one neutral tsumogiri turn per entry of ``seats`` before the first draw of the hand.

    The inserted turn draws a hidden honour/terminal tile that is unrelated to the decider (never one of its
    tile types, never a dora or an indicator type, never a yakuhai for the discarding seat) and throws it out
    at once, so every hand stays as it was.  ``new_oya`` / ``new_kyoku`` re-label the dealer (used by
    ``flip_dealer``; the inserted seats must then be the seats that move before the old dealer).
    """
    snap, _ = _decider_context(rec)
    oya_after = rec.oya if new_oya is None else new_oya
    rng = random.Random(seed)
    last: Exception | None = None
    before = predicate_vector(rec, snap)
    for _ in range(tries):
        try:
            cf, chosen = _prepend_attempt(rec, snap, seats, oya_after, rng)
        except Infeasible as exc:
            last = exc
            continue
        if new_oya is not None:
            cf.meta["oya"] = new_oya
        if new_kyoku is not None:
            cf.meta["kyoku"] = new_kyoku
        snap_b, violations = replay(cf)
        if violations or snap_b is None:
            last = Infeasible(f"inserted turns break the history: {violations[0] if violations else '?'}")
            continue
        after = predicate_vector(cf, snap_b)
        edit = EditRecord(
            kind=kind, target=target, before=before.get(target), after=after.get(target),
            params={"seats": list(seats), "new_oya": new_oya},
            relabels=[
                {
                    "origin": list(loc.origin), "from": loc.token,
                    "to": "(moved to the front of the live wall)"
                } for _,
                loc in chosen
            ],
            timeline_changes=[
                {"event": "neutral_turn", "seat": seat, "tile": loc.token} for seat, loc in chosen
            ],
            touched_types=sorted({tok_type(loc.token) for _, loc in chosen}),
            allowed_changes=list(allowed_changes),
            expected_atoms={"kinds": ["event_inserted", "event_deleted", "event_changed", "meta"]},
        )
        violations = check_state(cf, base=rec, edit=edit, engines=engines)
        if violations:
            last = Infeasible(f"inserted neutral turns break a constraint: {violations[0]}")
            continue
        return cf, edit
    raise Infeasible(f"no neutral insertion works ({last})")


def shift_turn(
    rec: Record, rounds: int, *, engines: Sequence[str] = ("library",), seed: int = 0
) -> tuple[Record, EditRecord]:
    """One neutral turn rotation (every seat discards one inert tsumogiri tile) is inserted ``rounds`` times.

    Every old discard now falls ``rounds`` turns later, so "the first six discards" of each pond are the inserted ones
    (``early_fives`` may change with the shift; no riichi seat reads them in the scenes this is used for).
    """
    if rounds < 1:
        raise ValueError("rounds must be >= 1")
    oya = rec.oya
    seats = [(oya + i) % 4 for i in range(4)] * rounds
    cf, edit = prepend_neutral_turns(
        rec,
        seats,
        kind="shift_turn",
        target="turn_counts",
        allowed_changes=["turn_counts", "live_remaining", "riichi_index", "safe_types", "early_fives"],
        engines=engines,
        seed=seed,
    )
    edit.params["rounds"] = rounds
    return cf, edit


def flip_dealer(
    rec: Record,
    *,
    subject: int | None = None,
    protect: Sequence[int] = (),
    engines: Sequence[str] = ("library",),
    seed: int = 0,
    keep_kyoku: bool = False,
) -> tuple[Record, EditRecord]:
    """The seat just before the dealer becomes dealer (one extra neutral first turn, dealer marker moves back).

    ``keep_kyoku`` keeps the round number (the position is the same table with the seat labels turned, so an
    all-last hand stays an all-last hand).

    Exactly two seats change dealer status: the old dealer (-> non-dealer) and the seat before it (-> dealer).
    ``subject`` (if given) must be one of the two, ``protect`` lists seats whose status must not change (the
    decider by default when it is not the subject).  Seat winds rotate, so the decider must hold no wind tile.
    """
    oya = rec.oya
    new_oya = (oya - 1) % 4
    kyoku = int(rec.meta["kyoku"])
    if kyoku < 2 and not keep_kyoku:
        raise Infeasible("kyoku 1 has no previous dealer inside the same round wind")
    decider = rec.decider
    protected = set(protect)
    if subject != decider:
        protected.add(decider)
    flipped = {oya, new_oya}
    if subject is not None and subject not in flipped:
        raise Infeasible("the subject seat's dealer status does not flip")
    if protected & flipped:
        raise Infeasible(f"seats {sorted(protected & flipped)} would change dealer status as well")
    snap, _ = _decider_context(rec)
    if any(tok_type(t.tok) in (27, 28, 29, 30) for t in snap.hands[decider]):
        raise Infeasible("the decider holds wind tiles: its seat wind changes with the dealer marker")
    cf, edit = prepend_neutral_turns(
        rec,
        [new_oya],
        new_oya=new_oya,
        new_kyoku=None if keep_kyoku else kyoku - 1,
        kind="flip_dealer",
        target="dealer",
        allowed_changes=["round", "seat_wind", "turn_counts", "live_remaining", "riichi_index"],
        engines=engines,
        seed=seed,
    )
    edit.params.update({"old_oya": oya, "new_oya": new_oya, "subject": subject, "keep_kyoku": keep_kyoku})
    edit.scalar_changes += [{"field": "oya", "from": oya, "to": new_oya}]
    if not keep_kyoku:
        edit.scalar_changes += [{"field": "kyoku", "from": kyoku, "to": kyoku - 1}]
    return cf, edit


def add_early_five(
    rec: Record,
    seat: int,
    suit: int,
    *,
    engines: Sequence[str] = ("library",),
    seed: int = 0,
) -> tuple[Record, EditRecord]:
    """One early hand-cut discard of ``seat`` (within its first six discards) becomes a five of ``suit`` (0 man, 1
    pin, 2 sou)."""
    snap, decider = _decider_context(rec)
    five = FIVE_TYPES[suit]
    if suit in predicate_vector(rec, snap)["early_fives"][seat]:
        raise Infeasible("the seat already cut an early five of that suit")
    keep = relevant_types(rec, snap, decider)
    if five in {tok_type(t.tok) for t in snap.hands[decider]}:
        raise Infeasible("the decider holds a five of that suit: the new discard would make it genbutsu")
    rng = random.Random(seed)
    indices = [
        i for i,
        p in enumerate(snap.ponds[seat][:6]) if p.called_by is None and not p.riichi and not p.tsumogiri
            and not is_red(p.tok) and tok_type(p.tok) not in keep
    ]
    last: Exception | None = None
    for i in _shuffled(indices, rng):
        try:
            cf, edit = retype_pond_tile(
                rec,
                seat,
                i,
                five,
                kind="add_early_five",
                target="early_fives",
                allowed_changes=["safe_types"],
                engines=engines,
                seed=rng.randrange(1 << 30),
                avoid_types=keep,
            )
        except Infeasible as exc:
            last = exc
            continue
        edit.before = predicate_vector(rec, snap)["early_fives"][seat]
        edit.after = predicate_vector(cf)["early_fives"][seat]
        edit.params.update({"seat": seat, "suit": suit})
        return cf, edit
    raise Infeasible(f"no early hand-cut discard can become that five ({last})")


def compose(
    rec: Record,
    steps: Sequence[Callable[[Record], tuple[Record, EditRecord]]],
    *,
    engines: Sequence[str] = ("library",),
) -> tuple[Record, EditRecord]:
    """Apply several single steps of the same kind one after the other (a dose of the same predicate).

    Each step is validated against its predecessor by the constructor; the sum is validated against ``rec``.
    """
    cur = rec
    edits: list[EditRecord] = []
    for step in steps:
        cur, edit = step(cur)
        edits.append(edit)
    first, last = edits[0], edits[-1]
    exp = {}
    if all("count" in e.expected_atoms for e in edits):
        counts = [e.expected_atoms["count"] for e in edits]
        exp["count_range"] = [max(counts), sum(counts)]  # repeated steps may touch the same public item twice
    kinds = sorted({k for e in edits for k in e.expected_atoms.get("kinds", [])})
    if kinds:
        exp["kinds"] = kinds
    merged = EditRecord(
        kind=f"{first.kind}_x{len(edits)}",
        target=first.target,
        before=first.before,
        after=last.after,
        params={"steps": [e.to_dict() for e in edits]},
        relabels=[r for e in edits for r in e.relabels],
        scalar_changes=[c for e in edits for c in e.scalar_changes],
        timeline_changes=[c for e in edits for c in e.timeline_changes],
        touched_types=sorted({t for e in edits for t in e.touched_types}),
        class_types=sorted({t for e in edits for t in e.class_types}),
        allowed_changes=sorted({a for e in edits for a in e.allowed_changes}),
        expected_atoms=exp,
    )
    violations = check_state(cur, base=rec, edit=merged, engines=engines)
    if violations:
        raise Infeasible(f"the combined edit breaks a constraint: {violations[0]}")
    return cur, merged


def make_tiles_safe(
    rec: Record,
    riichi_seat: int,
    tile_types: Sequence[int],
    *,
    engines: Sequence[str] = ("library",),
    seed: int = 0,
) -> tuple[Record, EditRecord]:
    """Several of the decider's tile types become genbutsu (the dose-response version of ``make_tile_safe``)."""
    steps = [
        (lambda r, t=t, k=k: make_tile_safe(r, riichi_seat, t, engines=engines, seed=seed + k))
        for k, t in enumerate(tile_types)
    ]
    return compose(rec, steps, engines=engines)


def adjust_visible_count_by(
    rec: Record,
    tile_type: int,
    delta: int,
    *,
    protect_seats: Sequence[int] = (),
    engines: Sequence[str] = ("library",),
    seed: int = 0,
) -> tuple[Record, EditRecord]:
    """``adjust_visible_count`` repeated ``abs(delta)`` times (one visible copy per step)."""
    step = 1 if delta > 0 else -1
    steps = [
        (
            lambda r,
            k=k: adjust_visible_count(
                r, tile_type, step, protect_seats=protect_seats, engines=engines, seed=seed + k
            )
        ) for k in range(abs(delta))
    ]
    return compose(rec, steps, engines=engines)


# --------------------------------------------------------------------------------------
# presentation helper
# --------------------------------------------------------------------------------------


def describe_state(rec: Record) -> dict:
    """Human-readable summary of the decision point (hand, discards, riichi, dora, points, turn)."""
    snap, violations = replay(rec)
    if snap is None:
        raise IllegalStateError(violations)
    seat = int(rec.decision["seat"])
    ponds = []
    for s in range(4):
        row = []
        for p in snap.ponds[s]:
            mark = p.tok
            if p.riichi:
                mark = f"[{mark}]"
            if p.tsumogiri:
                mark += "*"
            if p.called_by is not None:
                mark += f"(claimed by {p.called_by})"
            row.append(mark)
        ponds.append(" ".join(row))
    melds = [[f"{m.kind}:{format_tiles([t.tok for t in m.tiles])}" for m in snap.melds[s]] for s in range(4)]
    wind_names = "ESWN"
    return {
        "round": f"{rec.meta['bakaze']}{rec.meta['kyoku']} honba {rec.meta.get('honba', 0)} deposit {snap.kyotaku}",
        "oya": int(rec.meta["oya"]),
        "seat_winds": {s: wind_names[seat_wind(s, int(rec.meta["oya"]))] for s in range(4)},
        "decider": seat,
        "decision": rec.decision.get("kind", "discard"),
        "decider_hand": format_tiles([t.tok for t in snap.hands[seat]]),
        "ponds": ponds,
        "melds": melds,
        "riichi": {s: snap.riichi_pond_index[s] for s in range(4) if snap.riichi_declared[s]},
        "dora_indicators": [format_tiles([i]) for i in snap.dora_indicators],
        "scores": snap.scores,
        "discards_made": [len(p) for p in snap.ponds],
        "live_remaining": len(snap.live_remaining) - snap.kans,
    }
