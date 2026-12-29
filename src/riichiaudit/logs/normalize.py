"""Repair mjai game logs written by some converters, and remove player names.

Two layouts are accepted: A, where every player starts with 13 tiles, and B, where the dealer starts with 14.  The
output is a layout A stream that keeps all 136 tiles accounted for, with the players renamed P0 to P3.  The dealer's
first discard counts as discarded from the hand (the dealer starts with 14 tiles, there is no drawn tile to throw).
In layout B the known faults of such converters are also repaired:

1. the dealer's fourteenth starting tile becomes an opening draw;
2. an extended quad written as a concealed quad, and the reverse, are told apart from the hand and the earlier triplet;
3. a chi, pon or claimed quad gets its ``target`` from the discard just before it;
4. a win by robbing a kan gets the kan's player as ``target``;
5. a ``reach_accepted`` written just before a ron on the riichi tile is dropped;
6. the point changes of wins and draws are recovered from the next hand's starting scores (not for a game's last hand).

``normalize_game`` returns the events and a small audit record, and raises ``ValueError`` when tiles do not add up.
"""

from __future__ import annotations

from collections import Counter
from typing import Any


def _base_tile(tile: str) -> str:
    return tile[:-1] if tile.endswith("r") else tile


def detect_stream_format(events: list[dict[str, Any]]) -> str:
    """'B' if the dealer starts with 14 tiles (layout B), else 'A'."""
    for ev in events:
        if ev.get("type") == "start_kyoku":
            oya = ev["oya"]
            tehais = ev["tehais"]
            if len(tehais) != 4:
                raise ValueError(f"not_4_players:{len(tehais)}")
            if len(tehais[oya]) == 14:
                return "B"
            if len(tehais[oya]) == 13:
                return "A"
            raise ValueError(f"unexpected_oya_tehai_len:{len(tehais[oya])}")
    raise ValueError("no_start_kyoku")


def _split_kyokus(events: list[dict[str, Any]]) -> list[list[dict[str, Any]]]:
    kyokus: list[list[dict[str, Any]]] = []
    cur: list[dict[str, Any]] | None = None
    for ev in events:
        t = ev.get("type")
        if t == "start_kyoku":
            if cur is not None:
                raise ValueError("open_kyoku_before_start")
            cur = [ev]
        elif t == "end_kyoku":
            if cur is None:
                raise ValueError("end_kyoku_without_start")
            cur.append(ev)
            kyokus.append(cur)
            cur = None
        elif cur is not None:
            cur.append(ev)
    if cur is not None:
        raise ValueError("unclosed_kyoku")
    return kyokus


def normalize_game(
    events: list[dict[str, Any]],
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    """One game as standard mjai events, plus audit metadata.

    Raises ValueError if the game violates structural or hand-conservation invariants.
    """
    fmt = detect_stream_format(events)
    kyokus = _split_kyokus(events)
    if not kyokus:
        raise ValueError("no_kyoku")

    out: list[dict[str, Any]] = [
        {"type": "start_game", "names": ["P0", "P1", "P2", "P3"], "kyoku_first": 0, "aka_flag": True}
    ]
    has_kan_list: list[bool] = []
    deltas_missing_list: list[bool] = []
    triple_ron_count = 0
    kakan_swapped = 0
    ankan_swapped = 0
    spurious_reach_dropped = 0
    chankan_fixed = 0

    n_kyoku = len(kyokus)
    for k_idx, k_evs in enumerate(kyokus):
        opening = k_evs[0]
        oya = opening["oya"]
        next_scores = kyokus[k_idx + 1][0]["scores"] if k_idx + 1 < n_kyoku else None

        # copy the starting hands and turn the dealer's 14 tiles into 13 and a draw
        tehais = [list(h) for h in opening["tehais"]]
        new_opening = {
            "type": "start_kyoku",
            "bakaze": opening["bakaze"],
            "dora_marker": opening["dora_marker"],
            "kyoku": opening["kyoku"],
            "honba": opening["honba"],
            "kyotaku": opening["kyotaku"],
            "oya": oya,
            "scores": list(opening["scores"]),
            "tehais": tehais,
        }

        k_out: list[dict[str, Any]] = [new_opening]
        if fmt == "B":
            if len(tehais[oya]) != 14 or any(len(tehais[s]) != 13 for s in range(4) if s != oya):
                raise ValueError(f"bad_format_b_tehais:{[len(h) for h in tehais]}")
            dealer_14th = tehais[oya].pop()
            k_out.append({"type": "tsumo", "actor": oya, "pai": dealer_14th})
        else:
            if any(len(tehais[s]) != 13 for s in range(4)):
                raise ValueError(f"bad_format_a_tehais:{[len(h) for h in tehais]}")

        # live state: tile conservation and the repairs of layout B
        hands = [Counter(h) for h in tehais]
        if fmt == "B":
            hands[oya][dealer_14th] += 1
        pons: dict[tuple[int, str], list[str]] = {}  # (actor, base) -> [called, c0, c1]
        dealer_discarded = False
        last_dahai_actor: int | None = None
        last_dahai_pai: str | None = None
        last_kan_actor: int | None = None
        after_kan_before_draw = False
        has_kan = False
        accepted_riichi: set[int] = set()
        horas_in_kyoku = 0

        body = k_evs[1:-1]  # exclude start_kyoku and end_kyoku
        m = len(body)
        for j, ev in enumerate(body):
            t = ev["type"]

            if t == "tsumo":
                a, p = ev["actor"], ev["pai"]
                hands[a][p] += 1
                after_kan_before_draw = False
                k_out.append({"type": "tsumo", "actor": a, "pai": p})

            elif t == "reach":
                k_out.append({"type": "reach", "actor": ev["actor"]})

            elif t == "dahai":
                a, p = ev["actor"], ev["pai"]
                if hands[a][p] <= 0:
                    raise ValueError(f"dahai_not_in_hand:k={k_idx},a={a},p={p}")
                hands[a][p] -= 1
                tsumogiri = bool(ev.get("tsumogiri", False))
                if a == oya and not dealer_discarded:
                    # the dealer starts with 14 tiles: the first discard is from the hand
                    tsumogiri = False
                    dealer_discarded = True
                last_dahai_actor = a
                last_dahai_pai = p
                after_kan_before_draw = False
                k_out.append({"type": "dahai", "actor": a, "pai": p, "tsumogiri": tsumogiri})

            elif t == "reach_accepted":
                a = ev["actor"]
                if fmt == "B":
                    # a win on the riichi tile: the reach_accepted written before it is spurious
                    nxt = body[j + 1] if j + 1 < m else None
                    if nxt is not None and nxt["type"] == "hora" and nxt["actor"] != a and nxt["target"] == a:
                        spurious_reach_dropped += 1
                        continue
                accepted_riichi.add(a)
                k_out.append({"type": "reach_accepted", "actor": a})

            elif t in ("chi", "pon", "daiminkan"):
                a, p = ev["actor"], ev["pai"]
                consumed = list(ev["consumed"])
                for c in consumed:
                    if hands[a][c] <= 0:
                        raise ValueError(f"{t}_not_in_hand:k={k_idx},a={a},c={c}")
                    hands[a][c] -= 1
                if fmt == "B":
                    if last_dahai_actor is None or last_dahai_actor == a or last_dahai_pai != p:
                        raise ValueError(f"{t}_prev_dahai_mismatch:k={k_idx},a={a},p={p}")
                    target = last_dahai_actor
                else:
                    target = ev["target"]
                if t == "pon":
                    pons[(a, _base_tile(p))] = [p, *consumed]
                if t == "daiminkan":
                    has_kan = True
                    last_kan_actor = a
                    after_kan_before_draw = True
                else:
                    after_kan_before_draw = False
                k_out.append({"type": t, "actor": a, "target": target, "pai": p, "consumed": consumed})

            elif t == "ankan":
                has_kan = True
                a = ev["actor"]
                consumed = list(ev["consumed"])
                base = _base_tile(consumed[0])
                in_hand = hands[a][base] + hands[a][base + "r"]
                if fmt == "B" and (a, base) in pons and in_hand == 1:
                    # an extended quad written as a concealed quad
                    prior = pons.pop((a, base))
                    added = (base + "r") if hands[a][base + "r"] > 0 else base
                    hands[a][added] -= 1
                    kakan_swapped += 1
                    last_kan_actor = a
                    after_kan_before_draw = True
                    k_out.append({"type": "kakan", "actor": a, "pai": added, "consumed": prior})
                else:
                    for c in consumed:
                        if hands[a][c] <= 0:
                            raise ValueError(f"ankan_not_in_hand:k={k_idx},a={a},c={c}")
                        hands[a][c] -= 1
                    last_kan_actor = a
                    after_kan_before_draw = True
                    k_out.append({"type": "ankan", "actor": a, "consumed": consumed})

            elif t == "kakan":
                has_kan = True
                a, p = ev["actor"], ev["pai"]
                base = _base_tile(p)
                in_hand = hands[a][base] + hands[a][base + "r"]
                if fmt == "B" and (a, base) not in pons and in_hand == 4:
                    # a concealed quad written as an extended quad
                    tiles4: list[str] = []
                    if hands[a][base + "r"] > 0:
                        tiles4.extend([base + "r"] * hands[a][base + "r"])
                        hands[a][base + "r"] = 0
                    if hands[a][base] > 0:
                        tiles4.extend([base] * hands[a][base])
                        hands[a][base] = 0
                    if len(tiles4) != 4:
                        raise ValueError(f"kakan_as_ankan_bad_count:k={k_idx},a={a},n={len(tiles4)}")
                    ankan_swapped += 1
                    last_kan_actor = a
                    after_kan_before_draw = True
                    k_out.append({"type": "ankan", "actor": a, "consumed": tiles4})
                else:
                    if hands[a][p] <= 0:
                        raise ValueError(f"kakan_not_in_hand:k={k_idx},a={a},p={p}")
                    hands[a][p] -= 1
                    consumed = list(ev["consumed"]) if "consumed" in ev else pons.pop((a, base))
                    pons.pop((a, base), None)
                    last_kan_actor = a
                    after_kan_before_draw = True
                    k_out.append({"type": "kakan", "actor": a, "pai": p, "consumed": consumed})

            elif t == "dora":
                k_out.append({"type": "dora", "dora_marker": ev["dora_marker"]})

            elif t == "hora":
                horas_in_kyoku += 1
                a = ev["actor"]
                target = ev["target"]
                if fmt == "B" and after_kan_before_draw and a != last_kan_actor and target != last_kan_actor:
                    # robbing a kan: the target is left over from the earlier discard
                    target = last_kan_actor
                    chankan_fixed += 1
                if fmt == "A":
                    k_out.append({
                        "type": "hora",
                        "actor": a,
                        "target": target,
                        "deltas": list(ev["deltas"]),
                        "ura_markers": list(ev.get("ura_markers") or []),
                    })
                else:
                    # placeholder, filled in below once every win of the hand is known, so that two or three wins on one
                    # discard are split exactly
                    k_out.append({
                        "type": "hora",
                        "actor": a,
                        "target": target,
                        "deltas": [0, 0, 0, 0],
                        "ura_markers": [],
                    })

            elif t == "ryukyoku":
                if fmt == "A":
                    k_out.append({"type": "ryukyoku", "deltas": list(ev["deltas"])})
                else:
                    if next_scores is not None:
                        deltas = [
                            next_scores[s] - opening["scores"][s] + (1000 if s in accepted_riichi else 0)
                            for s in range(4)
                        ]
                    else:
                        deltas = [0, 0, 0, 0]
                    k_out.append({"type": "ryukyoku", "deltas": deltas})

            else:
                raise ValueError(f"unknown_event_type:{t}")

        # layout B: the point changes of the wins (one, two or three winners), except in the last hand of a game
        if fmt == "B" and horas_in_kyoku > 0 and next_scores is not None:
            tot = [
                next_scores[s] - opening["scores"][s] + (1000 if s in accepted_riichi else 0)
                for s in range(4)
            ]
            hora_evs = [e for e in k_out if e["type"] == "hora"]
            if len(hora_evs) == 1:
                hora_evs[0]["deltas"] = tot
            else:
                # two or three winners: the first takes all the riichi sticks and counters, the others exactly their own
                # change
                kyotaku_pts = 1000 * (opening["kyotaku"] + len(accepted_riichi))
                for h_i, h_ev in enumerate(hora_evs):
                    wa, wt = h_ev["actor"], h_ev["target"]
                    d = [0, 0, 0, 0]
                    gain = tot[wa]
                    d[wa] = gain
                    d[wt] = -(gain - kyotaku_pts) if h_i == 0 else -gain
                    h_ev["deltas"] = d

        if horas_in_kyoku >= 3:
            triple_ron_count += 1
        k_out.append({"type": "end_kyoku"})
        out.extend(k_out)
        has_kan_list.append(has_kan)
        deltas_missing_list.append(fmt == "B" and next_scores is None)

    out.append({"type": "end_game"})
    meta = {
        "stream_format": fmt,
        "kyoku_count": n_kyoku,
        "has_kan_kyokus": sum(has_kan_list),
        "has_kan_mask": "".join("1" if x else "0" for x in has_kan_list),
        "deltas_missing_last": bool(deltas_missing_list[-1]),
        "triple_ron_kyokus": triple_ron_count,
        "kakan_swapped": kakan_swapped,
        "ankan_swapped": ankan_swapped,
        "spurious_reach_dropped": spurious_reach_dropped,
        "chankan_fixed": chankan_fixed,
    }
    return out, meta
