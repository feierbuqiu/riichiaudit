"""Rule checks for edited discard piles.

Run these before feeding an engine any input in which discards were changed, hand cuts and tsumogiri were relabelled,
or a position was made up; anything that breaks the rules of the game raises ``RuleError``.  Events are mjai events of
one hand (kyoku), from ``start_kyoku`` to the moment of the decision.

    check_stream(events, seat)          the events obey the rules and show nothing that ``seat`` cannot see
    check_rewrite(before, after, seat, change)
                                        only the declared thing changed, and the tiles known safe against each riichi
                                        hand stayed exactly the same
    free_flags / flatten / redraw       which hand-cut / tsumogiri flags may change; make them all hand cuts; redraw
                                        them by a given rule
    words(events)                       the discard piles as text, for reading a few by eye

Some converters do not record the dealer's first draw, so that the dealer's first discard can never honestly be marked
tsumogiri.  Pass ``dealer_first_hand_cut=True`` for such logs.
"""

from __future__ import annotations

from collections import Counter

FIELDS = {
    "start_kyoku": {"bakaze", "dora_marker", "kyoku", "honba", "kyotaku", "oya", "scores", "tehais"},
    "tsumo": {"actor", "pai"},
    "dahai": {"actor", "pai", "tsumogiri"},
    "reach": {"actor"},
    "reach_accepted": {"actor", "deltas", "scores"},
    "chi": {"actor", "target", "pai", "consumed"},
    "pon": {"actor", "target", "pai", "consumed"},
    "daiminkan": {"actor", "target", "pai", "consumed"},
    "ankan": {"actor", "consumed"},
    "kakan": {"actor", "pai", "consumed"},
    "dora": {"dora_marker"},
}
HONOR = {"E": 0, "S": 1, "W": 2, "N": 3, "P": 4, "F": 5, "C": 6}


class RuleError(ValueError):
    """The record or the rewritten input breaks the rules, or shows something that could not be seen."""


def need(ok, why):
    if not ok:
        raise RuleError(why)


def kind(tile: str) -> int:
    """Kind 0-33 of an mjai tile name; red fives count as fives."""
    return HONOR[tile] + 27 if tile in HONOR else "mps".index(tile[1]) * 9 + int(tile[0]) - 1


def check_stream(events, seat=None, *, dealer_first_hand_cut=False):
    """With ``seat`` the events are checked as that player sees them: the others' starting hands and draws must be "?".
    Without it only the public part is checked."""
    need(events and events[0]["type"] == "start_kyoku", "the events must start at the beginning of a hand")
    seen, red = Counter(), Counter()
    riichi, declaring, melds = set(), set(), Counter()
    called = None
    turn = None
    river = {a: [] for a in range(4)}

    def show(tile):
        seen[kind(tile)] += 1
        need(seen[kind(tile)] <= 4, "a fifth copy is visible: " + tile)
        if tile.endswith("r"):
            red[tile] += 1
            need(red[tile] <= 1, "the same red five appears twice: " + tile)

    for n, e in enumerate(events):
        t, a = e["type"], e.get("actor")
        need(t in FIELDS, "unknown event, or an event after the decision: " + t)
        extra = set(e) - FIELDS[t] - {"type"}
        need(not extra, "unexpected fields: %s" % sorted(extra))
        need(a is None or a in range(4), "no such seat")
        need(t != "start_kyoku" or n == 0, "events of another hand are mixed in")
        if called is not None:
            need(t == "dahai" and a == called and e["tsumogiri"] is False,
                 "the discard after a chi or pon must be a hand cut")
        if turn is not None and called is None:
            need(a == turn and t in ("dahai", "reach", "ankan", "kakan"), "after a draw the drawing player must act")
        if t == "start_kyoku":
            show(e["dora_marker"])
            if seat is not None:
                need(all(x == "?" for s, h in enumerate(e["tehais"]) if s != seat for x in h),
                     "another player's starting hand is visible")
                for x in e["tehais"][seat]:
                    show(x)
        elif t == "tsumo":
            turn = a
            if seat is not None:
                need(a == seat or e["pai"] == "?", "another player's draw is visible")
                if a == seat:
                    show(e["pai"])
        elif t == "reach":
            need(turn == a or (n == 1 and a == events[0]["oya"]), "riichi declared without a draw")
            need(a not in riichi and a not in declaring and not melds[a], "riichi twice, or riichi with an open meld")
            declaring.add(a)
        elif t == "reach_accepted":
            need(a in declaring, "riichi accepted without a declaration")
            declaring.discard(a)
            riichi.add(a)
        elif t == "dahai":
            need(isinstance(e["tsumogiri"], bool), "the tsumogiri flag is not a boolean")
            need(a not in riichi or e["tsumogiri"], "after riichi only the drawn tile may be discarded")
            if dealer_first_hand_cut:
                need(a != events[0]["oya"] or river[a] or melds[a] or not e["tsumogiri"],
                     "these logs have no draw before the dealer's first discard, so it cannot be tsumogiri")
            called = turn = None
            river[a].append(e["pai"])
            if a != seat:
                show(e["pai"])
        elif t in ("chi", "pon", "daiminkan"):
            v = e["target"]
            need(v != a and river[v] and river[v][-1] == e["pai"],
                 "the claimed tile is not the last discard of that player")
            need(a not in riichi, "no claims after riichi")
            melds[a] += 1
            called = a if t != "daiminkan" else None
            turn = None
            if a != seat:
                for x in e["consumed"]:
                    show(x)
        elif t in ("ankan", "kakan"):
            need(turn == a, "a kan needs a draw first")
            turn = None
            if a != seat:
                for x in (e["consumed"] if t == "ankan" else [e["pai"]]):
                    show(x)
        elif t == "dora":
            show(e["dora_marker"])
    return dict(events=len(events), discards=sum(map(len, river.values())), riichi=len(riichi | declaring))


def genbutsu(events):
    """For each player in riichi: the tiles safe against them (their own discards plus everything discarded after the
    riichi tile)."""
    river = {a: set() for a in range(4)}
    out = {}
    wait = set()
    for e in events:
        if e["type"] == "reach":
            wait.add(e["actor"])
        elif e["type"] == "dahai":
            a, k = e["actor"], kind(e["pai"])
            river[a].add(k)
            for r in out:
                out[r].add(k)
            if a in wait:
                wait.discard(a)
                out[a] = set(river[a])
    return out


def free_flags(events, seat, *, dealer_first_hand_cut=False):
    """Event numbers of the other players' discards whose tsumogiri flag may change: not the riichi tile or anything
    after it, not the discard after a chi or pon, and (with ``dealer_first_hand_cut``) not the dealer's first
    discard."""
    locked, called, out = set(), set(), []
    first = events[0]["oya"] if dealer_first_hand_cut else None
    for n, e in enumerate(events):
        t, a = e["type"], e.get("actor")
        if t == "reach":
            locked.add(a)
        elif t in ("chi", "pon"):
            called.add(a)
        elif t == "dahai":
            if a != seat and a not in locked and a not in called and a != first:
                out.append(n)
            called.discard(a)
            first = None if a == first else first
    return out


def flatten(events, seat, **options):
    """Every free flag written as a hand cut."""
    out = list(events)
    for n in free_flags(events, seat, **options):
        if out[n]["tsumogiri"]:
            out[n] = dict(out[n], tsumogiri=False)
    return out


def redraw(events, seat, tsumogiri, **options):
    """``tsumogiri(event number, event, which discard of that player, has an open meld)`` gives the new flag; it must
    give the same answer every time for the same discard."""
    out = list(events)
    free = set(free_flags(events, seat, **options))
    turn, melds = Counter(), Counter()
    for n, e in enumerate(events):
        if e["type"] in ("chi", "pon", "daiminkan"):
            melds[e["actor"]] += 1
        elif e["type"] == "dahai":
            turn[e["actor"]] += 1
            if n in free:
                out[n] = dict(e, tsumogiri=bool(tsumogiri(n, e, turn[e["actor"]], melds[e["actor"]] > 0)))
    return out


def check_rewrite(before, after, seat, change, **options):
    """``change="flags"``: only free tsumogiri flags differ.  ``change="order"``: only tiles of the same player moved to
    other places (with their flags); the riichi tile, the discard after a claim and claimed tiles stay.  Returns the
    number of changed events."""
    check_stream(before, seat, **options)
    check_stream(after, seat, **options)
    need(change in ("flags", "order"), "say what is allowed to change")
    need(len(before) == len(after), "events were added or removed")
    need(genbutsu(before) == genbutsu(after), "the safe tiles against a riichi hand changed")
    free = set(free_flags(before, seat, **options))
    moved = [n for n, (x, y) in enumerate(zip(before, after)) if x != y]
    for n in moved:
        x, y = before[n], after[n]
        need(x["type"] == y["type"] == "dahai" and x["actor"] == y["actor"] != seat,
             "event %d must not change" % n)
        if change == "flags":
            need(n in free and dict(x, tsumogiri=y["tsumogiri"]) == y,
                 "event %d: a locked flag changed, or more than the flag" % n)
        else:
            nxt = before[n + 1]["type"] if n + 1 < len(before) else ""
            need(n in free and nxt not in ("chi", "pon", "daiminkan"),
                 "event %d: the riichi tile, the discard after a claim or a claimed tile moved" % n)
    if change == "order":
        for a in range(4):
            def bag(events, a=a):
                return Counter((e["pai"], e["tsumogiri"]) for n,
                               e in enumerate(events) if n in moved and e["actor"] == a)

            need(bag(before) == bag(after), "the moved tiles are not the same")
    return len(moved)


def words(events):
    """The four discard piles as text: [..] tsumogiri, * the riichi tile, (chi) / (pon) / (kan) claims."""
    out = {a: [] for a in range(4)}
    declare = set()
    for e in events:
        t, a = e["type"], e.get("actor")
        if t == "reach":
            declare.add(a)
        elif t in ("chi", "pon", "daiminkan", "ankan", "kakan"):
            out[a].append({"chi": "(chi)", "pon": "(pon)"}.get(t, "(kan)"))
        elif t == "dahai":
            tile = e["pai"]
            out[a].append(("*" if a in declare else "") + ("[%s]" % tile if e["tsumogiri"] else tile))
            declare.discard(a)
    return {a: " ".join(v) for a, v in out.items()}
