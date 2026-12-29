"""Make the record tables of the recounts from mjai game logs.

    python -m riichiaudit.recounts.tables --logs DIR_OR_ZIP --out DIR
    python -m riichiaudit.recounts.tsumogiri_run --base DIR              # and the other recounts in the same way

The logs are mjai events with every tile visible, one file per game: ``.jsonl``, ``.jsonl.gz`` or a JSON list, in a
folder or a zip.  The public records of the RiichiLab ladder (<https://riichi.dev>) have this form.  Several collections
can be given, for example two rooms: ``--logs one.zip two.zip --source one two``; the recounts report each of them on
its own.

``recounts/README.md`` describes the four tables.  Every game gets ``split = "test"``, so that all of them are counted.
Games of three players and games that contradict themselves are left out and reported.  Needs ``mahjong``, ``riichienv``
and ``pyarrow``: ``pip install -e ".[recounts,logs]"``.
"""

from __future__ import annotations

import argparse
import itertools
import shutil
from collections import Counter
from functools import lru_cache
from pathlib import Path

import pyarrow as pa
import pyarrow.parquet as pq
from riichienv._riichienv import Conditions, HandEvaluator

from riichiaudit.logs import files
from riichiaudit.logs.board import Board, ReplayError
from riichiaudit.logs.corpus.evcore import shape_and_waits
from riichiaudit.logs.decision_replay import rounds_in_game
from riichiaudit.logs.features import WINDS, physical_variants, score_evaluator
from riichiaudit.recounts import common as C
from riichiaudit.tiles.codes import BASE, TILE_ID, base_counts, iter_bits
from riichiaudit.tiles.shape import wait_shapes

RIVER = 32                                       # places per river; no player discards more often
MARKERS = 5
DRAW, REPLACEMENT, CHI, PON = range(4)           # what precedes a discard (d_pre_kind)
TSUMOGIRI, DECLARATION, CLAIMED, AFTER_RIICHI = 1, 2, 4, 8                    # river_flag, added together
MELD_CODE = {"chi": 1, "pon": 2, "daiminkan": 3, "kakan": 4, "ankan": 5}
UNFINISHED = "hands without end_kyoku (the other hands of these games are used)"

i8, i16, i32, u8, u64, yes, text = pa.int8(), pa.int16(), pa.int32(), pa.uint8(), pa.uint64(), pa.bool_(), pa.string()
GAME = {"game_id": text, "source": text, "split": text}
RIVERS = {"dora_markers": pa.list_(i8, MARKERS), "river_len": pa.list_(u8, 4), "river_tile": pa.list_(i8, 4 * RIVER),
          "river_flag": pa.list_(u8, 4 * RIVER), "public_seen_n34": pa.list_(u8, 34)}
SCHEMAS = {
    "seat_history": pa.schema({
        **GAME, "kyoku_idx": i16, "seat": i8, "deal_hand_n34": pa.list_(u8, 34), "deal_shanten": i8,
        "d_event_idx": pa.list_(i32), "d_tile": pa.list_(i8), "d_tsumogiri": pa.list_(yes),
        "d_riichi_decl": pa.list_(yes), "d_pre_kind": pa.list_(i8), "d_in_tile": pa.list_(i8),
        "d_in_event_idx": pa.list_(i32), "d_hand_n34": pa.list_(pa.list_(u8, 34)),
        "d_shanten": pa.list_(i8), "d_tenpai": pa.list_(yes), "d_n_open_melds": pa.list_(i8),
        "m_event_idx": pa.list_(i32), "m_kind": pa.list_(text), "m_tiles": pa.list_(pa.list_(i8, 4)),
        "m_called_tile": pa.list_(i8), "m_called_discard_idx": pa.list_(i32),
        "riichi_accepted": yes, "riichi_accept_event_idx": i32, "result_type": text, "dealt_in": yes}),
    "riichi_samples": pa.schema({
        **GAME, "kyoku_idx": i16, "seat": i8, "is_first_riichi": yes, "accept_event_idx": i32, "decl_tsumogiri": yes,
        **RIVERS, "melds_n": pa.list_(u8, 4), "hand13_n34": pa.list_(u8, 34), "wait_mask": u64, "furiten": yes,
        "wait_class": text, "good_shape": yes}),
    "open_samples": pa.schema({
        **GAME, "kyoku_idx": i16, "discard_event_idx": i32, "seat": i8, "seat_wind": i8, "round_wind": i8,
        "is_dealer": yes, "after_call": yes,
        "discard_tsumogiri": yes, "n_open_melds": i8, "n_riichi_others": i8, "is_tenpai": yes, "n_markers": i8,
        **RIVERS, "melds": pa.list_(i8, 128), "hand_n34": pa.list_(u8, 34), "yaku_ron_mask": u64, "furiten": yes,
        "ron_pay": pa.list_(i32, 34)}),
    "kyoku_summary": pa.schema({"game_id": text, "kyoku_idx": i16, "opening_dora": i8}),
}
PER_DISCARD = [name for name in SCHEMAS["seat_history"].names if name.startswith("d_")]
PER_MELD = [name for name in SCHEMAS["seat_history"].names if name.startswith("m_")]


@lru_cache(maxsize=100_000)
def ron_points(hand: tuple, melds: tuple, waits: int, markers: tuple, seat_wind: int, round_wind: int,
               last_tile: bool) -> tuple[int, ...]:
    """Per kind: the points of a win by ron on a waiting tile, without honba and riichi sticks; 0 without a yaku.  The
    winning five is an ordinary one if there is one left.  Yakuman are counted as on Mahjong Soul, some of them
    double."""
    held, fixed, ids = score_evaluator(hand, melds)
    situation = Conditions(houtei=last_tile, player_wind=WINDS[seat_wind], round_wind=WINDS[round_wind])
    points = [0] * 34
    for kind in iter_bits(waits):
        tile = next((ids[v] for v in physical_variants(kind) if ids[v] is not None), None)
        if tile is None:
            continue
        value = HandEvaluator([*held, tile], fixed).calc(tile, [4 * BASE[m] for m in markers], [], situation)
        if value.is_win:
            points[kind] = value.ron_agari
    return tuple(points)


def rivers(board: Board, claimed: set[int]) -> dict:
    """The table as everyone sees it at this moment."""
    tiles, flags = [], []
    for river in board.river:
        tiles += [d.tile for d in river] + [-1] * (RIVER - len(river))
        flags += [TSUMOGIRI * bool(d.tsumogiri) | DECLARATION * d.declared | CLAIMED * (d.index in claimed)
                  | AFTER_RIICHI * d.after_acceptance for d in river] + [0] * (RIVER - len(river))
    seen = list(board.public[:34])
    for red, count in enumerate(board.public[34:], 34):
        seen[BASE[red]] += count
    return {"dora_markers": board.markers + [-1] * (MARKERS - len(board.markers)),
            "river_len": [len(river) for river in board.river], "river_tile": tiles, "river_flag": flags,
            "public_seen_n34": seen}


def meld_grid(board: Board) -> list[int]:
    """4 seats x 4 melds x 8 numbers: the kind of the meld, its tiles, and three numbers that the recounts do not
    use."""
    out = []
    for melds in board.melds:
        for m in melds:
            out += [MELD_CODE[m.kind], *m.tiles, *[-1] * (4 - len(m.tiles)), -1, -1, -1]
        out += [0, *[-1] * 7] * (4 - len(melds))
    return out


def hand_tables(game: dict, number: int, events: list[tuple[int, dict]]) -> dict[str, list[dict]]:
    """The rows of one hand (kyoku) for the four tables."""
    opening = events[0][1]
    board = Board.open(opening, 0)
    hands = [[TILE_ID[t] for t in tiles] for tiles in opening["tehais"]]
    seats = [{**game, "kyoku_idx": number, "seat": s, "deal_hand_n34": base_counts(hand),
              "deal_shanten": shape_and_waits(bytes(base_counts(hand)), 0)[0], "riichi_accepted": False,
              "riichi_accept_event_idx": None, "dealt_in": False, **{k: [] for k in PER_DISCARD + PER_MELD}}
             for s, hand in enumerate(hands)]
    riichi_rows, open_rows, declared = [], [], {}
    claimed: set[int] = set()
    came, after_quad, result = (DRAW, -1, -1), False, None
    events = iter(events[1:])
    following = next(events)
    while following is not None:
        (index, e), following = following, next(events, None)
        kind, seat = e["type"], e.get("actor")
        if kind == "tsumo":
            hands[seat].append(TILE_ID[e["pai"]])
            board.draws_left -= 1
            came, after_quad = (REPLACEMENT if after_quad else DRAW, TILE_ID[e["pai"]], index), False
        elif kind == "reach":
            board.pending_reach = seat
        elif kind == "dora":
            board.register_marker(TILE_ID[e["dora_marker"]])
        elif kind == "reach_accepted":
            board.accept_riichi(seat)
            seats[seat].update(riichi_accepted=True, riichi_accept_event_idx=index)
            riichi_rows.append({**declared[seat], "accept_event_idx": index})
        elif kind == "dahai":
            hands[seat].remove(TILE_ID[e["pai"]])
            discard = board.discard(index, e)
            while following and following[1]["type"] == "dora":        # turned up before anybody responds
                board.register_marker(TILE_ID[following[1]["dora_marker"]])
                following = next(events, None)
            counts, melds = base_counts(hands[seat]), board.melds[seat]
            opened = sum(m.kind != "ankan" for m in melds)
            shanten, waits = shape_and_waits(bytes(counts), len(melds))
            waits = waits if shanten == 0 else 0
            furiten = bool(waits & board.river_types[seat]) if shanten == 0 else None
            values = (index, discard.tile, discard.tsumogiri, discard.declared, *came, counts, shanten, shanten == 0,
                      opened)
            for name, value in zip(PER_DISCARD, values, strict=True):
                seats[seat][name].append(value)
            if discard.declared:
                shape, _, good = wait_shapes(bytes(counts), len(melds), waits)
                declared[seat] = {
                    **game, "kyoku_idx": number, "seat": seat, "is_first_riichi": not board.reached,
                    "decl_tsumogiri": discard.tsumogiri, **rivers(board, claimed),
                    "melds_n": [len(m) for m in board.melds], "hand13_n34": counts, "wait_mask": waits,
                    "furiten": furiten, "wait_class": shape, "good_shape": good}
            elif opened and seat not in board.reached:
                wind = (seat - board.dealer) % 4
                points = ron_points(tuple(sorted(hands[seat])), tuple(melds), waits, tuple(board.markers), wind,
                                    board.wind, board.draws_left == 0) if waits else (0,) * 34
                open_rows.append({
                    **game, "kyoku_idx": number, "discard_event_idx": index, "seat": seat, "seat_wind": wind,
                    "round_wind": board.wind, "is_dealer": wind == 0, "after_call": came[0] in (CHI, PON),
                    "discard_tsumogiri": discard.tsumogiri,
                    "n_open_melds": opened, "n_riichi_others": len(board.reached), "is_tenpai": shanten == 0,
                    "n_markers": len(board.markers), **rivers(board, claimed), "melds": meld_grid(board),
                    "hand_n34": counts, "yaku_ron_mask": sum(1 << k for k, v in enumerate(points) if v),
                    "furiten": furiten, "ron_pay": points})
        elif kind in MELD_CODE:
            taken = board.offer.index if kind in ("chi", "pon", "daiminkan") else -1
            claimed.add(taken)
            for tile in board.apply_call(e):
                hands[seat].remove(tile)
            if kind in ("chi", "pon"):
                came = (CHI if kind == "chi" else PON, TILE_ID[e["pai"]], index)
            else:
                after_quad = True
            meld = next(m for m in reversed(board.melds[seat])
                        if m.kind == kind and (kind != "kakan" or BASE[m.tiles[0]] == BASE[TILE_ID[e["pai"]]]))
            called = TILE_ID[e["pai"]] if kind != "ankan" else -1
            for name, value in zip(PER_MELD, (index, kind, [*meld.tiles, -1][:4], called, taken), strict=True):
                seats[seat][name].append(value)
        elif kind in ("hora", "ryukyoku"):
            result = kind
            if kind == "hora" and e["target"] != seat:
                seats[e["target"]]["dealt_in"] = True
    if result is None:
        raise ReplayError("a hand without a result")
    return {"seat_history": [{**row, "result_type": result} for row in seats], "riichi_samples": riichi_rows,
            "open_samples": open_rows,
            "kyoku_summary": [{"game_id": game["game_id"], "kyoku_idx": number,
                               "opening_dora": TILE_ID[opening["dora_marker"]]}]}


def game_tables(ident: str, events: list[dict], source: str) -> dict[str, list[dict]]:
    rows = {name: [] for name in SCHEMAS}
    game = {"game_id": ident, "source": source, "split": "test"}
    for number, hand in rounds_in_game(events, fix_fourth_riichi=True):
        for name, new in hand_tables(game, number, hand).items():
            rows[name] += new
    if not rows["kyoku_summary"]:
        raise ReplayError("no hand from start_kyoku to end_kyoku")
    return rows


def write_part(job) -> tuple[Counter, Counter, pa.Table]:
    """Writes one part file of each table.  Returns the numbers of games and rows, the games left out by reason, and the
    rows of kyoku_summary."""
    out, piece, source, logs, names = job
    rows = {name: [] for name in SCHEMAS}
    done, left_out = Counter(), Counter()
    for ident, events in files.usable_games(logs, left_out, names):
        try:
            new = game_tables(ident, events, source)
        except ReplayError as problem:
            left_out[str(problem)] += 1
            continue
        except files.CONTRADICTIONS as problem:
            left_out[files.contradiction(problem)] += 1
            continue
        done["games"] += 1
        started = sum(e["type"] == "start_kyoku" for e in events)
        if started > len(new["kyoku_summary"]):
            left_out[UNFINISHED] += started - len(new["kyoku_summary"])
        for name in rows:
            rows[name] += new[name]
            done[name] += len(new[name])
    tables = {name: pa.Table.from_pylist(rows[name], schema) for name, schema in SCHEMAS.items()}
    summary = tables.pop("kyoku_summary")
    for name, table in tables.items():
        pq.write_table(table, C.part_file(out, name, piece), compression="zstd")
    return done, left_out, summary


def make_tables(collections: list[tuple[str, Path]], out: Path, per_part: int = 200, procs: int = 4):
    """``collections``: (name, logs) pairs.  Part files with the same number hold the same games, and
    ``kyoku_summary.parquet`` has one row group for each.  Returns the numbers of games and rows, and the games left out
    by reason."""
    if out.exists() and any(out.iterdir()):
        raise FileExistsError(f"{out} is not empty")
    batches = [(source, logs, names) for source, logs in collections
               for names in itertools.batched(files.log_names(logs), per_part)]
    for name in SCHEMAS:
        if name != "kyoku_summary":
            (out / name).mkdir(parents=True)
    jobs = [(out, piece, *batch) for piece, batch in enumerate(batches)]
    total, left_out = Counter(), Counter()
    try:
        with (pq.ParquetWriter(out / "kyoku_summary.parquet", SCHEMAS["kyoku_summary"]) as writer,
              C.workers(procs) as pool):
            for done, reasons, summary in pool.map(write_part, jobs):
                total += done
                left_out += reasons
                writer.write_table(summary, row_group_size=max(len(summary), 1))
    except BaseException:                       # half a set of tables would look like a whole one
        for name in SCHEMAS:
            shutil.rmtree(out / name, ignore_errors=True)
        (out / "kyoku_summary.parquet").unlink(missing_ok=True)
        raise
    return total, left_out


def main(argv=None) -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--logs", type=Path, nargs="+", required=True, help="folders or zips of mjai logs")
    parser.add_argument("--source", nargs="+", help="a name for each of them (default: its file name)")
    parser.add_argument("--out", type=Path, required=True, help="a new folder for the tables")
    parser.add_argument("--per-part", type=int, default=200, help="games per part file (default 200)")
    parser.add_argument("--procs", type=int, default=4)
    args = parser.parse_args(argv)
    names = args.source or [logs.stem for logs in args.logs]
    if len(names) != len(args.logs) or len(set(names)) != len(names):
        parser.error("--source needs one name for each of the --logs, all different")
    try:
        total, left_out = make_tables(list(zip(names, args.logs)), args.out, args.per_part, args.procs)
    except (OSError, ValueError) as problem:
        parser.exit(2, f"no tables made: {problem}\n")
    for name, count in total.items():
        print(f"{count:>10}  {name}")
    for reason, count in left_out.items():
        print(f"{count:>10}  " + ("" if reason == UNFINISHED else "games ") + f"left out: {reason}")


if __name__ == "__main__":
    main()
