"""After a riichi, how well can the public facts tell whether another player (without riichi) is tenpai?

    python -m riichiaudit.recounts.tenpai_lookup --fields "DIR/*.parquet"

A lookup table: cells of public facts are counted on the first half of the games (``split == "disc"``) and tested on the
second (``split == "test"``).  The tiles with which a riichi is declared are left out, because the declaration itself
shows that the hand is tenpai; the same numbers with them follow under ``with_declaring_tiles``.  Also the simplest
guess: seeing only whether the discard is safe against the riichi player, always say the commoner of the two stances
that goes with it (push or fold), and how often that is right.

Columns: ``source`` (room), ``split``, ``y_stance`` (0 push, 1 weave, 2 fold with a safe tile, 3 fold with another
tile), ``y_tenpai``, and the public facts ``disc_cls`` (class of the discard), ``tsumogiri``, ``cum_push`` (unsafe
discards so far), ``called_post_r`` (claims after the riichi), ``n_open_melds``, ``turn_bin``; ``declares`` (1 for a
tile with which a riichi is declared).
"""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np

from riichiaudit.recounts import common as C

KEY = "disc_cls, tsumogiri, cum_push, called_post_r, n_open_melds, turn_bin"


def room_result(con, fields: str, source: str, declaring: bool = False) -> dict:
    con.execute(f"create or replace table t as select split, {KEY}, y_stance s, y_tenpai y, count(*) n "
                "from read_parquet(?) where source = ? and (? or declares = 0) group by all",
                [fields, source, declaring])
    n = con.execute("select sum(n) from t where split='test'").fetchone()[0]
    stance = dict(con.execute("select s, sum(n) from t where split='test' group by s").fetchall())
    # a safe tile can only be weaving, that is mawashi (1), or folding (2); another tile only pushing (0) or 3
    easy = 100 * (max(stance[1], stance[2]) + max(stance[0], stance[3])) / n
    cells = con.execute(f"""
        with a as (select {KEY}, sum(n*y) h, sum(n) m from t where split='disc' group by {KEY}),
             g as (select sum(n*y)*1.0/sum(n) p from t where split='disc')
        select coalesce((a.h+20*g.p)/(a.m+20), g.p) p, sum(b.n*b.y) h, sum(b.n) m
        from (select {KEY}, y, sum(n) n from t where split='test' group by {KEY}, y) b
        left join a using ({KEY}) cross join g group by 1 order by 1""").fetchnumpy()
    p, h, m = (np.asarray(cells[k], float) for k in ("p", "h", "m"))
    base = h.sum() / m.sum()
    prior = con.execute("select sum(n*y)*1.0/sum(n) from t where split='disc'").fetchone()[0]
    loss = -(h * np.log(p) + (m - h) * np.log(1 - p)).sum() / m.sum()
    loss0 = -(base * np.log(prior) + (1 - base) * np.log(1 - prior))
    negatives = m - h
    below = np.cumsum(negatives) - negatives
    auc = (h * (below + negatives / 2)).sum() / (h.sum() * negatives.sum())
    used = con.execute(f"select count(*) from (select distinct {KEY} from t where split='disc')").fetchone()[0]
    return {"test_half_discards": int(n), "guess_by_safe_tile_only_percent": round(easy, 2),
            "tenpai_percent": round(100 * base, 2), "table_auc": round(auc, 4),
            "uncertainty_removed_percent": round(100 * (1 - loss / loss0), 1), "cells_used": int(used)}


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--fields", required=True,
                        help="parquet files (a glob) with one row per discard after a riichi")
    parser.add_argument("--rooms", nargs="+", default=list(C.ROOMS), help="values of the source column")
    parser.add_argument("--out", type=Path, default=Path("."))
    args = parser.parse_args(argv)
    import duckdb

    con = duckdb.connect()
    con.execute("set threads=4")
    report = {}
    for source in args.rooms:
        fields = Path(args.fields).as_posix()
        report[C.room_name(source)] = {**room_result(con, fields, source),
                                       "with_declaring_tiles": room_result(con, fields, source, True)}
        print(C.room_name(source), report[C.room_name(source)])
    C.write(args.out, "tenpai_lookup", report, full=True)


if __name__ == "__main__":
    main()
