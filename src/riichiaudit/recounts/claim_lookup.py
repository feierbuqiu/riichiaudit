"""From public facts only, how well can one guess whether a player who can claim a discard will do so?

    python -m riichiaudit.recounts.claim_lookup --fields "DIR/*.parquet"

A lookup table: cells are counted on the first half of the games (``split == "disc"``) and tested on the second
(``split == "test"``).

Columns: ``source`` (room), ``split``, ``y_called``, and the public facts ``call_kind``, ``n_open_melds``,
``turn_bin``, ``tile_type``, ``is_dora``, ``flush_rel`` (the tile against a one-suit look), ``tanyao_clue``,
``toitoi_clue``, ``pub_seen`` (copies visible).
"""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np

from riichiaudit.recounts import common as C

KEY = "call_kind, n_open_melds, turn_bin, tile_type, is_dora, flush_rel, tanyao_clue, toitoi_clue, pub_seen"


def room_result(con, fields: str, source: str, label: str) -> dict:
    con.execute(f"create or replace table t as select split, {KEY}, {label} y, count(*) n "
                f"from read_parquet('{fields}') where source = ? group by all", [source])
    cells = con.execute(f"""
        with a as (select {KEY}, sum(n*y) h, sum(n) m from t where split='disc' group by {KEY}),
             g as (select sum(n*y)*1.0/sum(n) p from t where split='disc')
        select coalesce((a.h+20*g.p)/(a.m+20), g.p) p, sum(b.n*b.y) h, sum(b.n) m
        from (select {KEY}, y, sum(n) n from t where split='test' group by {KEY}, y) b
        left join a using ({KEY}) cross join g group by 1 order by 1""").fetchnumpy()
    p, h, m = (np.asarray(cells[k], float) for k in ("p", "h", "m"))
    prior = con.execute("select sum(n*y)*1.0/sum(n) from t where split='disc'").fetchone()[0]
    base = h.sum() / m.sum()
    loss = -(h * np.log(p) + (m - h) * np.log(1 - p)).sum() / m.sum()
    loss0 = -(base * np.log(prior) + (1 - base) * np.log(1 - prior))
    negatives = m - h
    below = np.cumsum(negatives) - negatives
    auc = (h * (below + negatives / 2)).sum() / (h.sum() * negatives.sum())
    return {"label": label, "test_half_chances": int(m.sum()), "claimed_percent": round(100 * float(base), 2),
            "table_auc": round(float(auc), 4), "uncertainty_removed_percent": round(100 * float(1 - loss / loss0), 1)}


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--fields", required=True, help="parquet files (a glob) with one row per chance to claim")
    parser.add_argument("--rooms", nargs="+", default=list(C.ROOMS), help="values of the source column")
    parser.add_argument("--out", type=Path, default=Path("."))
    args = parser.parse_args(argv)
    import duckdb

    con = duckdb.connect()
    con.execute("set threads=4")
    fields = Path(args.fields).as_posix()
    columns = [x[0] for x in con.execute(f"describe select * from read_parquet('{fields}')").fetchall()]
    label = next(c for c in columns if c.startswith("y"))
    report = {}
    for source in args.rooms:
        report[C.room_name(source)] = room_result(con, fields, source, label)
        print(C.room_name(source), report[C.room_name(source)])
    C.write(args.out, "claim_lookup", report, full=True)


if __name__ == "__main__":
    main()
