"""How many rank points is it worth to finish first instead of fourth (four-player south games, Jade Room, Saint 1)?

    python -m riichiaudit.recounts.rank_points --games games.parquet

The placement bonus and penalty plus the score term (final score minus 25,000, divided by 1,000), with the average
final scores of first and fourth place taken from real games.  ``games.parquet`` has the columns ``source`` (room),
``final_scores`` and ``final_ranks`` (lists of four) and, optionally, ``settled``: false for a record whose final scores
do not include the payments of the last hand.  Such games are left out.
"""

from __future__ import annotations

import argparse
from pathlib import Path

from riichiaudit.recounts import common as C

FIRST, FOURTH = 125, -225  # placement points at Saint 1 in a Jade Room south game
AI_LOSS_PER_GAME = 10.0949  # rank points per game lost by the program without reading (the paper's Section 7)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--games", type=Path, required=True)
    parser.add_argument("--room", default="ms_jade")
    parser.add_argument("--out", type=Path, default=Path("."))
    args = parser.parse_args(argv)
    import duckdb

    con = duckdb.connect()
    games = args.games.as_posix()
    columns = {c[0] for c in con.execute("describe select * from read_parquet(?)", [games]).fetchall()}
    where = "source = ?" + (" and settled" if "settled" in columns else "")
    rows = con.execute(
        "select r, avg(s), count(*) from (select unnest(final_scores) s, unnest(final_ranks) r from read_parquet(?) "
        f"where {where}) group by r order by r", [games, args.room]).fetchall()
    score = {int(r): float(a) for r, a, _ in rows}
    first, fourth = score[min(score)], score[max(score)]
    points = (FIRST + first / 1000 - 25) - (FOURTH + fourth / 1000 - 25)
    report = {"games": rows[0][2], "average_score_first": round(first), "average_score_fourth": round(fourth),
              "rank_points_first_minus_fourth": round(points, 1), "placement_only": FIRST - FOURTH,
              "games_of_the_loss_per_swap": round(points / AI_LOSS_PER_GAME, 1)}
    C.write(args.out, "rank_points", report, full=True)


if __name__ == "__main__":
    main()
