"""Riichi or dama: points gained by riichi over dama, to the end of the round (kyoku), non-dealer.

    python -m riichiaudit.recounts.riichi_or_dama --sims DIR

The table of riichi and dama in Section 8.3 of the tile-reading paper, recounted from the raw records of the
simulated hands.  Each tenpai position was played out both ways; hands are weighted by the share of the real
population in their cell, and the 99% intervals treat a game (hanchan) as one unit.  Waits are split into two-sided,
gukei and honour waits, and the value of the dama hand into nine steps; a second table splits by the turn as well.

``DIR`` holds two independent halves, ``train/`` and ``test/``, each with ``sims_s*.jsonl`` (one record per position
and policy: ``pid`` "...:seat", ``arm`` "A" riichi or "C" dama, ``dadj`` points gained to the end of the round,
``rc`` riichi declared, ``win`` winning seats, ``end``, ``los``), next to ``points_{train,test}_run.csv`` (one row
per position: ``pid``, ``game_id``, ``own_gen``, ``cell_gen``, ``self_is_dealer``, ``tkcls`` wait class 1-3,
``dtier`` value step 1-9, ``turnA`` turn step 1-3) and ``a2/pool_gen_counts_{disc,test}.csv`` (``cell_gen``,
``n_pool``).  A position has one record per policy; a second one is refused, because it would replace the first.
"""

from __future__ import annotations

import argparse
import csv
import glob
import json
from collections import defaultdict
from multiprocessing import Pool
from pathlib import Path

import numpy as np

WAITS = {1: "two-sided", 2: "gukei", 3: "honour"}
VALUES = ("1300 or less", "1301-2000", "2001-2600", "2601-3900", "3901-5200", "5201-7700", "mangan", "haneman",
          "baiman or more")


def read(path):
    out = []
    with open(path, encoding="utf-8") as f:
        for line in f:
            r = json.loads(line)
            if r["arm"] in ("A", "C") and not r.get("err") and r.get("dadj") is not None:
                seat = int(r["pid"].rsplit(":", 1)[1])
                out.append((r["pid"], r["arm"], float(r["dadj"]), bool(r["rc"]), seat in (r.get("win") or []),
                            r.get("end") == "ron" and r.get("los") == seat, r.get("end")))
    return out


def ratio_interval(games: dict, factor: float):
    """Weighted mean over games, with a 99% interval."""
    v = np.array(list(games.values()))
    mean = v[:, 1].sum() / v[:, 0].sum()
    e = v[:, 1] - mean * v[:, 0]
    half = factor * np.sqrt((e ** 2).sum() * len(v) / max(len(v) - 1, 1)) / v[:, 0].sum()
    return [round(mean), round(mean - half), round(mean + half), len(v)]


def value_name(t: int) -> str:
    return VALUES[t - 1] if 1 <= t <= 9 else str(t)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--sims", type=Path, required=True)
    parser.add_argument("--procs", type=int, default=5)
    parser.add_argument("--out", type=Path, default=Path("."))
    args = parser.parse_args(argv)
    report, total = {}, 0
    halves = (("disc", "train", "points_train_run.csv", "pool_gen_counts_disc.csv"),
              ("test", "test", "points_test_run.csv", "pool_gen_counts_test.csv"))
    with Pool(args.procs) as pool:
        for tag, folder, points, counts in halves:
            sim = defaultdict(dict)
            ends = set()
            files = [f for f in sorted(glob.glob(str(args.sims / folder / "sims_s*.jsonl")))
                     if not f.endswith(".points.jsonl")]
            for part in pool.imap_unordered(read, files):
                for pid, arm, delta, riichi, win, deal, end in part:
                    if arm in sim[pid]:
                        raise ValueError(f"position {pid} has more than one record of policy {arm} in {folder}/")
                    sim[pid][arm] = (delta, riichi, win, deal)
                    ends.add(end)
            with open(args.sims / points, encoding="utf-8") as f:
                rows = list(csv.DictReader(f))
            with open(args.sims / "a2" / counts, encoding="utf-8") as f:
                population = {r["cell_gen"]: float(r["n_pool"]) for r in csv.DictReader(f)}
            done = [p for p in rows if len(sim.get(p["pid"], {})) == 2]
            total += len(done)
            if not all(sim[p["pid"]]["A"][1] and not sim[p["pid"]]["C"][1] for p in done):
                raise ValueError("a riichi arm without riichi, or a dama arm with one")
            general = [p for p in done if p["own_gen"] == "1"]
            size = defaultdict(int)
            for p in general:
                size[p["cell_gen"]] += 1
            cells = defaultdict(lambda: defaultdict(lambda: [0., 0.]))
            by_turn = defaultdict(lambda: defaultdict(lambda: [0., 0.]))
            for p in general:
                if p["self_is_dealer"] != "False" or p["tkcls"] not in ("1", "2", "3", "1.0", "2.0", "3.0"):
                    continue
                w = population[p["cell_gen"]] / size[p["cell_gen"]]
                gain = sim[p["pid"]]["A"][0] - sim[p["pid"]]["C"][0]
                wait, value = int(float(p["tkcls"])), int(p["dtier"])
                for cell in (cells[wait, value][p["game_id"]],
                             by_turn[int(float(p["turnA"])), wait, value][p["game_id"]]):
                    cell[0] += w
                    cell[1] += w * gain
            for (wait, value), games in sorted(cells.items()):
                report.setdefault(WAITS[wait], {}).setdefault(value_name(value), {})[tag] = ratio_interval(games, 2.576)
            for (turn, wait, value), games in sorted(by_turn.items()):
                turns = report.setdefault("by_turn", {}).setdefault(f"turn step {turn}", {})
                turns.setdefault(WAITS[wait], {}).setdefault(value_name(value), {})[tag] = ratio_interval(games, 2.576)
            print(tag, "positions", len(done), "of which general cells", len(general), "endings", sorted(ends),
                  flush=True)
    report["positions"] = total
    args.out.mkdir(parents=True, exist_ok=True)
    (args.out / "riichi_or_dama.json").write_text(json.dumps(report, indent=1) + "\n", encoding="utf-8", newline="\n")


if __name__ == "__main__":
    main()
