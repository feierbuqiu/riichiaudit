"""The recounts on small collections: no part file is counted twice, and unclear input is refused."""

import csv
import json
from argparse import Namespace
from concurrent.futures import ThreadPoolExecutor
from multiprocessing.pool import ThreadPool

import numpy as np
import pytest

pa = pytest.importorskip("pyarrow")
import pyarrow.parquet as pq  # noqa: E402

from riichiaudit.recounts import claim_lookup, eight_questions, riichi_or_dama  # noqa: E402
from riichiaudit.recounts import tenpai_after_riichi, tsumogiri_riichi, wall_draws  # noqa: E402
from riichiaudit.recounts import common as C  # noqa: E402


def empty_parts(base, table, n):
    (base / table).mkdir(parents=True)
    for i in range(n):
        C.part_file(base, table, i).touch()


@pytest.mark.parametrize("n", [1, 2, 20, 80, 1521])
@pytest.mark.parametrize("parts", [0, 1, 40, 60])
def test_no_part_file_is_chosen_twice(tmp_path, n, parts):
    empty_parts(tmp_path, "seat_history", n)
    chosen = C.chosen_parts(C.arguments("", 40, argv=["--base", str(tmp_path), "--parts", str(parts)]))
    assert len(set(chosen)) == len(chosen) and set(chosen) <= set(range(n))
    assert len(chosen) == sum(min(parts or n, len(half)) for half in C.halves(n))


def test_the_part_files_of_the_paper_are_still_the_same(monkeypatch):
    """1,521 part files, 40, 60 or 100 from each half: the choice behind the stored results."""
    for k in (40, 60):
        for half in C.halves(1521):
            assert C.spread(half, k) == [half[int(i)] for i in np.linspace(0, len(half) - 1, k + 2)[1:-1]]
    monkeypatch.setattr(C, "number_of_parts", lambda base, table: 1521)
    for choose, k in ((eight_questions.away_from_the_ends, 40), (tenpai_after_riichi.evenly_stepped, 100)):
        chosen = C.chosen_parts(C.arguments("", k, argv=["--base", "."]), choose=choose)
        assert chosen == sorted(choose(1521, k)) and len(chosen) == 2 * k


@pytest.mark.parametrize("choose", [eight_questions.away_from_the_ends, tenpai_after_riichi.evenly_stepped])
@pytest.mark.parametrize("n", range(1, 40))
def test_small_collections_give_as_many_part_files_as_asked_for(monkeypatch, choose, n):
    monkeypatch.setattr(C, "number_of_parts", lambda base, table: n)
    for k in (1, 2, 5, 40):
        chosen = C.chosen_parts(C.arguments("", 40, argv=["--base", ".", "--parts", str(k)]), choose=choose)
        assert len(set(chosen)) == len(chosen) == sum(min(k, len(half)) for half in C.halves(n))
        assert set(chosen) <= set(range(n))


@pytest.mark.parametrize("n, parts", [(7, 5), (30, 28), (40, 28), (1521, 28)])
def test_wall_draws_reads_as_many_part_files_as_asked_for(tmp_path, monkeypatch, n, parts):
    used = []
    monkeypatch.setattr(C, "number_of_parts", lambda base: n)
    monkeypatch.setattr(C, "workers", ThreadPoolExecutor)
    monkeypatch.setattr(C, "write", lambda *a, **k: None)
    monkeypatch.setattr(wall_draws, "one", lambda job: used.append(job[1]) or ({}, 0, 0))
    wall_draws.main(["--base", str(tmp_path), "--parts", str(parts), "--procs", "1", "--out", str(tmp_path)])
    assert len(set(used)) == len(used) == parts and set(used) <= set(range(n))
    if n == 1521:                                                   # the part files behind the stored result
        assert sorted(used) == [int(i) for i in np.linspace(3, n - 4, parts)]


@pytest.mark.parametrize("encoding", ["utf-8", "utf-8-sig"])
def test_games_to_leave_out_are_named_one_per_line(tmp_path, capsys, encoding):
    (tmp_path / "ids.txt").write_text("alpha\n\n beta room \n", encoding=encoding)
    assert C.excluded(Namespace(exclude=tmp_path / "ids.txt")) == {"alpha", "beta room"}
    assert "2 game ids" in capsys.readouterr().out and C.excluded(Namespace(exclude=None)) == frozenset()


def test_a_trial_run_reads_only_the_part_files_asked_for(tmp_path, capsys):
    (tmp_path / "riichi_samples").mkdir()
    row = {"source": "ladder", "split": "test", "decl_tsumogiri": True, "good_shape": True, "wait_class": "two-sided"}
    for i in range(6):
        pq.write_table(pa.Table.from_pylist([row]), C.part_file(tmp_path, "riichi_samples", i))
    for arguments, count, name in ((["--parts", "1"], 2, "tsumogiri_riichi_trial"), ([], 6, "tsumogiri_riichi")):
        tsumogiri_riichi.main(["--base", str(tmp_path), "--out", str(tmp_path), "--procs", "1", *arguments])
        assert f"{count} of 6 part files" in capsys.readouterr().out
        report = json.loads((tmp_path / f"{name}.json").read_text(encoding="utf-8"))
        assert report["ladder, riichi on the drawn tile"]["count"] == count


def test_claims_are_read_from_y_called_and_paths_may_contain_quotes(tmp_path):
    pytest.importorskip("duckdb")
    folder = tmp_path / "it's here"
    folder.mkdir()
    key = [name.strip() for name in claim_lookup.KEY.split(",")]
    rows = [{"yen": 5, "source": "ladder", "split": split, "y_called": int(i % 4 == 0), **{k: i % 2 for k in key}}
            for split in ("disc", "test") for i in range(200)]
    pq.write_table(pa.Table.from_pylist(rows), folder / "a.parquet")
    claim_lookup.main(["--fields", str(folder / "*.parquet"), "--rooms", "ladder", "--out", str(tmp_path)])
    assert json.loads((tmp_path / "claim_lookup.json").read_text())["ladder"]["claimed_percent"] == 25.0
    pq.write_table(pa.Table.from_pylist([{**r, "y_called": 2} for r in rows]), folder / "a.parquet")
    with pytest.raises(ValueError, match="0 or 1"):
        claim_lookup.main(["--fields", str(folder / "*.parquet"), "--rooms", "ladder", "--out", str(tmp_path)])


def simulated(root, repeated: bool):
    """Two positions of two games, played out with riichi (+1000) and dama (0)."""
    (root / "a2").mkdir(parents=True)
    for folder in ("train", "test"):
        (root / folder).mkdir()
        records = [{"pid": f"g{n}:{n}", "arm": arm, "dadj": 1000 * (arm == "A"), "rc": arm == "A", "win": [],
                    "end": "draw", "los": None} for n in range(2) for arm in "AC"]
        (root / folder / "sims_s0.jsonl").write_text(
            "".join(json.dumps(r) + "\n" for r in records + records[:1] * repeated), encoding="utf-8")
        with open(root / f"points_{folder}_run.csv", "w", newline="", encoding="utf-8") as f:
            table = csv.writer(f)
            table.writerow(["pid", "game_id", "own_gen", "cell_gen", "self_is_dealer", "tkcls", "dtier", "turnA"])
            table.writerows([f"g{n}:{n}", f"g{n}", 1, "c", False, 1, 2, 1] for n in range(2))
    for half in ("disc", "test"):
        (root / "a2" / f"pool_gen_counts_{half}.csv").write_text("cell_gen,n_pool\nc,10\n", encoding="utf-8")


def test_riichi_or_dama_takes_one_record_per_position_and_policy(tmp_path, monkeypatch):
    monkeypatch.setattr(riichi_or_dama, "Pool", ThreadPool)
    simulated(tmp_path / "once", repeated=False)
    riichi_or_dama.main(["--sims", str(tmp_path / "once"), "--out", str(tmp_path), "--procs", "1"])
    report = json.loads((tmp_path / "riichi_or_dama.json").read_text(encoding="utf-8"))
    assert report["positions"] == 4 and report["two-sided"]["1301-2000"]["test"] == [1000, 1000, 1000, 2]
    simulated(tmp_path / "twice", repeated=True)
    with pytest.raises(ValueError, match="more than one record"):
        riichi_or_dama.main(["--sims", str(tmp_path / "twice"), "--out", str(tmp_path), "--procs", "1"])
