"""From mjai logs to the tables of the recounts, on games made by self-play in the engine (no game records)."""

import gzip
import importlib
import json
import zipfile
from concurrent.futures import ThreadPoolExecutor

import pytest

pytest.importorskip("pyarrow")
pytest.importorskip("riichienv")
pytest.importorskip("mahjong")
import pyarrow.parquet as pq  # noqa: E402

from riichiaudit.benchmark.build import concealed_hands  # noqa: E402
from riichiaudit.recounts import common as C  # noqa: E402
from riichiaudit.recounts import tables  # noqa: E402
from riichiaudit.tiles.codes import TILE_ID  # noqa: E402
from selfplay import play  # noqa: E402

RECOUNTS = ("tsumogiri_run", "tenpai_after_riichi", "eight_questions", "supplement", "supplement2", "tsumogiri_riichi",
            "clue_ratios", "block_ratios", "wall_draws")


def lines(events) -> str:
    return "\n".join(json.dumps(e) for e in events)


def hands_of(events):
    """(hand number, number of its first event in the game, its events)"""
    starts = [i for i, e in enumerate(events) if e["type"] == "start_kyoku"]
    for k, start in enumerate(starts):
        yield k, start, events[start:next(i for i in range(start, len(events)) if events[i]["type"] == "end_kyoku")]


@pytest.fixture(scope="module")
def made(tmp_path_factory):
    root = tmp_path_factory.mktemp("tables")
    games = {f"selfplay-{seed}": play(seed, claims=0.5) for seed in range(16)}
    with zipfile.ZipFile(root / "logs.zip", "w") as z:
        for name, events in games.items():
            z.writestr(f"logs/{name}.jsonl.gz", gzip.compress(lines(events).encode()))
    tables.main(["--logs", str(root / "logs.zip"), "--source", "selfplay", "--out", str(root / "tables"),
                 "--per-part", "4", "--procs", "2"])
    return root / "tables", games


def rows(base, table):
    pieces = range(C.number_of_parts(base))
    return [row for piece in pieces for row in pq.read_table(C.part_file(base, table, piece)).to_pylist()]


def test_the_hands_after_every_discard(made):
    base, games = made
    history = {(row["game_id"], row["kyoku_idx"], row["seat"]): row for row in rows(base, "seat_history")}
    assert len(history) == 4 * sum(len(list(hands_of(events))) for events in games.values())
    checked = special = quads = 0
    for game, events in games.items():
        for k, start, hand in hands_of(events):
            seats = [history[game, k, s] for s in range(4)]
            assert [row["deal_hand_n34"] for row in seats] == concealed_hands(hand[:1])
            place = [0] * 4
            for i, e in enumerate(hand):
                if e["type"] != "dahai":
                    continue
                row, n = seats[e["actor"]], place[e["actor"]]
                place[e["actor"]] += 1
                after = concealed_hands(hand[:i + 1])[e["actor"]]
                assert row["d_event_idx"][n] == start + i and row["d_tile"][n] == TILE_ID[e["pai"]]
                assert row["d_hand_n34"][n] == after and row["d_tsumogiri"][n] == e["tsumogiri"]
                assert row["d_riichi_decl"][n] == (hand[i - 1]["type"] == "reach")
                source = events[row["d_in_event_idx"][n]]
                assert source["type"] == ("tsumo", "tsumo", "chi", "pon")[row["d_pre_kind"][n]]
                assert source["actor"] == e["actor"] and TILE_ID[source["pai"]] == row["d_in_tile"][n]
                # seven pairs and thirteen orphans are the only ready hands without groups
                assert row["d_tenpai"][n] == (row["d_shanten"][n] == 0) >= C.tenpai(after)
                special += row["d_tenpai"][n] > C.tenpai(after)
                checked += 1
            assert place == [len(row["d_tile"]) for row in seats]
            for row in seats:
                quads += sum(kind.endswith("kan") for kind in row["m_kind"])
                for i, kind, taken in zip(row["m_event_idx"], row["m_kind"], row["m_called_discard_idx"]):
                    assert events[i]["type"] == kind and events[i]["actor"] == row["seat"]
                    assert taken == -1 or events[taken]["pai"] == events[i]["pai"]
    assert checked > 5000 and 0 < special < checked // 50 and quads > 20


def test_the_wins_of_the_games_are_wins_in_the_tables(made):
    base, games = made
    history = {(row["game_id"], row["kyoku_idx"], row["seat"]): row for row in rows(base, "seat_history")}
    riichi = {(row["game_id"], row["kyoku_idx"], row["seat"]): row for row in rows(base, "riichi_samples")}
    assert len(riichi) == sum(e["type"] == "reach_accepted" for events in games.values() for e in events)
    by_game = {game: iter([row for row in rows(base, "open_samples") if row["game_id"] == game]) for game in games}
    after_riichi = after_claims = paid = 0
    for game, events in games.items():
        for k, start, hand in hands_of(events):
            latest, opened, reached = {}, set(), set()
            for i, e in enumerate(hand):
                seat = e.get("actor")
                if e["type"] in ("chi", "pon", "daiminkan"):
                    opened.add(seat)
                elif e["type"] == "reach":
                    reached.add(seat)
                elif e["type"] == "dahai" and seat in opened - reached:
                    latest[seat] = next(by_game[game])
                    assert [latest[seat][x] for x in ("seat", "kyoku_idx", "discard_event_idx")] == [seat, k, start + i]
            wins = [e for e in hand if e["type"] == "hora" and e["actor"] != e["target"]]
            quiet = not any(e["type"].endswith("kan") for e in hand) and sum(e["type"] == "tsumo" for e in hand) < 70
            for e in wins:
                seat, last = e["actor"], next(x for x in reversed(hand) if x["type"] in ("dahai", "kakan", "ankan"))
                kind = int(C.KIND[TILE_ID[last["pai"]]])
                assert history[game, k, e["target"]]["dealt_in"]
                if seat in reached:
                    row = riichi[game, k, seat]
                    assert row["wait_mask"] >> kind & 1 and not row["furiten"]
                    after_riichi += 1
                elif seat in opened:
                    row = latest[seat]
                    assert C.dora_of(int(C.KIND[row["dora_markers"][0]])) == C.dora_of(
                        int(C.KIND[TILE_ID[hand[0]["dora_marker"]]]))
                    after_claims += 1
                    if quiet:
                        assert row["yaku_ron_mask"] >> kind & 1 and not row["furiten"]
                        if len(wins) == 1 and not last["pai"].endswith("r"):
                            sticks = hand[0]["kyotaku"] + sum(x["type"] == "reach_accepted" for x in hand)
                            assert e["deltas"][seat] == row["ron_pay"][kind] + 300 * hand[0]["honba"] + 1000 * sticks
                            paid += 1
    assert all(next(left, None) is None for left in by_game.values())
    assert after_riichi > 5 and after_claims > 10 and paid > 5


@pytest.mark.parametrize("name", RECOUNTS)
def test_every_recount_runs_on_the_tables(made, tmp_path, name):
    base, games = made
    program = importlib.import_module(f"riichiaudit.recounts.{name}")
    program.main(["--base", str(base), "--out", str(tmp_path), "--procs", "2"])
    report = json.loads((tmp_path / f"{name}.json").read_text(encoding="utf-8"))
    assert report
    if name == "tsumogiri_riichi":
        accepted = sum(e["type"] == "reach_accepted" for events in games.values() for e in events)
        assert sum(group["count"] for group in report.values()) == accepted


@pytest.fixture(scope="module")
def single(tmp_path_factory):
    """One game without any open meld."""
    root = tmp_path_factory.mktemp("single")
    (root / "logs").mkdir()
    (root / "logs" / "game.json").write_text(json.dumps(play(5, claims=0)), encoding="utf-8")
    tables.main(["--logs", str(root / "logs"), "--out", str(root / "tables"), "--procs", "1"])
    return root / "tables"


@pytest.mark.parametrize("name", RECOUNTS)
def test_a_single_game_is_enough_for_a_trial(single, tmp_path, monkeypatch, name):
    """Most cells are empty then; the results are null there, not an error or NaN."""
    program = importlib.import_module(f"riichiaudit.recounts.{name}")
    monkeypatch.setattr(C, "workers", ThreadPoolExecutor)
    program.main(["--base", str(single), "--out", str(tmp_path), "--procs", "1"])
    assert "NaN" not in (tmp_path / f"{name}.json").read_text(encoding="utf-8")


def test_a_trial_run_works_whatever_the_number_of_part_files(made, tmp_path, monkeypatch):
    """The part files of the stored results are chosen near both ends of a large collection."""
    monkeypatch.setattr(C, "workers", ThreadPoolExecutor)
    base, _ = made
    for name in ("eight_questions", "tenpai_after_riichi"):
        program = importlib.import_module(f"riichiaudit.recounts.{name}")
        program.main(["--base", str(base), "--out", str(tmp_path), "--procs", "2", "--parts", "1"])
        report = json.loads((tmp_path / f"{name}_trial.json").read_text(encoding="utf-8"))
        assert report["run"]["part_files"] == 2


def test_unusable_logs_are_left_out_and_reported(tmp_path, capsys):
    good = play(1)
    three = [dict(e, scores=[35000] * 3) if e["type"] == "start_kyoku" else e for e in good]
    hidden = [dict(e, tehais=[["?"] * 13] * 4) if e["type"] == "start_kyoku" else e for e in good]
    lost = next(i for i, e in enumerate(good) if e["type"] == "tsumo")
    logs = {"good": good, "three": three, "hidden": hidden, "gap": good[:lost] + good[lost + 1:], "empty": good[:1],
            "cut": [e for e in good if e["type"] != "end_kyoku"]}
    (tmp_path / "logs" / "day").mkdir(parents=True)
    for name, events in logs.items():
        (tmp_path / "logs" / "day" / f"{name}.jsonl").write_text(lines(events), encoding="utf-8")
    whole = gzip.compress(lines(good).encode())
    (tmp_path / "logs" / "half.mjson.gz").write_bytes(whole[:len(whole) // 2])
    run = ["--logs", str(tmp_path / "logs"), "--out", str(tmp_path / "out"), "--procs", "1"]
    tables.main(run)
    out = capsys.readouterr().out
    assert "1  games\n" in out and out.count("1  games left out: ") == 6
    for reason in ("not a four-player game", "hidden tiles", "no hand in the log", "the log cannot be read",
                   "no hand from start_kyoku to end_kyoku", "the events cannot be replayed"):
        assert reason in out
    assert {row["game_id"] for row in rows(tmp_path / "out", "seat_history")} == {"good"}
    with pytest.raises(SystemExit):
        tables.main(run)                                         # the folder is not empty now
    assert "is not empty" in capsys.readouterr().err
    with pytest.raises(SystemExit):
        tables.main(["--logs", str(tmp_path / "nowhere"), "--out", str(tmp_path / "other")])
    assert "no logs in" in capsys.readouterr().err and not (tmp_path / "other").exists()


def test_a_single_log_that_ends_in_the_middle_of_a_hand(tmp_path, capsys):
    events = play(1)
    last = [i for i, e in enumerate(events) if e["type"] == "start_kyoku"][2]
    (tmp_path / "game.json").write_text(json.dumps(events[:last + 20]), encoding="utf-8")
    tables.main(["--logs", str(tmp_path / "game.json"), "--out", str(tmp_path / "out"), "--procs", "1"])
    out = capsys.readouterr().out
    assert "2  kyoku_summary\n" in out and "1  left out: hands without end_kyoku" in out


def test_no_half_finished_tables_are_left_behind(tmp_path, monkeypatch):
    def broken(*_):
        raise RuntimeError("stopped")

    (tmp_path / "game.json").write_text(json.dumps(play(1)), encoding="utf-8")
    monkeypatch.setattr(C, "workers", ThreadPoolExecutor)
    monkeypatch.setattr(tables, "write_part", broken)
    with pytest.raises(RuntimeError):
        tables.make_tables([("x", tmp_path / "game.json")], tmp_path / "out")
    assert not list((tmp_path / "out").iterdir())
