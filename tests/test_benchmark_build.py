"""A benchmark made from other games, here self-play in the engine, and the models that answer it."""

import json

import numpy as np
import pytest

pytest.importorskip("riichienv")
pytest.importorskip("mahjong")

from riichiaudit.benchmark import build, count_patterns, questions, rule_table  # noqa: E402
from riichiaudit.consistency import build as consistency_build  # noqa: E402
from selfplay import play  # noqa: E402


@pytest.fixture(scope="module")
def made(tmp_path_factory):
    root = tmp_path_factory.mktemp("benchmark")
    for folder, seeds in (("calibration", range(4)), ("test", range(10, 16))):
        (root / folder).mkdir()
        for seed in seeds:
            text = "\n".join(json.dumps(e) for e in play(seed, claims=0.4))
            (root / folder / f"selfplay-{seed}.jsonl").write_text(text, encoding="utf-8")
    three = [{"type": "start_kyoku", "scores": [35000] * 3, "tehais": [["1m"] * 13] * 3}]
    (root / "test" / "three-player.json").write_text(json.dumps(three), encoding="utf-8")
    build.main(["--calibration", str(root / "calibration"), "--test", str(root / "test"), "--out", str(root / "made")])
    return root / "made"


def test_questions_hide_what_the_player_cannot_see(made):
    with np.load(made / "key.npz") as z:
        key = {name: z[name] for name in z.files}
    asked = list(questions(made))
    assert len(asked) == len(key["game"]) > 100 and len(np.unique(key["game"])) == 10
    for q, truth, safe, state in zip(asked, key["truth"], key["gen"], key["ost"]):
        me = q["seat"]
        assert q["ev"][-1]["type"] == "tsumo" and q["ev"][-1]["actor"] == me and q["ev"][-1]["pai"] != "?"
        assert all(e["pai"] == "?" for e in q["ev"] if e["type"] == "tsumo" and e["actor"] != me)
        assert [set(hand) == {"?"} for hand in q["ev"][0]["tehais"]] == [s != me for s in range(4)]
        for r in range(3):
            assert not (truth[r] & (safe >> r & 1)).any()             # nobody wins on a tile that is certain to be safe
            assert state[r] or not truth[r].any()                     # only riichi and open hands are asked about
    assert key["truth"].any(axis=(1, 2)).mean() > 0.1


def test_models_answer_the_new_benchmark(made):
    rows = {}
    for name, program in (("rule_table", rule_table), ("counting_model", count_patterns)):
        out = made / "answers" / f"{name}.npz"
        program.main(["--data", str(made), "--out", str(out)])
        with np.load(out) as z:
            rows[name] = {column: z[column] for column in z.files}
    a, b = rows.values()
    assert np.array_equal(a["q"], b["q"]) and np.array_equal(a["kind"], b["kind"]) and len(a["q"]) > 1000
    assert all(((x["p"] >= 0) & (x["p"] <= 1)).all() for x in rows.values())


def test_both_sets_are_needed(tmp_path, capsys):
    for folder in ("a", "b"):
        (tmp_path / folder).mkdir()
    (tmp_path / "a" / "game.json").write_text(json.dumps(play(1)), encoding="utf-8")
    with pytest.raises(SystemExit):
        build.main(["--calibration", str(tmp_path / "a"), "--test", str(tmp_path / "b"), "--out", str(tmp_path / "c")])
    assert "nothing written" in capsys.readouterr().err and not (tmp_path / "c").exists()


def test_a_folder_with_questions_is_not_used_again(made, tmp_path, capsys):
    """Answers to the old questions would otherwise be scored with the new key."""
    before = {f.name: f.read_bytes() for f in made.glob("*.*")}
    root = made.parent
    with pytest.raises(SystemExit):
        build.main(["--calibration", str(root / "test"), "--test", str(root / "calibration"), "--out", str(made)])
    assert "new folder" in capsys.readouterr().err and {f.name: f.read_bytes() for f in made.glob("*.*")} == before
    (tmp_path / "answers").mkdir()
    with pytest.raises(SystemExit):
        build.main(["--calibration", str(root / "calibration"), "--test", str(root / "test"), "--out", str(tmp_path)])
    assert "already holds answers" in capsys.readouterr().err


def test_no_game_is_in_both_sets_or_counted_twice(tmp_path, capsys):
    games = {seed: play(seed) for seed in (1, 2)}           # played once: a second game of one seed can differ

    def log(folder, name, seed, player="A"):
        (tmp_path / folder).mkdir(exist_ok=True)
        events = [dict(e, names=[player] * 4) if e["type"] == "start_game" else e for e in games[seed]]
        (tmp_path / folder / f"{name}.json").write_text(json.dumps(events), encoding="utf-8")

    log("a", "one", 1)
    log("b", "other-name", 1, player="B")
    arguments = ["--calibration", str(tmp_path / "a"), "--test", str(tmp_path / "b"), "--out", str(tmp_path / "made")]
    with pytest.raises(SystemExit):
        build.main(arguments)
    assert "must be different ones" in capsys.readouterr().err and not (tmp_path / "made").exists()
    (tmp_path / "b" / "other-name.json").unlink()
    log("b", "two", 2)
    log("b", "two-again", 2)
    assert build.main(arguments) == 0
    printed = capsys.readouterr().out
    assert "1 games left out: a second copy of a game" in printed
    assert "from 1 calibration games and 1 test games" in printed


def test_consistency_problems_are_never_replaced(tmp_path, capsys):
    with pytest.raises(SystemExit) as stop:
        consistency_build.main(["--packs", str(tmp_path / "missing"), "--out", str(tmp_path / "new")])
    assert stop.value.code == 2 and "no usable games" in capsys.readouterr().err and not (tmp_path / "new").exists()
    (tmp_path / "suit_swap.jsonl.gz").write_bytes(b"earlier problems")
    with pytest.raises(SystemExit):
        consistency_build.main(["--packs", str(tmp_path / "missing"), "--out", str(tmp_path)])
    assert "already holds suit_swap.jsonl.gz" in capsys.readouterr().err
    assert (tmp_path / "suit_swap.jsonl.gz").read_bytes() == b"earlier problems"
