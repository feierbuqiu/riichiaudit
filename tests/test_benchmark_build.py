"""A benchmark made from other games, here self-play in the engine, and the models that answer it."""

import json

import numpy as np
import pytest

pytest.importorskip("riichienv")
pytest.importorskip("mahjong")

from riichiaudit.benchmark import build, count_patterns, questions, rule_table  # noqa: E402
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
