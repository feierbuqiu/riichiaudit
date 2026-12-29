"""The scorer of the public benchmark: the check against the published scores, and sets with few games."""

import copy
import json

import numpy as np
import pytest

from riichiaudit.benchmark import DATA_DIR, count_patterns, rule_table, score


@pytest.fixture(scope="module")
def public():
    key = score.load_key(DATA_DIR)
    first = score.load_answers(DATA_DIR / "answers" / "rule_table.npz", key)
    answers = {"rule_table": first}
    for name in score.READERS[1:]:
        answers[name] = score.load_answers(DATA_DIR / "answers" / f"{name}.npz", key, first[:2])
    return key, answers


def some_games(key, answers, games):
    """The same key and answers with the questions of a few games only."""
    questions = np.flatnonzero(np.isin(key["game"], games))
    number = np.full(len(key["game"]), -1)
    number[questions] = np.arange(len(questions))
    rows = np.isin(answers["rule_table"][0], questions)
    return ({k: v[questions] for k, v in key.items()},
            {name: (number[q[rows]], kind[rows], p[rows]) for name, (q, kind, p) in answers.items()})


def test_every_published_number_must_be_there(public):
    published = json.loads((DATA_DIR / "published_scores.json").read_text(encoding="utf-8"))
    result = score.score(*public)
    matched, total, worst = score.compare_with_published(result, published)
    assert (matched, total) == (15, 15) and worst < 1e-6
    for spoil in (lambda g: g.pop("our_reader"), lambda g: g["ranking_accuracy"].pop("rule_table"),
                  lambda g: g["our_reader"].pop(), lambda g: g["counting_model"].__setitem__(2, float("nan"))):
        for side in (0, 1):
            pair = [copy.deepcopy(result), copy.deepcopy(published)]
            spoil((pair[0] if side == 0 else pair[1]["groups"])["riichi"])
            with pytest.raises(ValueError, match="missing or incomplete"):
                score.compare_with_published(*pair)


@pytest.mark.filterwarnings("error")
def test_few_games_give_no_interval_instead_of_nan(public):
    key, answers = public
    first_day = key["day"].min()
    calibration, scored = (np.unique(key["game"][key["day"] == day])[:40] for day in (first_day, first_day + 1))
    for n in (1, 30):
        some = some_games(key, answers, np.r_[calibration, scored[:n]])
        result = score.score(*some)
        result["share_of_our_reading_model"] = score.information_shares(*some, draws=500)
        json.dumps(result, allow_nan=False)
        report = score.report(result)
        assert (result["open_late"]["our_reader"] is None) == (n == 1)
        assert n > 1 or report.count("too few games") >= 3 * len(some[1])


def test_missing_calibration_games_are_named(public):
    key, answers = public
    scored = np.unique(key["game"][key["day"] > key["day"].min()])[:3]
    without_riichi = [g for g in np.unique(key["game"][key["day"] == key["day"].min()])
                      if not (key["kinds"][key["game"] == g] & 1).any()][:1]
    with pytest.raises(ValueError, match="no question about an opponent in riichi"):
        score.score(*some_games(key, answers, np.r_[scored, without_riichi]))


def test_a_question_file_that_is_too_short_is_refused(tmp_path, monkeypatch):
    monkeypatch.setattr(count_patterns, "questions", lambda data, limit: iter(()))
    with pytest.raises(ValueError, match="ends after 0 questions"):
        count_patterns.answer(limit=10)


@pytest.mark.parametrize("program, arguments", [
    (count_patterns, ["--limit", "5", "--out", "x.npz"]),
    (count_patterns, ["--limit", "0"]),
    (count_patterns, ["--out", str(DATA_DIR / "answers" / "counting_model.npz")]),
    (rule_table, ["--out", str(DATA_DIR / "key.npz")]),
    (score, ["--out", str(DATA_DIR / "published_scores.json")]),
])
def test_partial_answers_and_the_published_files_are_not_written(program, arguments):
    with pytest.raises(SystemExit) as stop:
        program.main(arguments)
    assert stop.value.code == 2


def test_files_of_another_kind_are_explained(tmp_path, capsys):
    np.save(tmp_path / "array.npy", np.zeros(3))
    (tmp_path / "cut.npz").write_bytes((DATA_DIR / "answers" / "rule_table.npz").read_bytes()[:5000])
    np.savez(tmp_path / "shape.npz", p=np.zeros((3, 3)))
    for name, message in (("array.npy", "not a complete .npz"), ("cut.npz", "not a complete .npz"),
                          ("nowhere.npz", "does not exist"), ("shape.npz", "expected q, kind")):
        with pytest.raises(SystemExit) as stop:
            score.main(["--answers", str(tmp_path / name)])
        error = capsys.readouterr().err
        assert stop.value.code == 2 and message in error and name in error


def test_a_group_without_rows_has_no_scores(public):
    """No open hand at all in the scored games, as in a collection without claims."""
    key, answers = public
    key = {**key, "kinds": np.where(key["day"] == key["day"].min(), key["kinds"], key["kinds"] & 1)}
    games = np.r_[np.unique(key["game"][key["day"] == key["day"].min()])[:40], np.unique(key["game"])[-40:]]
    result = score.score(*some_games(key, answers, games))
    result["share_of_our_reading_model"] = score.information_shares(*some_games(key, answers, games), draws=500)
    assert result["open_early"]["rows"] == result["open_late"]["rows"] == 0 < result["riichi"]["rows"]
    assert score.report(result).count("too few games") >= 10
