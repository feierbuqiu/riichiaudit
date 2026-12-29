"""The two rewritings, checked on the published problems (no game records needed)."""

import gzip
import json

import numpy as np
import pytest

from riichiaudit.consistency import score
from riichiaudit.consistency.rewrite import exchange, mask, swap_suits
from riichiaudit.consistency.score import exact_interval, further_copies_visible, held_kinds, visible_copies


def problems(name):
    path = score.DATA_DIR / "problems" / f"{name}.jsonl.gz"
    with gzip.open(path, "rt", encoding="utf-8") as f:
        return [json.loads(line) for line in f]


def test_suit_swap_is_its_own_inverse_and_matches_the_published_versions():
    rows = problems("suit_swap")
    assert len(rows) == 5000
    for p in rows:
        assert swap_suits(p["events"]) == p["events_swapped"]
        assert swap_suits(p["events_swapped"]) == p["events"]


def test_exchange_trades_two_forced_discards_only():
    rows = problems("riichi_swap")
    assert len(rows) == 1712
    for p in rows:
        swapped = exchange(p["events"])
        assert swapped == p["events_swapped"]
        assert exchange(swapped) == p["events"]
        changed = [i for i, (a, b) in enumerate(zip(p["events"], swapped)) if a != b]
        assert len(changed) in (2, 4)  # the two discards, and the draws when they are visible


def test_mask_hides_other_hands():
    events = [{"type": "start_kyoku", "tehais": [["1m"] * 13] * 4}, {"type": "tsumo", "actor": 1, "pai": "2m"}]
    seen = mask(events, 0)
    assert seen[0]["tehais"][1] == ["?"] * 13 and seen[0]["tehais"][0] == ["1m"] * 13
    assert seen[1]["pai"] == "?"


def test_exact_interval_matches_scipy():
    beta = pytest.importorskip("scipy.stats").beta
    for k, n in [(0, 5000), (1, 7), (4, 5000), (5, 1712), (14, 5000), (187, 1712), (281, 5000), (366, 1712),
                 (1712, 1712), (4999, 5000)]:
        low, high = exact_interval(k, n)
        assert low == pytest.approx(0.0 if k == 0 else beta.ppf(0.005, k, n - k + 1), abs=1e-12)
        assert high == pytest.approx(1.0 if k == n else beta.ppf(0.995, k + 1, n - k), abs=1e-12)


def test_an_added_kan_takes_one_tile_from_the_hand():
    hidden = ["?"] * 13
    start = {"type": "start_kyoku", "dora_marker": "E", "tehais": [["1m", "1m", "5mr", "9p"], hidden, hidden, hidden]}
    events = [start, {"type": "dahai", "actor": 1, "pai": "1m"},
              {"type": "pon", "actor": 0, "target": 1, "pai": "1m", "consumed": ["1m", "1m"]},
              {"type": "tsumo", "actor": 0, "pai": "1m"},
              {"type": "kakan", "actor": 0, "pai": "1m", "consumed": ["1m", "1m", "1m"]}]
    p = {"seat": 0, "events": events}
    assert held_kinds(p) == [17]                     # the red five is left out, the four 1m are open
    seen = visible_copies(p)
    assert seen[0] == 4 and seen[4] == 1 and seen[17] == 1 and seen[27] == 1 and seen.sum() == 7


def test_visible_copies_in_the_published_problems():
    rows = problems("riichi_swap")
    assert max(int(visible_copies(p).max()) for p in rows) <= 4
    assert sum(further_copies_visible(p) for p in rows) == 1255


def test_the_printed_table_reads_the_published_totals():
    text = score.table7()
    assert "average of the largest change" in text and "1.06 (1.00 to 1.13)" in text
    assert "147 of 147" in text and "79 (4.6%; 3.4 to 6.1)" in text
    assert "Limit for correct values *: all positions 3.86" in text and "-0.15 (-0.18 to -0.11)" in text


def test_counts_behind_the_limit():
    counts = score.load_counts()
    assert counts.sum(0).tolist() == [3080, 58, 2949, 2233, 14, 2171]
    assert len(counts) == 1762 and (counts[:1712, 2] >= 1).all() and (counts[1712:, 2] == 0).all()
    assert round(score.legitimate_limit(3080, 58, 2949), 2) == 3.86
    assert round(score.legitimate_limit(2233, 14, 2171), 2) == 1.28


def test_the_bound_on_the_average_holds_whatever_the_distribution():
    """E[max(a, b) | S] <= 2p(1-p)/q with q = Pr(S): exact check on random distributions of pairs of histories."""
    rng = np.random.default_rng(3)
    for _ in range(200):
        common = rng.random(6)                                  # mass that passes in both versions, equal on both sides
        lost = rng.random((6, 2)) * rng.choice([0, 0, 1], (6, 2))   # mass that fails, seen from either side
        total = 2 * common.sum() + lost.sum()
        a, b = (lost[:, i] / (common + lost[:, i]) for i in (0, 1))
        p, q = lost.sum() / total, 2 * common.sum() / total
        assert (common * np.maximum(a, b)).sum() / common.sum() <= 2 * p * (1 - p) / q + 1e-12


def test_largest_change_of_our_model_against_the_limit():
    ours = score.our_reader()["riichi_swap"]
    r = ours["largest_change"]
    assert ours["positions_further"] == 1255
    assert round(r["all"]["as stated"][0], 2) == 1.06 and round(r["further"]["as stated"][0], 2) == 0.98
    assert round(r["further"]["calibrated"][0], 2) == 0.74
    low, high = r["further"]["calibrated, excess over the limit"][1:]
    assert low < 0 < high


def test_margin_counts_red_and_ordinary_fives_as_one_choice():
    assert score.margin({"5m": 0.36, "5mr": 0.34, "1s": 0.30}) == pytest.approx(0.06)
    assert score.margin({"riichi": 0.7}) == pytest.approx(0.7)


def test_thresholds_are_met_by_decimal_fractions_that_equal_them():
    """0.35 - 0.25 and 0.15 - 0.10 fall short of 0.10 and 0.05 in binary; they count like 0.40 - 0.30 and 0.05 - 0."""
    assert 0.35 - 0.25 < score.LEAD and 0.15 - 0.10 < score.MOVED
    for top, second in ((0.35, 0.25), (0.40, 0.30)):
        assert score.reaches(score.margin({"1m": top, "9m": second}), score.LEAD)
    assert score.reaches(np.array([0.15 - 0.10, 0.05 - 0.0]), score.MOVED).all()
    assert not score.reaches(np.array([0.049999, 0.0]), score.MOVED).any()


def answer_lines(tmp_path, rows):
    path = tmp_path / "answers.jsonl"
    path.write_text("".join(json.dumps(r) + "\n" for r in rows), encoding="utf-8")
    return path


def first_legal_moves(name, **more):
    """One answer for each version of each problem: the first legal discard, in the tile names of the version."""
    rows = []
    for p in problems(score.FILES[name]):
        for version in score.VERSIONS:
            move = p["can_discard"][0]
            if name == "suit" and version == "swapped":
                move = move.translate(score.SWAP)
            rows.append({"id": p["id"], "version": version, "discard": move, **more})
    return rows


def test_our_answers_in_the_format_for_other_models(tmp_path):
    """The stored answers of our model, written as JSON lines and scored like those of any other model."""
    rows = score.load("riichi")
    with np.load(score.DATA_DIR / "answers" / "reader_riichi_swap.npz") as z:
        score.write_answers(tmp_path / "riichi.jsonl", rows, z["danger"])
    text = score.score_answers(tmp_path / "riichi.jsonl", "riichi")
    assert "five points or more: 5 of 1712" in text and "as stated: 1.06 (1.00 to 1.13)" in text


def test_scoring_the_answers_of_another_model(tmp_path):
    """A model that always makes the same choice and states 10% for every tile changes nothing."""
    rows = first_legal_moves("riichi", danger=[[0.1] * 34] * 3)
    text = score.score_answers(answer_lines(tmp_path, rows), "riichi")
    assert "first choice changed: 0 of 1712" in text and "five points or more: 0 of 1712" in text


@pytest.mark.parametrize("change, message", [
    (lambda rows: rows.pop(), "1 answers are missing"),
    (lambda rows: rows.append(rows[0]), "answered twice"),
    (lambda rows: rows[0].update(id=-1), "unknown problem"),
    (lambda rows: rows[2].update(id=True), "unknown problem"),
    (lambda rows: rows[0].update(discard="9z"), "not legal"),
    (lambda rows: rows[0].update(discard=rows[0]["discard"] + "r"), "not legal"),
    (lambda rows: rows[0].pop("discard"), "needs a discard"),
    (lambda rows: rows[0].update(danger=[[0.1] * 34]), "danger must be"),
    (lambda rows: rows[0].update(danger=[[0.1] * 34, [0.1] * 34, [0.1] * 33 + [None]]), "danger must be"),
    (lambda rows: rows[0].update(danger=[[0.1] * 34, [0.1] * 34, [0.1] * 33 + [float("nan")]]), "danger must be"),
    (lambda rows: rows[0].update(probabilities={rows[0]["discard"]: 1.2}), "between 0 and 1"),
    (lambda rows: rows[0].update(probabilities={"9z": 0.5}), "not legal"),
    (lambda rows: rows[0].update(probabilities={rows[0]["discard"]: 0.0}), "highest one"),
    (lambda rows: rows[0].update(probabilities={rows[0]["discard"]: 0.35}), "left out"),
    (lambda rows: rows[1].update(danger=[[0.1] * 34] * 3), "the first one has"),
])
def test_impossible_answers_are_refused(tmp_path, change, message):
    rows = first_legal_moves("suit")
    change(rows)
    with pytest.raises(ValueError, match=message):
        score.score_answers(answer_lines(tmp_path, rows), "suit")


@pytest.mark.parametrize("scale, too_small", [(1.0, "none"), (0.1, "all"), (0.1, "one")])
def test_probabilities_of_all_moves_must_add_up(tmp_path, scale, too_small):
    """Numbers that are ten times too small would hide a contradiction, also where only one answer has them."""
    rows, asked = first_legal_moves("riichi"), problems("riichi_swap")
    for i, row in enumerate(rows):
        p = asked[i // 2]
        others = {score.choice(t) for t in p["can_discard"]} - {row["discard"]}
        others |= {"riichi"} if p["can_riichi"] else set()
        by = 1.0 if too_small == "one" and i != 5 else scale
        row["probabilities"] = {row["discard"]: 0.7 * by, **{t: 0.3 * by / len(others) for t in others}}
    path = answer_lines(tmp_path, rows)
    if scale == 1:
        assert "first choice changed: 0 of 1712" in score.score_answers(path, "riichi")
    else:
        with pytest.raises(ValueError, match="add up to 0.10 and not to 1"):
            score.score_answers(path, "riichi")


@pytest.mark.parametrize("content, message", [
    (b"id,version,discard\n", "not JSON"),
    (b"[1, 2]\n", "one answer"),
    ("{}\n".encode("utf-16"), "not a text file in UTF-8"),
    (None, "No such file"),
])
def test_files_of_another_kind_are_explained(tmp_path, capsys, content, message):
    path = tmp_path / "answers.jsonl"
    if content is not None:
        path.write_bytes(content)
    with pytest.raises(SystemExit) as stop:
        score.main([str(path), "riichi"])
    error = capsys.readouterr().err
    assert stop.value.code == 2 and message in error and "'riichi'" in error and "answers.jsonl" in error


def test_a_byte_order_mark_does_no_harm(tmp_path):
    """Windows PowerShell writes one."""
    path = answer_lines(tmp_path, first_legal_moves("riichi"))
    path.write_bytes(b"\xef\xbb\xbf" + path.read_bytes())
    assert "first choice changed: 0 of 1712" in score.score_answers(path, "riichi")


def test_the_discard_must_be_the_most_probable_move(tmp_path):
    rows = first_legal_moves("riichi")
    for row, p in zip(rows[::2], problems("riichi_swap")):
        other = next(t for t in p["can_discard"] if score.choice(t) != score.choice(row["discard"]))
        row["probabilities"] = {row["discard"]: 0.2, other: 0.7}
        break
    rows = [{**r, "probabilities": r.get("probabilities", {r["discard"]: 1.0})} for r in rows]
    with pytest.raises(ValueError, match="highest one"):
        score.score_answers(answer_lines(tmp_path, rows), "riichi")


def test_contradictions_need_a_known_margin_on_both_sides(tmp_path):
    """The first two choices trade places: a contradiction if both margins reach ten points, whatever the binary
    rounding, and otherwise a change with a small margin."""
    a, b, c, d = sorted({score.choice(t) for t in problems("riichi_swap")[0]["can_discard"]})[:4]
    for top, second, contradictions in ((0.35, 0.25, 1), (0.35, 0.34, 0)):
        rows = [{**r, "probabilities": {r["discard"]: 1.0}} for r in first_legal_moves("riichi")]
        rows[0].update(discard=a, probabilities={a: top, b: second, c: 0.15, d: 0.15})
        rows[1].update(discard=b, probabilities={b: top, a: second, c: 0.15, d: 0.15})
        text = score.score_answers(answer_lines(tmp_path, rows), "riichi")
        assert "first choice changed: 1 of 1712" in text
        assert f"and {contradictions} had a margin of at least 10 points in both" in text


def test_calibration_has_no_step_at_the_smallest_probability():
    """Danger values on either side of 1e-6 differ by nothing of substance, before and after the calibration."""
    rows = problems("riichi_swap")
    danger = np.zeros((len(rows), 2, 3, 34))
    danger[:, 1] = 1e-6
    assert score.largest_change("riichi", rows, score.calibrated(rows, danger)).max() < 1e-6
