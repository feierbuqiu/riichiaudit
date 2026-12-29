"""Our reading model, loaded from the weights in the repository, gives the stored answers."""

import hashlib

import numpy as np
import pytest

pytest.importorskip("torch")

from riichiaudit.benchmark import DATA_DIR as BENCHMARK  # noqa: E402
from riichiaudit.benchmark import answer as benchmark_answer  # noqa: E402
from riichiaudit.consistency import answer as consistency_answer  # noqa: E402
from riichiaudit.consistency import score  # noqa: E402
from riichiaudit.reader import view  # noqa: E402
from riichiaudit.reader.live import WEIGHTS, Reader  # noqa: E402

GAP = 0.005  # the stored answers were computed in half precision on a graphics card


@pytest.fixture(scope="module")
def reader():
    return Reader()


@pytest.mark.parametrize("name", [WEIGHTS.name, "habits/discard_habit.n4", "habits/riichi_habit.txt"])
def test_the_weights_are_the_released_ones(name):
    data = (WEIGHTS.parent / name).read_bytes()
    row = f"| `{name}` | {len(data):,} bytes | `{hashlib.sha256(data).hexdigest()}` |"
    assert row in (WEIGHTS.parent / "README.md").read_text(encoding="utf-8")


@pytest.mark.parametrize("name", ["suit", "riichi"])
def test_the_consistency_tests_are_answered_as_stored(reader, name):
    danger = consistency_answer.answer(reader, score.load(name)[:16])
    with np.load(score.DATA_DIR / "answers" / consistency_answer.STORED[name]) as z:
        assert np.abs(danger - z["danger"][:16]).max() < GAP


@pytest.mark.parametrize("program, out", [(benchmark_answer, BENCHMARK / "answers" / "our_reader.npz"),
                                          (consistency_answer, score.DATA_DIR / "answers")])
def test_the_stored_answers_are_not_replaced(program, out):
    with pytest.raises(SystemExit) as stop:
        program.main(["--out", str(out)])
    assert stop.value.code == 2


def test_an_empty_batch_has_empty_answers(reader):
    assert [x.shape for x in reader.ask(view.pack([]))] == [(0, 3, 34), (0, 3, 34), (0, 3)]


def test_the_benchmark_is_answered_as_stored(reader):
    r = benchmark_answer.answer(reader, BENCHMARK, limit=64, batch=64)
    with np.load(BENCHMARK / "answers" / "our_reader.npz") as z:
        rows = z["q"] < 64
        assert np.abs(r[z["q"][rows], :, z["kind"][rows]] - z["p"][rows]).max() < GAP
