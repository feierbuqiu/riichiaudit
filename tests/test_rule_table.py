"""The rule table reproduces its stored answers to the public benchmark."""

import itertools
import json

import numpy as np

from riichiaudit.benchmark import DATA_DIR, questions, rule_table
from riichiaudit.reader import view


def test_the_first_questions_are_answered_as_stored():
    table = json.loads(rule_table.TABLE.read_text(encoding="utf-8"))
    numbers, honours = (np.array(table[part]["rates"]) for part in ("number_tiles", "honours"))
    assert numbers.shape == (2, 5, 5, 3, 4, 4) and honours.shape == (2, 5, 4, 4)
    items = itertools.islice(questions(), 2000)
    batch = view.pack([view.look(x["ev"], x["seat"], view.ROOMS["throne"]) for x in items])
    q, kind = np.nonzero(batch["hand"])
    p = rule_table.answer(batch, numbers, honours)[q, :, kind]
    with np.load(DATA_DIR / "answers" / "rule_table.npz") as z:
        assert np.array_equal(z["q"][:len(q)], q) and np.array_equal(z["kind"][:len(q)], kind)
        assert np.abs(z["p"][:len(q)] - p).max() < 1e-12


def test_two_sided_waits_left_after_suji_and_kabe():
    visible, safe = np.zeros((1, 34), int), np.zeros((1, 34), bool)
    assert rule_table.two_sided_waits(visible, safe)[0, :9].tolist() == [1, 1, 1, 2, 2, 2, 1, 1, 1]
    safe[0, 4] = True                                        # the 5 is safe: no 3-4 on the 2, no 6-7 on the 8
    visible[0, 2] = 4                                        # all four 3s are visible: no 2-3, no 3-4
    assert rule_table.two_sided_waits(visible, safe)[0, :9].tolist() == [0, 0, 1, 1, 1, 2, 1, 0, 1]
