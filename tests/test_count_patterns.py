"""The wait-pattern counting model on the public benchmark: its stored answers can be regenerated, and its published
parameters have the stated size and only matter where a situation can occur."""

import itertools

import numpy as np
import pytest

from riichiaudit.benchmark import DATA_DIR, count_patterns, questions
from riichiaudit.benchmark import wait_patterns as B
from riichiaudit.reader import view

QUESTIONS = 300


@pytest.mark.parametrize("name, combinations_only", [("counting_model", False), ("combinations_only", True)])
def test_stored_answers_can_be_regenerated(name, combinations_only):
    q, kind, p = count_patterns.answer(limit=QUESTIONS, combinations_only=combinations_only)
    with np.load(DATA_DIR / "answers" / f"{name}.npz") as z:
        n = len(p)
        assert np.array_equal(z["q"][:n], q) and np.array_equal(z["kind"][:n], kind)
        assert np.abs(z["p"][:n] - p).max() < 1e-6
    assert q.max() == QUESTIONS - 1 and p.min() >= 0 and p.max() <= 1


def test_parameters_size_and_entries_that_cannot_occur():
    some = list(itertools.islice(questions(), QUESTIONS))
    positions = view.pack([view.look(x["ev"], x["seat"], count_patterns.ROOM) for x in some])
    state = positions["ost"].astype(int)
    masks = {"riichi": state & 1 == 1, "open": (state & 1 == 0) & (state >> 1 > 0)}
    rng = np.random.default_rng(1)
    for name, expected in (("riichi", 1040), ("open", 1206)):
        book = B.Book.published(name)
        occur = B.can_occur(name)
        assert book.size() == 1725
        assert sum(int(v.sum()) for v in occur.values()) == expected
        changed = dict(book.p)
        for part, short in B.NAMES.items():
            assert not np.any(book.p[short][~occur[part]]), part
            changed[short] = np.where(occur[part], book.p[short], rng.normal(size=book.p[short].shape))
        at, opponent = np.nonzero(masks[name])
        assert len(at) > 50
        share = count_patterns.model_shares(positions, at, opponent, name, book)
        other = count_patterns.model_shares(positions, at, opponent, name, B.Book(params=changed))
        assert np.array_equal(share, other)
        safe = (positions["gen"][at].astype(int) >> opponent[:, None]) & 1 == 1
        assert share[safe].max(initial=0) < 1e-9 and 0 <= share.min() and share.max() <= 1 + 1e-12
