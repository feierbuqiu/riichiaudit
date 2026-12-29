"""Every kind of damaged receipt must be refused, and complete receipts must pass."""

import json
import shutil

import pytest

from riichiaudit.guards.receipts import ReceiptError, Receipts, adopt

KEYS = {("full", s) for s in range(4)} | {("veto", s) for s in range(4)}
CONFIG = {"table": "demo", "dtype": "float32", "eps": 1e-4, "code": {"a.py": "1" * 64}}
SEED0 = 97000000
FIRST, SECOND = "chunk_000000_000003.jsonl", "chunk_000003_000005.jsonl"


def key_of(r):
    return r["arm"], r["seat"]


def check_row(r):
    ok = r["engines"][r["seat"]] == "focus" and r["engines"].count("other") == 3
    return None if ok else "wrong engine in the focus seat"


def rows(lo, hi):
    return [{"index": i, "seed": SEED0 + 1000 * i, "arm": a, "seat": s,
             "engines": ["focus" if t == s else "other" for t in range(4)], "pt": [1, 2, 3, 4]}
            for i in range(lo, hi) for a, s in sorted(KEYS)]


def open_(d, config=CONFIG):
    return Receipts(d, config, KEYS, SEED0, key_of, check_row)


@pytest.fixture
def folder(tmp_path):
    d = tmp_path / "run"
    g = open_(d)
    g.save(0, 3, rows(0, 3))
    g.save(3, 5, rows(3, 5))
    return d


def rewrite(d, name, change, remark=False):
    path = d / name
    r = change([json.loads(x) for x in path.read_text(encoding="utf-8").splitlines()])
    path.write_bytes("".join(json.dumps(x) + "\n" for x in r).encode("utf-8"))
    if remark:  # the recorded hash too: "written wrong in the first place"
        open_(d)._mark(path, len(r))


def test_complete_receipts_load(folder):
    by = open_(folder).load(5)
    assert len(by) == 5 and all(set(v) == KEYS for v in by.values())
    assert open_(folder).done(0, 3) and not open_(folder).done(5, 7)


def cut(d):
    (d / FIRST).write_bytes((d / FIRST).read_bytes()[:-20])


@pytest.mark.parametrize("damage", [
    lambda d: rewrite(d, FIRST, lambda r: r + [r[0]], True),                              # a board written twice
    lambda d: rewrite(d, FIRST, lambda r: r + [dict(r[0], pt=[9, 9, 9, 9])], True),      # twice, with other numbers
    cut,                                                                                  # truncated
    lambda d: rewrite(d, SECOND, lambda r: r[1:], True),                                  # a board missing
    lambda d: rewrite(d, SECOND, lambda r: [dict(r[0], seed=1)] + r[1:], True),           # wrong seed
    lambda d: rewrite(d, SECOND, lambda r: [dict(r[0], engines=["other"] * 4)] + r[1:], True),
    lambda d: rewrite(d, FIRST, lambda r: [dict(r[0], pt=[5, 5, 5, 5])] + r[1:]),         # edited afterwards
    lambda d: shutil.copy(d / FIRST, d / "chunk_000002_000005.jsonl"),                    # overlapping ranges
    lambda d: ((d / SECOND).unlink(), (d / SECOND.replace(".jsonl", ".ok.json")).unlink()),  # seeds missing
    lambda d: (d / SECOND.replace(".jsonl", ".ok.json")).unlink(),                        # never registered
])
def test_damaged_receipts_are_refused(folder, damage):
    damage(folder)
    with pytest.raises(ReceiptError):
        open_(folder).load(5)


def test_truncation_is_seen_when_resuming(folder):
    cut(folder)
    with pytest.raises(ReceiptError):
        open_(folder).done(0, 3)


@pytest.mark.parametrize("config", [dict(CONFIG, dtype="float16"), dict(CONFIG, eps=1e-2),
                                    dict(CONFIG, code={"a.py": "2" * 64})])
def test_other_settings_refuse_to_resume(folder, config):
    with pytest.raises(ReceiptError):
        open_(folder, config)


def test_overlapping_batch_and_overwrite_are_refused(folder):
    with pytest.raises(ReceiptError):
        open_(folder).done(0, 4)
    with pytest.raises(ReceiptError):
        open_(folder).save(0, 3, rows(0, 3))


def test_old_folder_must_be_adopted_after_checking(folder):
    (folder / "manifest.json").unlink()
    with pytest.raises(ReceiptError):
        open_(folder)
    for p in folder.glob("*.ok.json"):
        p.unlink()
    adopt(folder, CONFIG, KEYS, SEED0, key_of, check_row)
    assert len(open_(folder).load(5)) == 5


def test_old_folder_with_a_missing_board_is_not_adopted(folder):
    for p in list(folder.glob("*.ok.json")) + [folder / "manifest.json"]:
        p.unlink()
    rewrite_rows = [json.loads(x) for x in (folder / FIRST).read_text(encoding="utf-8").splitlines()][1:]
    (folder / FIRST).write_bytes("".join(json.dumps(x) + "\n" for x in rewrite_rows).encode("utf-8"))
    with pytest.raises(ReceiptError):
        adopt(folder, CONFIG, KEYS, SEED0, key_of, check_row)
