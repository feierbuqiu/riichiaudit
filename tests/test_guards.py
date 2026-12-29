"""Freeze records, the dependency register, the retired-function breaker, job dependencies and budget planning."""

import importlib
import importlib.util
import json
import sys

import numpy as np
import pytest

from riichiaudit.guards import blind_budget, freeze, lineage, retired, upstream


def write(path, text):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(text, encoding="utf-8")


def test_two_freezes_and_a_changed_file(tmp_path):
    for name in ("plan.md", "fields.py", "tables.py", "discovery.json"):
        write(tmp_path / name, name)
    freeze.make("S1", 1, 1, [("plan", "plan.md"), ("definitions", "fields.py")], tmp_path)
    second = [("script", "tables.py"), ("discovery_result", "discovery.json")]
    freeze.make("S1", 1, 2, second, tmp_path, previous="freezes/S1/S1_freeze1_v1.json")
    record = tmp_path / "freezes/S1/S1_freeze2_v1.json"
    assert freeze.verify(record, tmp_path) == []
    with pytest.raises(FileExistsError):
        freeze.make("S1", 1, 1, [("plan", "plan.md"), ("definitions", "fields.py")], tmp_path)
    write(tmp_path / "plan.md", "changed after freezing")
    problems = freeze.verify(record, tmp_path)
    assert any("plan.md has changed" in p for p in problems)


def test_freeze_needs_its_kinds(tmp_path):
    write(tmp_path / "plan.md", "x")
    with pytest.raises(ValueError):
        freeze.make("S1", 1, 1, [("plan", "plan.md")], tmp_path)


def test_register_follows_imports_and_withdrawn_results(tmp_path):
    write(tmp_path / "src/pkg/__init__.py", "")
    write(tmp_path / "src/pkg/base.py", "def f():\n    return 1\n")
    write(tmp_path / "studies/a/run.py", "from pkg.base import f\n")
    write(tmp_path / "studies/b/run.py", "x = 1\n")
    results = [{"id": "R1", "name": "one", "state": "locked", "programs": ["studies/a/run.py"], "on": []},
               {"id": "R2", "name": "two", "state": "locked", "programs": ["studies/b/run.py"], "on": ["R1"]}]
    write(tmp_path / "lineage.json", json.dumps({"results": results}))
    register = lineage.Register(tmp_path / "lineage.json", tmp_path)
    assert register.uses("src/pkg/base.py") == ["R1"]
    assert register.above(["R1"]) == {"R2"}
    assert register.check() == []
    results[0]["state"] = "withdrawn"
    write(tmp_path / "lineage.json", json.dumps({"results": results}))
    assert any("withdrawn" in p for p in lineage.Register(tmp_path / "lineage.json", tmp_path).check())


def test_retired_function_raises(tmp_path, monkeypatch):
    write(tmp_path / "old_module_for_test.py", "def good():\n    return 1\n\ndef bad(x=True):\n    return 2\n")
    monkeypatch.syspath_prepend(str(tmp_path))
    monkeypatch.setattr(retired, "RETIRED", {})
    monkeypatch.setattr(sys, "meta_path", list(sys.meta_path))
    retired.register("old_module_for_test", "bad", "it is wrong", when=lambda a,
                     k: bool(a[0] if a else k.get("x", True)))
    retired.install()
    import old_module_for_test as old

    assert old.good() == 1
    assert old.bad(False) == 2
    with pytest.raises(retired.RetiredError):
        old.bad()
    monkeypatch.setenv(retired.FLAG, "1")
    assert old.bad() == 2
    del sys.modules["old_module_for_test"]


class SharedLoader:
    """One loader for many modules, as some import hooks use."""

    def create_module(self, spec):
        return None

    def exec_module(self, module):
        module.bad = lambda: module.__name__


class SharedFinder:
    def __init__(self):
        self.loader = SharedLoader()

    def find_spec(self, name, path=None, target=None):
        if not name.startswith("shared_demo_"):
            return None
        return importlib.util.spec_from_loader(name, self.loader)


def test_retired_leaves_other_modules_of_a_shared_loader_alone(monkeypatch):
    finder = SharedFinder()
    monkeypatch.setattr(sys, "meta_path", [finder] + list(sys.meta_path))
    monkeypatch.setattr(retired, "RETIRED", {})
    retired.register("shared_demo_old", "bad", "it is wrong")
    retired.install()
    old = importlib.import_module("shared_demo_old")
    other = importlib.import_module("shared_demo_other")
    with pytest.raises(retired.RetiredError):
        old.bad()
    assert other.bad() == "shared_demo_other"
    for name in ("shared_demo_old", "shared_demo_other"):
        del sys.modules[name]


def test_job_waits_for_upstream(tmp_path):
    queue = tmp_path / "queue"
    (queue / "done").mkdir(parents=True)
    job = tmp_path / "20_next.sh"
    write(job, "# after: 10_first\necho next\n")
    assert upstream.why_not(queue, job)
    write(queue / "done/10_first.sh", "echo first\n")
    write(queue / "status.log", "12-01 10:00:00 START 10_first.sh\n12-01 10:01:00 DONE 10_first.sh 60s\n")
    assert upstream.why_not(queue, job) == []
    write(queue / "status.log", "12-01 10:00:00 FAIL 10_first.sh rc=1 2s\n")
    assert upstream.why_not(queue, job)


def test_budget_grows_with_noise():
    rng = np.random.default_rng(0)
    small = blind_budget.estimate(rng.normal(0, 10, (200, 2)), seconds=1.0)
    large = blind_budget.estimate(rng.normal(0, 40, (200, 2)), seconds=1.0)
    assert large["confirm_seeds_needed"] > small["confirm_seeds_needed"]
    with pytest.raises(ValueError):
        blind_budget.estimate(np.zeros((10, 2)), seconds=1.0)
