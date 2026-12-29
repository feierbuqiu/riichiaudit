"""Dependency register: which programs, data and earlier results each result rests on, so that when something below
turns out wrong one can find what must be checked again and leave the rest alone.

    python -m riichiaudit.guards.lineage --list lineage.json --uses src/mypackage/features.py
    python -m riichiaudit.guards.lineage --list lineage.json --uses R-12
    python -m riichiaudit.guards.lineage --list lineage.json --check

``lineage.json`` is ``{"results": [{"id": "R-12", "name": ..., "state": ..., "programs": [paths], "report": path,
"on": [ids this result rests on], "note": ...}]}``; paths are relative to ``--root``.  Which program imports which
is read from the sources, not typed in.  ``--check`` reports missing files, results resting on a withdrawn result
(state starting with "withdrawn") and programs still calling a retired function (see ``guards.retired``).
"""

from __future__ import annotations

import argparse
import ast
import importlib
import json
import sys
from pathlib import Path


class Sources:
    def __init__(self, root: Path):
        self.root = Path(root).resolve()
        self.packages = [p for p in (self.root / "src").glob("*") if (p / "__init__.py").exists()]
        self._trees: dict[Path, ast.Module] = {}
        self._direct: dict[Path, frozenset] = {}

    def tree(self, f: Path) -> ast.Module:
        if f not in self._trees:
            try:
                self._trees[f] = ast.parse(f.read_text(encoding="utf-8-sig"))
            except SyntaxError:
                self._trees[f] = ast.parse("")
        return self._trees[f]

    def direct(self, f: Path) -> frozenset:
        """Project files that ``f`` imports: modules of the packages under src/, of its own folder, and of folders
        named in strings (paths added to sys.path)."""
        if f in self._direct:
            return self._direct[f]
        t = self.tree(f)
        words = {x.value for x in ast.walk(t) if isinstance(x, ast.Constant) and isinstance(x.value, str)
                 and len(x.value) < 60}
        dirs = [f.parent]
        for w in words:
            for part in w.replace("\\", "/").split("/"):
                if part:
                    dirs += [d for d in (f.parent / part, f.parent.parent / part, self.root / part) if d.is_dir()]
            if (f.parent.parent / w).is_dir():
                dirs.append(f.parent.parent / w)
        out = set()
        names_of_packages = {p.name for p in self.packages}
        for x in ast.walk(t):
            names = []
            if isinstance(x, ast.Import):
                names = [a.name for a in x.names]
            elif isinstance(x, ast.ImportFrom) and x.module and not x.level:
                names = [x.module] + [x.module + "." + a.name for a in x.names]
            for n in names:
                relative = n.replace(".", "/") + ".py"
                if n.split(".")[0] in names_of_packages:
                    g = self.root / "src" / relative
                    if g.exists():
                        out.add(g)
                else:
                    out |= {d / relative for d in dirs[:200] if (d / relative).exists()}
        self._direct[f] = frozenset(g.resolve() for g in out)
        return self._direct[f]

    def closure(self, files) -> set:
        seen, todo = set(), [Path(f).resolve() for f in files]
        while todo:
            f = todo.pop()
            if f not in seen:
                seen.add(f)
                todo += self.direct(f)
        return seen

    def programs(self, result: dict) -> list[Path]:
        out = []
        for p in result["programs"]:
            q = self.root / p
            out += sorted(q.glob("*.py")) if q.is_dir() else [q]
        return out


class Register:
    def __init__(self, path: Path, root: Path):
        self.results = json.loads(Path(path).read_text(encoding="utf-8"))["results"]
        self.by_id = {r["id"]: r for r in self.results}
        self.sources = Sources(root)

    def above(self, ids) -> set:
        """Results resting on these, level by level."""
        out = set(ids)
        while True:
            more = {r["id"] for r in self.results if set(r["on"]) & out} - out
            if not more:
                return out - set(ids)
            out |= more

    def uses(self, target: str) -> list[str]:
        """Ids using a program (directly or through imports), or the result itself for an id."""
        if target in self.by_id:
            return [target]
        f = (self.sources.root / target).resolve()
        return [r["id"] for r in self.results if f in self.sources.closure(self.sources.programs(r))]

    def check(self) -> list[str]:
        from riichiaudit.guards.retired import RETIRED

        problems = []
        withdrawn = {r["id"] for r in self.results if r["state"].startswith("withdrawn")}
        old = {fn for functions in RETIRED.values() for fn in functions}
        for r in self.results:
            for p in r["programs"] + ([r["report"]] if r.get("report") else []):
                if not (self.sources.root / p).exists():
                    problems.append(f"missing file: {r['id']} {p}")
            for below in r["on"]:
                if below not in self.by_id:
                    problems.append(f"not registered: {r['id']} rests on {below}")
                elif below in withdrawn and r["id"] not in withdrawn:
                    problems.append(f"rests on a withdrawn result: {r['id']} <- {below}")
            used = set()
            for f in self.sources.programs(r):
                if f.exists():
                    for x in ast.walk(self.sources.tree(f)):
                        if isinstance(x, (ast.Attribute, ast.Name)):
                            name = x.attr if isinstance(x, ast.Attribute) else x.id
                            if name in old:
                                used.add(name)
            if used and r["id"] not in withdrawn and "retired" not in r.get("note", ""):
                problems.append(f"program still uses retired functions: {r['id']} {sorted(used)}")
        return problems

    def line(self, i: str) -> str:
        r = self.by_id[i]
        return f"{r['id']:<10} {r['name']}  [{r['state']}]" + (f"  {r['report']}" if r.get("report") else "")


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--list", type=Path, required=True)
    parser.add_argument("--root", type=Path, default=Path("."))
    parser.add_argument("--uses")
    parser.add_argument("--check", action="store_true")
    parser.add_argument("--retired", help="module that registers retired functions, imported before --check")
    args = parser.parse_args(argv)
    register = Register(args.list, args.root)
    if args.uses:
        hit = register.uses(args.uses)
        print("this result:" if args.uses in register.by_id else "results using it:")
        for i in hit:
            print("  " + register.line(i))
        up = register.above(hit)
        print("and resting on those:")
        for r in register.results:
            if r["id"] in up - set(hit):
                print("  " + register.line(r["id"]))
    if args.check:
        if args.retired:
            importlib.import_module(args.retired)
        problems = register.check()
        for p in problems:
            print(p)
        print(f"{len(register.results)} results registered, {len(problems)} to look at")
        return 1 if problems else 0
    return 0


if __name__ == "__main__":
    sys.exit(main())
