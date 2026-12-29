"""A circuit breaker for functions found to be wrong: calling one raises.

Old modules may be frozen (their hashes are in freeze records) while some of their functions are still used by new
programs, so they can be neither edited nor banned as a whole.  Instead, register the wrong functions before those
modules are imported; when a module loads, the registered functions are wrapped to raise.

    from riichiaudit.guards import retired
    retired.register("mypackage.old", "shuffle_river", "it moves the riichi tile around")
    retired.install()

To reproduce old numbers only, set the environment variable RIICHIAUDIT_REPRODUCE_RETIRED=1; a warning is printed once,
and numbers produced this way must not be quoted.
"""

from __future__ import annotations

import functools
import importlib.abc
import os
import sys

FLAG = "RIICHIAUDIT_REPRODUCE_RETIRED"

# module -> {function: (when the call counts as retired, reason)}
RETIRED: dict = {}
_warned: set = set()


class RetiredError(RuntimeError):
    """A function found to be substantially wrong was called."""


def register(module: str, function: str, why: str, when=lambda args, kwargs: True) -> None:
    """``when(args, kwargs)`` can restrict the ban to certain calls (for instance one option of a function)."""
    RETIRED.setdefault(module, {})[function] = (when, why)


def _shell(name, fn, when, why):
    @functools.wraps(fn)
    def guarded(*args, **kwargs):
        if when(args, kwargs):
            if os.environ.get(FLAG) != "1":
                raise RetiredError(f"{name} is retired: {why}. To reproduce old numbers only, set {FLAG}=1.")
            if name not in _warned:
                _warned.add(name)
                print(f"warning: using the retired {name} to reproduce old numbers; do not quote the results",
                      file=sys.stderr)
        return fn(*args, **kwargs)

    guarded.__retired__ = why
    return guarded


class _Loader(importlib.abc.Loader):
    """Loads with the module's own loader, then wraps its retired functions.  The original loader is not changed: some
    loaders load many modules."""

    def __init__(self, loader, functions):
        self.loader, self.functions = loader, functions

    def create_module(self, spec):
        create = getattr(self.loader, "create_module", None)
        return create(spec) if create else None

    def exec_module(self, module):
        self.loader.exec_module(module)
        for fn, (when, why) in self.functions.items():
            setattr(module, fn, _shell(f"{module.__name__}.{fn}", getattr(module, fn), when, why))

    def __getattr__(self, item):
        return getattr(self.loader, item)


class _Finder(importlib.abc.MetaPathFinder):
    def find_spec(self, name, path=None, target=None):
        if name not in RETIRED:
            return None
        for other in sys.meta_path:
            if other is self or not hasattr(other, "find_spec"):
                continue
            spec = other.find_spec(name, path, target)
            if spec is not None and spec.loader is not None:
                spec.loader = _Loader(spec.loader, RETIRED[name])
                return spec
        return None


def install() -> None:
    """Call once, after registering and before the registered modules are imported."""
    if any(isinstance(f, _Finder) for f in sys.meta_path):
        return
    loaded = [m for m in RETIRED if m in sys.modules]
    if loaded:
        raise RuntimeError(f"install the breaker before importing {loaded}")
    sys.meta_path.insert(0, _Finder())
