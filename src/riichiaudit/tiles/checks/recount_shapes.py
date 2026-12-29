"""Recount the one-shanten census by brute force and compare it with ``riichiaudit.tiles.ukeire_shapes``.

Compiles ``rust/ukeire-shapes`` (every concealed 13-tile hand up to suit permutation, mirroring and honor
permutation, with exact orbit weights), runs it and compares every cell, and the complete single-suit family hand by
hand.

    python -m riichiaudit.tiles.checks.recount_shapes --out ukeire_shapes_recount.json
"""
import argparse
import ctypes
import hashlib
import itertools
import json
from pathlib import Path
import sys
import time

from riichiaudit.tiles import ukeire_shapes as us
from riichiaudit.tiles import shape
from riichiaudit.tiles.checks import canonical, publish

SOURCE = Path(__file__).resolve().parents[4] / "rust" / "ukeire-shapes" / "src" / "lib.rs"
LABELS = {0: "chiitoi0", 1: "chiitoi1", 2: "plain"}
MOST = 4


def build_library():
    digest = hashlib.sha256(SOURCE.read_bytes()).hexdigest()[:16]
    suffix = shape.kernel_path().suffix
    return shape.compile_library(SOURCE, shape.cache_dir() / f"ukeire_shapes-{digest}{suffix}")


def load_library(path):
    lib = ctypes.CDLL(str(path))
    lib.layout.argtypes = (ctypes.c_size_t,)
    lib.layout.restype = ctypes.c_size_t
    lib.census.argtypes = (ctypes.POINTER(ctypes.c_uint64), ctypes.c_size_t)
    lib.census.restype = ctypes.c_uint64
    lib.evaluate.argtypes = (ctypes.c_char_p, ctypes.POINTER(ctypes.c_int64))
    lib.evaluate.restype = None
    return lib


def run_census(lib):
    shanten_at, cells_at, counters_at, out_len, kappa, lam = (lib.layout(i) for i in range(6))
    buffer = (ctypes.c_uint64 * out_len)()
    visited = lib.census(buffer, out_len)
    data = list(buffer)
    cells = {}
    for index in range(MOST * 3 * 16 * 16 * kappa * lam):
        count = data[cells_at + index]
        if count:
            rest, c = divmod(index, lam)
            rest, k = divmod(rest, kappa)
            rest, shapes = divmod(rest, 16)
            rest, atoms = divmod(rest, 16)
            most, label = divmod(rest, 3)
            cells[most + 1, LABELS[label], atoms, shapes, k, c] = count
    return {"visited": visited, "shanten": data[shanten_at:shanten_at + 9],
            "counters": data[counters_at:counters_at + 16], "cells": cells}


def limited(cells, limit):
    out = {}
    for (most, label, atoms, shapes, k, c), count in cells.items():
        if most <= limit:
            key = (label, atoms, shapes, k, c)
            out[key] = out.get(key, 0) + count
    return out


def digest(cells):
    return hashlib.sha256(canonical(sorted([*key, count] for key, count in cells.items()))).hexdigest()


def single_suit_family(lib):
    """All 13-tile hands inside one suit, one by one, against the class-based census."""
    cells = {}
    row = (ctypes.c_int64 * 8)()
    total = 0
    for part in itertools.product(range(5), repeat=9):
        if sum(part) != 13:
            continue
        total += 1
        lib.evaluate(bytes(part) + bytes(25), row)
        if row[0] == 7:
            key = (LABELS[row[4]], row[3], row[5], row[1], row[2])
            cells[key] = cells.get(key, 0) + 1
    census = us.shape_census(max_suits=1, honors=False)["cells"]
    same = {
        key: count // 3 for key, count in census.items()
    } == cells and all(c % 3 == 0 for c in census.values())
    return {"hands": total, "one_shanten": sum(cells.values()), "cells": len(cells), "equal_to_census": same}


def main(output):
    started = time.time()
    lib = load_library(build_library())
    census = run_census(lib)
    print(f"brute force: {census['visited']} representatives in {time.time() - started:.0f} s", flush=True)
    cells = census["cells"]
    agrees, compared = {}, {}
    for limit in (4, 3, 2):
        mine = limited(cells, limit)
        theirs = us.shape_census(max_copies=limit)["cells"]
        agrees[str(limit)] = mine == theirs
        compared[str(limit)] = len(mine)
    counters = census["counters"]
    result = {
        "version": 1, "source_sha256": hashlib.sha256(SOURCE.read_bytes()).hexdigest(),
        "representatives": census["visited"], "hands": counters[0],
        "shanten_histogram": {
            str(8 - value): count for value, count in enumerate(census["shanten"]) if count
        },
        "one_shanten": {
            "hands": sum(cells.values()), "orphan_shanten_at_most_one": counters[1],
            "without_atom_set": counters[2], "cell_overflow": counters[3],
            "rows_without_complete_atom": counters[4],
            "live_differs_from_structural_by_most_copies": {
                str(most + 1): counters[5 + most] for most in range(MOST)
            }
        },
        "cells_sha256": digest(cells), "cells_compared": compared, "agrees_with_census": agrees,
        "single_suit_family": single_suit_family(lib),
    }
    ok = (all(agrees.values()) and result["hands"] == 98_521_596_000
          and result["single_suit_family"]["equal_to_census"]
          and not counters[1] and not counters[2] and not counters[3] and not counters[4])
    result["all_checks_pass"] = ok
    data = canonical(result) + b"\n"
    publish(output, data)
    print(json.dumps({"all_checks_pass": ok, "sha256": hashlib.sha256(data).hexdigest(),
                      "seconds": round(time.time() - started)}))
    return 0 if ok else 1


if __name__ == "__main__":
    cli = argparse.ArgumentParser()
    cli.add_argument("--out", type=Path, default=Path("ukeire_shapes_recount.json"))
    sys.exit(main(cli.parse_args().out))
