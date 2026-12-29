"""Recount the one-shanten census by brute force and compare it with ``riichiaudit.tiles.ukeire_bounds``.

Compiles ``rust/ukeire-census`` (every concealed 13-tile hand up to suit permutation, mirroring and honor
permutation, with exact orbit weights), runs it and compares every cell and the Rust shanten kernel on sample hands,
and the complete single-suit family hand by hand.

    python -m riichiaudit.tiles.checks.recount_bounds --out ukeire_recount.json
"""
import argparse
import ctypes
import hashlib
import itertools
import json
from pathlib import Path
import random
import sys
import time

from riichiaudit.tiles import ukeire_bounds as ub
from riichiaudit.tiles import shape
from riichiaudit.tiles.checks import canonical, publish

SOURCE = Path(__file__).resolve().parents[4] / "rust" / "ukeire-census" / "src" / "lib.rs"
LABELS = {0: "chiitoi0", 1: "chiitoi1", 2: "plain"}
MOST = 4
POPULATIONS = {"primary": ub.PRIMARY_LABELS, "plain": ("plain",), "chiitoi0": ("chiitoi0",)}


def build_library():
    digest = hashlib.sha256(SOURCE.read_bytes()).hexdigest()[:16]
    suffix = shape.kernel_path().suffix
    return shape.compile_library(SOURCE, shape.cache_dir() / f"ukeire_census-{digest}{suffix}")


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
    shanten_at, cells_at, live_at, counters_at, out_len, kappa, lam = (lib.layout(i) for i in range(7))
    buffer = (ctypes.c_uint64 * out_len)()
    visited = lib.census(buffer, out_len)
    data = list(buffer)

    def cells(at):
        out = {}
        for index in range(MOST * 3 * 16 * kappa * lam):
            count = data[at + index]
            if count:
                rest, c = divmod(index, lam)
                rest, k = divmod(rest, kappa)
                rest, atoms = divmod(rest, 16)
                most, label = divmod(rest, 3)
                out[most + 1, LABELS[label], atoms, k, c] = count
        return out

    return {"visited": visited, "shanten": data[shanten_at:shanten_at + 9],
            "counters": data[counters_at:counters_at + 8],
            "structural": cells(cells_at), "live": cells(live_at)}


def limited(cells, limit):
    out = {}
    for (most, label, atoms, k, c), count in cells.items():
        if most <= limit:
            key = (label, atoms, k, c)
            out[key] = out.get(key, 0) + count
    return out


def digest(cells):
    return hashlib.sha256(canonical(sorted([*key, count] for key, count in cells.items()))).hexdigest()


def live_bounds(cells):
    out = {}
    for name, labels in POPULATIONS.items():
        out[name] = {}
        for caliber in ("overlap", "exclusive"):
            out[name][caliber] = {}
            for cls in ub.CLASS_NAMES:
                row = ub.summarise(cells, labels, cls, caliber)
                if row["hands"]:
                    out[name][caliber][cls] = {"hands": row["hands"], "kinds": row["kinds"],
                                               "copies": row["copies"]}
    return out


def near_complete(rng):
    tiles = []
    for _ in range(4):
        if rng.random() < 0.6:
            suit, rank = rng.randrange(3), rng.randrange(7)
            tiles += [suit * 9 + rank, suit * 9 + rank + 1, suit * 9 + rank + 2]
        else:
            tiles += [rng.randrange(34)] * 3
    tiles += [rng.randrange(34)] * 2
    rng.shuffle(tiles)
    tiles = tiles[:14 - rng.choice([1, 2, 2, 3, 3])]
    while len(tiles) < 13:
        tiles.append(rng.randrange(34))
    return [tiles.count(k) for k in range(34)]


def kernel_sample(how_many):
    """The general shanten and effective-tile routine of the Rust kernel against the reference."""
    shape.build_kernel()
    rng = random.Random(20261211)
    seen = bad = 0
    while seen < how_many:
        counts = near_complete(rng)
        if max(counts) > 4 or ub.structural_value(counts) != 7:
            continue
        if ub.seven_pairs_shanten(counts) < 2 or ub.thirteen_orphans_shanten(counts) < 2:
            continue
        seen += 1
        data = bytes(counts)
        mask = shape.effective(data, 0, 1)
        kinds = [k for k in range(34) if mask >> k & 1]
        if shape.shanten(data, 0) != 1 or (
            len(kinds), sum(4 - counts[k] for k in kinds)
        ) != ub.ukeire(counts):
            bad += 1
    return {"hands": seen, "mismatches": bad}


def single_suit_family(lib):
    """All 13-tile hands inside one suit, one by one, against the class-based census."""
    cells = {}
    row = (ctypes.c_int64 * 8)()
    total = 0
    for part in itertools.product(range(5), repeat=9):
        if sum(part) != 13:
            continue
        total += 1
        counts = bytes(part) + bytes(25)
        lib.evaluate(counts, row)
        if row[0] == 7:
            key = (LABELS[row[4]], row[3], row[1], row[2])
            cells[key] = cells.get(key, 0) + 1
    census = ub.census(max_suits=1, honors=False)["cells"]
    same = {
        key: count // 3 for key, count in census.items()
    } == cells and all(c % 3 == 0 for c in census.values())
    return {"hands": total, "one_shanten": sum(cells.values()), "equal_to_census": same}


def main(output):
    started = time.time()
    lib = load_library(build_library())
    census = run_census(lib)
    print(f"brute force: {census['visited']} representatives in {time.time() - started:.0f} s", flush=True)
    structural, live = census["structural"], census["live"]
    agrees = {}
    for limit in (4, 3, 2):
        agrees[str(limit)] = limited(structural, limit) == ub.census(max_copies=limit)["cells"]
    one_shanten = sum(structural.values())
    result = {
        "version": 1, "source_sha256": hashlib.sha256(SOURCE.read_bytes()).hexdigest(),
        "representatives": census["visited"], "hands": census["counters"][0],
        "shanten_histogram": {
            str(8 - value): count for value, count in enumerate(census["shanten"]) if count
        },
        "one_shanten": {
            "hands": one_shanten, "orphan_shanten_at_most_one": census["counters"][1],
            "without_atom_set": census["counters"][2], "cell_overflow": census["counters"][3],
            "live_differs_from_structural": census["counters"][4]
        },
        "cells_sha256": {"structural": digest(structural), "live": digest(live)},
        "agrees_with_census": agrees,
        "live_bounds": {str(limit): live_bounds(limited(live, limit)) for limit in (4, 3, 2)},
        "kernel_sample": kernel_sample(600), "single_suit_family": single_suit_family(lib),
    }
    ok = (
        all(agrees.values()) and result["hands"] == 98_521_596_000
            and not result["kernel_sample"]["mismatches"] and result["single_suit_family"]["equal_to_census"]
            and not census["counters"][1] and not census["counters"][2] and not census["counters"][3]
    )
    result["all_checks_pass"] = ok
    data = canonical(result) + b"\n"
    publish(output, data)
    print(json.dumps({"all_checks_pass": ok, "sha256": hashlib.sha256(data).hexdigest(),
                      "seconds": round(time.time() - started)}))
    return 0 if ok else 1


if __name__ == "__main__":
    cli = argparse.ArgumentParser()
    cli.add_argument("--out", type=Path, default=Path("ukeire_recount.json"))
    sys.exit(main(cli.parse_args().out))
