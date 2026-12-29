"""From the shape-row certificate: each row restricted to the hands whose only decompositions are the two-group ones.

A certificate cell is (seven-pairs label, atom-set bits, row bits, effective kinds, effective copies, hands).  Atom
bit 1 is the two-group decomposition; bits 2, 4 and 8 the three-group ones.

    python -m riichiaudit.tiles.checks.run_shapes --out ukeire_shapes.json
    python -m riichiaudit.tiles.checks.pure_rows --certificate ukeire_shapes.json
"""

import argparse
import json
from collections import defaultdict
from pathlib import Path

ROWS = (("R1", 1), ("R2", 2), ("R3", 4), ("R4", 8))


def exclusive_row(bits):
    for name, bit in ROWS:
        if bits & bit:
            return name
    return "R5"


def quantile(dist, n, p):
    acc = 0
    for v in sorted(dist):
        acc += dist[v]
        if acc >= p * n:
            return v


def stats(cells):
    copies, kinds = defaultdict(int), defaultdict(int)
    for _, _, _, k, c, h in cells:
        copies[c] += h
        kinds[k] += h
    n = sum(copies.values())
    mode = max(copies, key=copies.get)
    half = ((n + 1) // 2) / n
    return {
        "hands": n,
        "fewest_copies": min(copies), "most_copies": max(copies),
        "median_copies": quantile(copies, n, half),
        "most_common_copies": mode, "share_percent": round(copies[mode] / n * 100, 1),
        "copies_p5": quantile(copies, n, 0.05), "copies_p95": quantile(copies, n, 0.95),
        "fewest_kinds": min(kinds), "most_kinds": max(kinds), "median_kinds": quantile(kinds, n, half),
    }


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--certificate", type=Path, default=Path("ukeire_shapes.json"))
    args = parser.parse_args(argv)
    data = json.loads(args.certificate.read_text(encoding="utf-8"))
    cells = [c for c in data["cells"] if c[0] != "chiitoi0" and c[1] & 1]
    for name in ("R1", "R2", "R3", "R4", "R5"):
        row = [c for c in cells if exclusive_row(c[2]) == name]
        print(name, "all", stats(row))
        print(name, "two-group decompositions only", stats([c for c in row if c[1] == 1]))


if __name__ == "__main__":
    main()
