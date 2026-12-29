"""Count how often AI players discard characters (man) and circles (pin).

    python -m riichiaudit.consistency.suit_balance --packs DIR

A check behind the interchange of two suits.  Counts the discards of every suit in four-player games of public
RiichiLab game packs (zip files with one ``.jsonl.gz`` mjai log per game; download them from <https://riichi.dev>
under CC BY 4.0).  From each pack every third file is taken, and games with three players are left out.  The 99%
interval of the man share of man and pin treats games as the unit.  The result on the four packs of 21-24 December 2026
is in ``consistency/results/suit_balance.json``.
"""

from __future__ import annotations

import argparse
import gzip
import json
import zipfile
from multiprocessing import Pool
from pathlib import Path

import numpy as np

DIGITS = (b"1", b"2", b"3", b"4", b"5", b"6", b"7", b"8", b"9")


def count(log: bytes) -> list[int]:
    """Discards of man, pin and sou in one game log."""
    n = [0, 0, 0]
    for line in log.splitlines():
        if b'"dahai"' in line:
            i = line.find(b'"pai"')
            value = line[i + 5:i + 16]
            for k, suit in enumerate((b"m", b"p", b"s")):
                if any(d + suit in value for d in DIGITS):
                    n[k] += 1
                    break
    return n


def one(job):
    pack, start, step = job
    out = []
    with zipfile.ZipFile(pack) as z:
        for name in z.namelist()[start::step]:
            if not name.endswith(".jsonl.gz"):
                continue
            log = gzip.decompress(z.read(name))
            # three-player games have no man 2 to 8
            if len(json.loads(log.split(b"\n", 1)[0])["names"]) == 4:
                out.append(count(log))
    return out


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--packs", type=Path, required=True, help="folder with the zip packs")
    parser.add_argument("--procs", type=int, default=4)
    parser.add_argument("--out", type=Path, help="also write the result as JSON")
    args = parser.parse_args(argv)
    packs = sorted(args.packs.glob("*.zip"))
    with Pool(args.procs) as pool:
        jobs = [(p, a, 12) for p in packs for a in range(0, 12, 3)]
        counts = np.array([r for x in pool.imap_unordered(one, jobs) for r in x], float)
    man, pin, sou = counts.sum(0)
    share = man / (man + pin)
    residual = counts[:, 0] - share * (counts[:, 0] + counts[:, 1])
    se = np.sqrt((residual ** 2).sum()) / (man + pin)
    result = {"packs": len(packs), "games": len(counts), "man": int(man), "pin": int(pin), "sou": int(sou),
              "man_share_of_man_and_pin_percent": round(float(100 * share), 2),
              "interval99": [round(float(100 * (share - 2.5758 * se)), 2),
                             round(float(100 * (share + 2.5758 * se)), 2)]}
    print(json.dumps(result))
    if args.out:
        args.out.write_text(json.dumps(result, indent=1) + "\n", encoding="utf-8", newline="\n")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
