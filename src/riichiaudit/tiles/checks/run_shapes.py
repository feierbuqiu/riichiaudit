"""Run the census of concealed 13-tile 1-shanten hands (shape rows).

Builds the certificate with ``riichiaudit.tiles.ukeire_shapes``, checks every witness hand against the per-hand
reference functions and writes it as JSON.

    python -m riichiaudit.tiles.checks.run_shapes --out ukeire_shapes.json
"""
import argparse
import hashlib
import json
from pathlib import Path

from riichiaudit.tiles import ukeire_shapes as us
from riichiaudit.tiles.checks import canonical, publish

POPULATIONS = {"primary": us.PRIMARY_LABELS, "plain": ("plain",), "chiitoi0": ("chiitoi0",)}


def check_witnesses(cert):
    checked = 0
    for limit, table in cert["by_max_copies"].items():
        for population, calibers in table["populations"].items():
            for caliber, rows in calibers.items():
                for row, entry in rows.items():
                    for tag, witness in entry.get("witness", {}).items():
                        axis = "copies" if tag[0] == "l" else "kinds"
                        bound = entry[axis][0 if tag.endswith("min") else 1]
                        if witness[axis] != bound or not us.check_row_witness(
                                witness["hand"], row, caliber, POPULATIONS[population],
                                witness["kinds"], witness["copies"], int(limit)):
                            raise ValueError(f"witness fails: {limit} {population} {caliber} {row} {tag}")
                        checked += 1
    return checked


def main(output):
    cert = us.build_shape_certificate()
    cert["witnesses_checked"] = check_witnesses(cert)
    data = canonical(cert) + b"\n"
    publish(output, data)
    print(json.dumps({"witnesses_checked": cert["witnesses_checked"],
                      "hands": cert["by_max_copies"]["4"]["hands"],
                      "sha256": hashlib.sha256(data).hexdigest()}, ensure_ascii=False))


if __name__ == "__main__":
    cli = argparse.ArgumentParser()
    cli.add_argument("--out", type=Path, default=Path("ukeire_shapes.json"))
    main(cli.parse_args().out)
