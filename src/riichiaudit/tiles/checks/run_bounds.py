"""Run the census of concealed 13-tile 1-shanten hands (bounds).

Builds the certificate with ``riichiaudit.tiles.ukeire_bounds``, checks every witness hand against the per-hand
reference functions and writes it as JSON.

    python -m riichiaudit.tiles.checks.run_bounds --out ukeire_bounds.json
"""
import argparse
import hashlib
import json
from pathlib import Path

from riichiaudit.tiles import ukeire_bounds as ub
from riichiaudit.tiles.checks import canonical, publish

POPULATIONS = {"primary": ub.PRIMARY_LABELS, "plain": ("plain",), "chiitoi0": ("chiitoi0",)}


def check_witnesses(cert):
    checked = 0
    for limit, table in cert["by_max_copies"].items():
        for population, calibers in table["populations"].items():
            for caliber, classes in calibers.items():
                for name, row in classes.items():
                    for tag, witness in row.get("witness", {}).items():
                        bound = row["copies" if tag[0] == "l" else "kinds"][0 if tag.endswith("min") else 1]
                        got = witness["copies" if tag[0] == "l" else "kinds"]
                        if got != bound or not ub.check_witness(
                                witness["hand"], name, caliber, POPULATIONS[population],
                                witness["kinds"], witness["copies"], int(limit)):
                            raise ValueError(f"witness fails: {limit} {population} {caliber} {name} {tag}")
                        checked += 1
    return checked


def main(output):
    cert = ub.build_certificate()
    cert["witnesses_checked"] = check_witnesses(cert)
    data = canonical(cert) + b"\n"
    publish(output, data)
    print(json.dumps({"witnesses_checked": cert["witnesses_checked"],
                      "hands": cert["by_max_copies"]["4"]["hands"],
                      "sha256": hashlib.sha256(data).hexdigest()}, ensure_ascii=False))


if __name__ == "__main__":
    cli = argparse.ArgumentParser()
    cli.add_argument("--out", type=Path, default=Path("ukeire_bounds.json"))
    main(cli.parse_args().out)
