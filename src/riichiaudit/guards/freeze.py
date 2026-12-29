"""Freeze records: a hashed record of what was fixed before data were opened, and a check of it.

A study is frozen twice.
  First freeze    after the question is fixed and before any data are opened: the plan, the definitions it uses (a
  table or
                  code), and any old totals it compares with (an asset already held by an older record is named by that
                  record's id instead of a hash).
  Second freeze   after the discovery set has produced its table and before the test set is opened: the first
  record, the
                  scripts that make the tables, and the discovery result.
Hashes:
  file       SHA-256 of the bytes;
  manifest   lines "<sha256>  <relative POSIX path>\\n" sorted by path, SHA-256 of their UTF-8 bytes;
  bundle     SHA-256 of the canonical JSON (keys sorted, separators "," and ":", UTF-8) of the record without the key
             "lock_bundle_sha256".
A record is a new file; nothing here overwrites one.  Asset paths are relative to the root, in POSIX form.

    python -m riichiaudit.guards.freeze make --study S1 --version 1 --freeze-no 1 \\
        --asset plan:plans/S1.md --asset definitions:src/mypackage/fields.py
    python -m riichiaudit.guards.freeze verify freezes/S1/S1_freeze1_v1.json
"""

from __future__ import annotations

import argparse
import hashlib
import json
import re
import sys
from datetime import datetime, timezone
from pathlib import Path

SCHEMA_VERSION = 1
KINDS = ("plan", "definitions", "old_total", "script", "discovery_result", "previous_freeze")
REQUIRED_KINDS = {1: ("plan", "definitions"), 2: ("previous_freeze", "script", "discovery_result")}
RECORD_KEYS = {"schema_version", "study", "version", "freeze_no", "locked_at_utc", "opened_sets",
               "test_set_used_by_versions", "previous_freeze", "assets", "assets_raw_manifest_sha256",
               "lock_bundle_sha256"}
STUDY_PATTERN = re.compile(r"^[A-Za-z][A-Za-z0-9_-]{0,63}$")
TIME_PATTERN = re.compile(r"^[0-9]{4}-[0-9]{2}-[0-9]{2}T[0-9]{2}:[0-9]{2}:[0-9]{2}Z$")
HEX64 = re.compile(r"^[0-9a-f]{64}$")
OLD_LOCK_KEYS = {"lock_file", "lock_id", "lock_bundle_sha256"}


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for block in iter(lambda: stream.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def canonical_json(value) -> bytes:
    return json.dumps(value, ensure_ascii=False, sort_keys=True, separators=(",", ":"), allow_nan=False).encode("utf-8")


def manifest_sha256(assets) -> str:
    """Over the assets that carry a file hash (references to old records carry none)."""
    hashed = sorted((a for a in assets if "sha256" in a), key=lambda a: a["path"])
    return hashlib.sha256("".join(f"{a['sha256']}  {a['path']}\n" for a in hashed).encode("utf-8")).hexdigest()


def bundle_sha256(record: dict) -> str:
    return hashlib.sha256(canonical_json({k: v for k, v in record.items() if k != "lock_bundle_sha256"})).hexdigest()


def _sort_key(asset: dict) -> str:
    return asset.get("path") or asset["old_lock"]["lock_id"]


def _check_relative(path: str) -> None:
    if not path or path.startswith("/") or "\\" in path or ".." in path.split("/") or re.match(r"^[A-Za-z]:", path):
        raise ValueError(f"asset path must be relative and in POSIX form: {path!r}")


def default_out(study: str, version: int, freeze_no: int) -> str:
    return f"freezes/{study}/{study}_freeze{freeze_no}_v{version}.json"


def make(study: str, version: int, freeze_no: int, assets, root=Path("."), *, opened_sets: dict | None = None,
         test_set_used_by_versions=(), previous: str | None = None, out: str | None = None,
         locked_at_utc: str | None = None) -> dict:
    """Write a freeze record and return it.

    assets: (kind, path) pairs for files, or dicts {"kind": "old_total", "path": ..., "old_lock": {"lock_file": ...,
    "lock_id": ..., "lock_bundle_sha256": ...}} for assets held by an older record.  previous: path of the first record
    (second freeze).  out: path of the record; it must not exist."""
    root = Path(root)
    if not STUDY_PATTERN.match(study):
        raise ValueError(f"study must be a short identifier: {study!r}")
    if freeze_no not in (1, 2) or version < 1:
        raise ValueError("freeze_no is 1 or 2 and version starts at 1")
    out_rel = out or default_out(study, version, freeze_no)
    _check_relative(out_rel)
    out_path = root / out_rel
    if out_path.exists():
        raise FileExistsError(f"{out_rel} already exists; a record is never overwritten (write a new version)")
    items = []
    for item in assets:
        entry = dict(item) if isinstance(item, dict) else {"kind": item[0], "path": item[1]}
        if entry["kind"] not in KINDS:
            raise ValueError(f"unknown kind {entry['kind']!r}")
        if "old_lock" in entry:
            if entry["kind"] != "old_total":
                raise ValueError("only an old_total asset can be held by an older record")
            if entry.get("path"):
                _check_relative(entry["path"])
        else:
            _check_relative(entry["path"])
            if not (root / entry["path"]).is_file():
                raise FileNotFoundError(f"asset {entry['path']} is not a file")
            entry["sha256"] = sha256_file(root / entry["path"])
        items.append(entry)
    previous_ref = None
    if freeze_no == 2:
        if not previous:
            raise ValueError("the second freeze needs the path of the first record (previous)")
        _check_relative(previous)
        prev_path = root / previous
        if not prev_path.is_file():
            raise FileNotFoundError(previous)
        prev = json.loads(prev_path.read_text(encoding="utf-8"))
        if prev.get("freeze_no") != 1 or prev.get("study") != study or prev.get("version") != version:
            raise ValueError("previous is not the first record of the same study and version")
        previous_ref = {"path": previous, "sha256": sha256_file(prev_path),
                        "lock_bundle_sha256": prev["lock_bundle_sha256"]}
        items = [a for a in items if a["kind"] != "previous_freeze"]
        items.append({"kind": "previous_freeze", "path": previous, "sha256": previous_ref["sha256"]})
    elif previous:
        raise ValueError("the first freeze has no previous record")
    paths = [a["path"] for a in items if a.get("path")]
    if len(paths) != len(set(paths)):
        raise ValueError("an asset path appears twice")
    missing = [k for k in REQUIRED_KINDS[freeze_no] if k not in {a["kind"] for a in items}]
    if missing:
        raise ValueError(f"freeze {freeze_no} needs assets of the kinds {missing}")
    items.sort(key=_sort_key)
    opened = dict(opened_sets) if opened_sets else {"discovery": freeze_no == 2, "test": False}
    record = {
        "schema_version": SCHEMA_VERSION, "study": study, "version": version, "freeze_no": freeze_no,
        "locked_at_utc": locked_at_utc or datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "opened_sets": opened, "test_set_used_by_versions": sorted(int(v) for v in test_set_used_by_versions),
        "previous_freeze": previous_ref, "assets": items, "assets_raw_manifest_sha256": manifest_sha256(items)}
    record["lock_bundle_sha256"] = bundle_sha256(record)
    problems = _shape_problems(record)
    if problems:
        raise ValueError("; ".join(problems))
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with out_path.open("x", encoding="utf-8", newline="\n") as handle:  # "x": never overwrite
        handle.write(json.dumps(record, ensure_ascii=False, indent=2, sort_keys=True) + "\n")
    return record


def _is_int(v) -> bool:
    return isinstance(v, int) and not isinstance(v, bool)


def _shape_problems(record: dict) -> list[str]:
    """Format and the order rules of the two freezes."""
    if set(record) != RECORD_KEYS:
        return [f"record keys differ from the format: missing {sorted(RECORD_KEYS - set(record))}, "
                f"extra {sorted(set(record) - RECORD_KEYS)}"]
    problems = []
    if record["schema_version"] != SCHEMA_VERSION:
        problems.append("schema_version is not 1")
    if not isinstance(record["study"], str) or not STUDY_PATTERN.match(record["study"]):
        problems.append("study is not a short identifier")
    if not _is_int(record["version"]) or record["version"] < 1:
        problems.append("version is not a positive integer")
    if record["freeze_no"] not in (1, 2):
        return problems + ["freeze_no is not 1 or 2"]
    if not isinstance(record["locked_at_utc"], str) or not TIME_PATTERN.match(record["locked_at_utc"]):
        problems.append("locked_at_utc is not of the form YYYY-MM-DDTHH:MM:SSZ")
    opened = record["opened_sets"]
    expected = {"discovery": record["freeze_no"] == 2, "test": False}
    if not (isinstance(opened, dict) and set(opened) == {"discovery", "test"}
            and all(isinstance(v, bool) for v in opened.values())):
        problems.append("opened_sets must be {discovery: bool, test: bool}")
    elif opened != expected:
        when = "after" if expected["discovery"] else "before"
        problems.append(f"freeze {record['freeze_no']} is written {when} the discovery set is opened and before the "
                        f"test set is: opened_sets must be {expected}")
    used = record["test_set_used_by_versions"]
    if not (isinstance(used, list) and all(_is_int(v) and v >= 1 for v in used)):
        problems.append("test_set_used_by_versions must be a list of versions")
    assets = record["assets"]
    if not isinstance(assets, list) or not assets:
        return problems + ["assets is empty or not a list"]
    prev = record["previous_freeze"]
    if record["freeze_no"] == 1 and prev is not None:
        problems.append("the first freeze has no previous_freeze")
    if record["freeze_no"] == 2 and not (isinstance(prev, dict)
                                         and set(prev) == {"path", "sha256", "lock_bundle_sha256"}):
        problems.append("the second freeze needs previous_freeze {path, sha256, lock_bundle_sha256}")
    keys = []
    for a in assets:
        if not isinstance(a, dict) or a.get("kind") not in KINDS:
            problems.append(f"asset with an unknown kind: {a!r}")
        elif "old_lock" in a:
            old = a["old_lock"]
            if a["kind"] != "old_total" or not isinstance(old, dict) or not OLD_LOCK_KEYS <= set(old):
                problems.append(f"bad reference to an older record: {a!r}")
            keys.append(_sort_key(a) if isinstance(old, dict) and "lock_id" in old else "")
        elif not isinstance(a.get("path"), str) or not HEX64.match(str(a.get("sha256"))):
            problems.append(f"asset without a path or a lowercase SHA-256: {a!r}")
        else:
            try:
                _check_relative(a["path"])
            except ValueError as error:
                problems.append(str(error))
            keys.append(a["path"])
    if keys != sorted(keys):
        problems.append("assets are not sorted by path")
    if len(keys) != len(set(keys)):
        problems.append("an asset appears twice")
    kinds = {a.get("kind") for a in assets if isinstance(a, dict)}
    problems += [f"freeze {record['freeze_no']} lacks an asset of the kind {k}"
                 for k in REQUIRED_KINDS[record["freeze_no"]] if k not in kinds]
    if record["freeze_no"] == 1 and "previous_freeze" in kinds:
        problems.append("the first freeze has no previous_freeze asset")
    return problems


def _old_lock_problems(asset: dict, root: Path) -> list[str]:
    old = asset["old_lock"]
    lock_path = root / old["lock_file"]
    if not lock_path.is_file():
        return [f"old record {old['lock_file']} is missing"]
    lock = json.loads(lock_path.read_text(encoding="utf-8-sig"))
    problems = []
    if lock.get("lock_id") != old["lock_id"]:
        problems.append(f"{old['lock_file']} is {lock.get('lock_id')!r}, the record says {old['lock_id']!r}")
    if lock.get("lock_bundle_sha256") != old["lock_bundle_sha256"]:
        problems.append(f"{old['lock_file']} has another lock_bundle_sha256 than the record")
    if asset.get("path"):
        entries = lock.get("assets") or lock.get("files") or []
        entry = next((e for e in entries if e.get("path") == asset["path"]), None)
        if entry is None:
            problems.append(f"{asset['path']} is not an asset of the old record {old['lock_id']}")
        elif not (root / asset["path"]).is_file() or sha256_file(root / asset["path"]) != entry.get("sha256"):
            problems.append(f"{asset['path']} no longer equals what the old record {old['lock_id']} holds")
    return problems


def verify(record_path, root=Path("."), chain: bool = True) -> list[str]:
    """Problems of a freeze record (empty: the record and every asset are as recorded).  With ``chain``, a second record
    also checks the first record it points to."""
    root = Path(root)
    record_path = Path(record_path)
    try:
        record = json.loads(record_path.read_text(encoding="utf-8"))
    except (OSError, ValueError) as error:
        return [f"cannot read {record_path}: {error}"]
    problems = _shape_problems(record)
    if problems and set(record) != RECORD_KEYS:
        return problems
    assets = record.get("assets", [])
    for a in assets:
        if not isinstance(a, dict):
            continue
        if "old_lock" in a:
            if isinstance(a["old_lock"], dict) and OLD_LOCK_KEYS <= set(a["old_lock"]):
                problems += _old_lock_problems(a, root)
        elif isinstance(a.get("path"), str) and isinstance(a.get("sha256"), str):
            if ".." in a["path"].split("/") or a["path"].startswith("/"):
                continue  # reported as a bad path already
            if not (root / a["path"]).is_file():
                problems.append(f"{a['path']} is missing")
            elif sha256_file(root / a["path"]) != a["sha256"]:
                problems.append(f"{a['path']} has changed since it was frozen")
    if isinstance(assets, list) and all(isinstance(a, dict) for a in assets):
        try:
            if manifest_sha256(assets) != record["assets_raw_manifest_sha256"]:
                problems.append("assets_raw_manifest_sha256 does not match the assets")
        except (KeyError, TypeError):
            problems.append("assets are not readable for the manifest hash")
    try:
        if bundle_sha256(record) != record["lock_bundle_sha256"]:
            problems.append("lock_bundle_sha256 does not match the record")
    except (TypeError, ValueError):
        problems.append("the record cannot be turned into canonical JSON")
    prev = record.get("previous_freeze")
    if record.get("freeze_no") == 2 and isinstance(prev, dict) and {"path", "sha256", "lock_bundle_sha256"} <= set(prev):
        problems += _previous_problems(record, prev, root, chain)
    return problems


def _previous_problems(record: dict, prev: dict, root: Path, chain: bool) -> list[str]:
    prev_file = root / prev["path"]
    if not prev_file.is_file():
        return [f"first record {prev['path']} is missing"]
    problems = []
    if sha256_file(prev_file) != prev["sha256"]:
        problems.append(f"first record {prev['path']} has changed since the second freeze")
    first = json.loads(prev_file.read_text(encoding="utf-8"))
    if first.get("lock_bundle_sha256") != prev["lock_bundle_sha256"]:
        problems.append("lock_bundle_sha256 of the first record differs from the one recorded in the second")
    if first.get("freeze_no") != 1 or first.get("study") != record["study"] or first.get("version") != record["version"]:
        problems.append("previous_freeze is not the first record of this study and version")
    elif (isinstance(first.get("locked_at_utc"), str) and isinstance(record.get("locked_at_utc"), str)
          and first["locked_at_utc"] > record["locked_at_utc"]):
        problems.append("the second freeze is dated before the first")
    if chain:
        problems += [f"first record: {p}" for p in verify(prev_file, root, chain=False)]
    if not any(isinstance(a, dict) and a.get("kind") == "previous_freeze" and a.get("path") == prev["path"]
               and a.get("sha256") == prev["sha256"] for a in record.get("assets", [])):
        problems.append("the first record is not among the assets of the second freeze")
    return problems


def _parse_asset(text: str):
    kind, _, path = text.partition(":")
    if not path:
        raise argparse.ArgumentTypeError(f"--asset needs kind:path, got {text!r}")
    return kind, path


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = parser.add_subparsers(dest="command", required=True)
    m = sub.add_parser("make", help="write a freeze record")
    m.add_argument("--study", required=True)
    m.add_argument("--version", type=int, required=True)
    m.add_argument("--freeze-no", type=int, required=True, choices=(1, 2))
    m.add_argument("--asset", action="append", default=[], type=_parse_asset, help="kind:relative path (repeatable)")
    m.add_argument("--previous", help="second freeze: path of the first record")
    m.add_argument("--test-set-used-by", default="", help="comma-separated versions that used the test set before")
    m.add_argument("--out", help="path of the record (default freezes/<study>/...)")
    m.add_argument("--root", default=".")
    v = sub.add_parser("verify", help="check freeze records")
    v.add_argument("records", nargs="+")
    v.add_argument("--root", default=".")
    v.add_argument("--no-chain", action="store_true", help="do not check the first record of a second freeze")
    args = parser.parse_args(argv)
    root = Path(args.root)
    if args.command == "make":
        used = [int(x) for x in args.test_set_used_by.split(",") if x.strip()]
        try:
            record = make(args.study, args.version, args.freeze_no, list(args.asset), root,
                          test_set_used_by_versions=used, previous=args.previous, out=args.out)
        except (ValueError, FileNotFoundError, FileExistsError) as error:
            print(f"not written: {error}", file=sys.stderr)
            return 2
        print(json.dumps({"written": args.out or default_out(args.study, args.version, args.freeze_no),
                          "lock_bundle_sha256": record["lock_bundle_sha256"],
                          "locked_at_utc": record["locked_at_utc"]}))
        return 0
    status = 0
    for path in args.records:
        problems = verify(path, root, chain=not args.no_chain)
        print(json.dumps({"record": str(path), "ok": not problems, "problems": problems}))
        status |= bool(problems)
    return 1 if status else 0


if __name__ == "__main__":
    sys.exit(main())
