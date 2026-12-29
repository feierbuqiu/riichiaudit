"""Receipts of long simulation runs: resuming cannot join wrong pieces and grading cannot read wrong data.

The usual way, "skip when the output file exists" and "the last row with a key wins", raises no error when a file is
truncated, a run is resumed with other settings, two batch sizes overlap or a board is written twice.  Here every
receipt folder holds

* ``manifest.json``: the settings of the run (seeds, policies, engines, precision, tie tolerance and so on) and the
  hashes of the programs that affect the games.  Other settings or changed programs refuse to resume.
* ``chunk_<from>_<to>.jsonl``: the receipts, one board per line.
* ``chunk_<from>_<to>.ok.json``: the hash, row count and settings digest of that chunk; a chunk without it does not
  count.

Reading checks every line, that no key repeats, that every seed has exactly its boards, that the seed follows from
the index, that chunks do not overlap and that hashes and settings match.  Anything wrong raises ``ReceiptError``;
nothing is skipped, overwritten or repaired silently.

    settings = {"engines": ["a", "b"], "code": code_digest(".", ["play.py"])}
    run = Receipts("runs/demo", settings, {("new", 0), ("old", 0)}, 1000, lambda row: (row["arm"], row["seat"]))
    for low in range(0, 100, 10):                     # ten seeds a chunk; seed = 1000 + 1000 * index
        if not run.done(low, low + 10):
            run.save(low, low + 10, play(low, low + 10))
    boards = run.load(walls=100)                      # {index: {("new", 0): row, ("old", 0): row}}
"""

from __future__ import annotations

import hashlib
import json
import os
import re
import time
from pathlib import Path

NAME = re.compile(r"^chunk_(\d{6})_(\d{6})\.jsonl$")


class ReceiptError(RuntimeError):
    pass


def sha(path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def digest(obj) -> str:
    text = json.dumps(obj, sort_keys=True, ensure_ascii=False, separators=(",", ":"))
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def code_digest(root, files) -> dict[str, str]:
    """Hashes of the programs that affect the games, by relative path."""
    return {str(f): sha(Path(root) / f) for f in files}


def _plain(obj):
    return json.loads(json.dumps(obj, ensure_ascii=False))


class Receipts:
    """``keys``: the keys every seed must have; ``key_of(row)`` gives a row's key; ``check_row(row)`` may check more
    (return a message, or raise, when wrong).  Row ``index`` i must have seed ``seed0 + seed_step * i``."""

    def __init__(self, area, config, keys, seed0, key_of, check_row=None, create=True, seed_step=1000):
        self._setup(area, config, keys, seed0, key_of, check_row, seed_step)
        manifest = self.area / "manifest.json"
        if create:
            self.area.mkdir(parents=True, exist_ok=True)
            if not manifest.exists():
                if any(self.area.glob("chunk_*.jsonl")):
                    raise ReceiptError("receipts without a manifest.json: register them with adopt() after checking, "
                                       f"do not just resume: {self.area}")
                try:
                    fd = os.open(str(manifest), os.O_CREAT | os.O_EXCL | os.O_WRONLY)
                    os.write(fd, json.dumps({"config": self.config, "config_digest": self.config_digest},
                                            ensure_ascii=False, indent=1).encode("utf-8"))
                    os.close(fd)
                except FileExistsError:
                    pass
        for _ in range(20):  # several processes may start at once: wait for the one writing the manifest
            try:
                m = json.loads(manifest.read_text(encoding="utf-8"))
                break
            except (FileNotFoundError, json.JSONDecodeError):
                time.sleep(0.2)
        else:
            raise ReceiptError(f"cannot read manifest.json: {manifest}")
        if m["config"] != self.config or m["config_digest"] != self.config_digest:
            diff = sorted(k for k in set(m["config"]) | set(self.config) if m["config"].get(k) != self.config.get(k))
            raise ReceiptError(f"the settings or programs differ from this folder's, refusing to resume: {diff}")

    def _setup(self, area, config, keys, seed0, key_of, check_row, seed_step):
        self.area = Path(area)
        self.keys = set(keys)
        self.seed0 = int(seed0)
        self.seed_step = int(seed_step)
        self.key_of = key_of
        self.check_row = check_row
        self.config = _plain(config)
        self.config_digest = digest(self.config)

    # ---- checking ----
    def _rows(self, path: Path, lo: int, hi: int) -> list[dict]:
        raw = path.read_bytes()
        if not raw.endswith(b"\n"):
            raise ReceiptError(f"the last line is incomplete (truncated file): {path.name}")
        rows = []
        for i, line in enumerate(raw.decode("utf-8").splitlines(), 1):
            try:
                rows.append(json.loads(line))
            except json.JSONDecodeError as error:
                raise ReceiptError(f"line {i} is not a complete record: {path.name}") from error
        self.verify_rows(rows, lo, hi, path.name)
        return rows

    def verify_rows(self, rows, lo, hi, name=""):
        seen = set()
        for row in rows:
            i = row["index"]
            key = (i, self.key_of(row))
            if not lo <= i < hi:
                raise ReceiptError(f"index {i} is outside this chunk's range: {name}")
            if row["seed"] != self.seed0 + self.seed_step * i:
                raise ReceiptError(f"wrong seed for index {i}: {name}")
            if key in seen:
                raise ReceiptError(f"board {key} twice: {name}")
            seen.add(key)
            if self.check_row:
                bad = self.check_row(row)
                if bad:
                    raise ReceiptError(f"{bad}: {name}")
        want = {(i, k) for i in range(lo, hi) for k in self.keys}
        if seen != want:
            missing = sorted(want - seen)[:3]
            extra = sorted(seen - want)[:3]
            raise ReceiptError(f"boards missing {missing}, extra {extra}: {name}")

    def ranges(self) -> list[tuple[int, int, Path]]:
        out = []
        for path in sorted(self.area.glob("chunk_*.jsonl")):
            m = NAME.match(path.name)
            if not m:
                raise ReceiptError(f"unknown receipt file name: {path.name}")
            out.append((int(m[1]), int(m[2]), path))
        for (_, b, p), (c, _, q) in zip(out, out[1:]):
            if c < b:
                raise ReceiptError(f"two chunks overlap: {p.name} and {q.name}")
        return out

    def _checked(self, lo, hi, path) -> list[dict]:
        ok = path.with_name(path.name.replace(".jsonl", ".ok.json"))
        if not ok.exists():
            raise ReceiptError(f"no .ok.json beside the receipt, it does not count: {path.name}")
        record = json.loads(ok.read_text(encoding="utf-8"))
        if record["config_digest"] != self.config_digest:
            raise ReceiptError(f"this receipt was run with other settings: {path.name}")
        if record["sha256"] != sha(path):
            raise ReceiptError(f"the receipt's content differs from its recorded hash: {path.name}")
        rows = self._rows(path, lo, hi)
        if record["rows"] != len(rows):
            raise ReceiptError(f"the row count differs from the recorded one: {path.name}")
        return rows

    # ---- for the program that runs ----
    def done(self, lo: int, hi: int) -> bool:
        """True when the chunk exists and checks out, False when it is still to run; raises when something is wrong or
        overlaps."""
        for a, b, path in self.ranges():
            if (a, b) == (lo, hi):
                self._checked(a, b, path)
                return True
            if a < hi and lo < b:
                raise ReceiptError(f"the range {lo}-{hi} to run overlaps {path.name}")
        return False

    def save(self, lo: int, hi: int, rows: list[dict]) -> Path:
        self.verify_rows(rows, lo, hi, f"about to write {lo}-{hi}")
        path = self.area / f"chunk_{lo:06d}_{hi:06d}.jsonl"
        if path.exists():
            raise ReceiptError(f"the receipt exists, not overwriting: {path.name}")
        body = "".join(json.dumps(r, ensure_ascii=False, separators=(",", ":")) + "\n" for r in rows).encode("utf-8")
        tmp = path.with_suffix(".tmp")
        tmp.write_bytes(body)
        tmp.replace(path)
        self._mark(path, len(rows))
        return path

    def _mark(self, path: Path, n: int, **more) -> None:
        ok = path.with_name(path.name.replace(".jsonl", ".ok.json"))
        tmp = ok.with_suffix(".tmp")
        record = {"sha256": sha(path), "rows": n, "config_digest": self.config_digest, **more}
        tmp.write_bytes((json.dumps(record, ensure_ascii=False) + "\n").encode("utf-8"))
        tmp.replace(ok)

    # ---- for the program that grades ----
    def load(self, walls: int | None = None) -> dict:
        """All receipts as {index: {key: row}}.  With ``walls`` the indices must be exactly 0 .. walls - 1."""
        out = {}
        for a, b, path in self.ranges():
            for row in self._checked(a, b, path):
                boards = out.setdefault(row["index"], {})
                key = self.key_of(row)
                if key in boards:
                    raise ReceiptError(f"board {(row['index'], key)} twice")
                boards[key] = row
        if walls is not None and sorted(out) != list(range(walls)):
            raise ReceiptError(f"seeds missing: want 0 to {walls - 1}, have {len(out)}")
        return out


def adopt(area, config, keys, seed0, key_of, check_row=None, note="registered afterwards", seed_step=1000) -> Receipts:
    """Register a folder that was run before these guards: check every chunk, and only when all pass write the manifest
    and the .ok.json files.  A folder with a manifest.json cannot be adopted again."""
    area = Path(area)
    if (area / "manifest.json").exists():
        raise ReceiptError(f"already registered: {area}")
    g = Receipts.__new__(Receipts)
    g._setup(area, config, keys, seed0, key_of, check_row, seed_step)
    found = [(path, len(g._rows(path, a, b))) for a, b, path in g.ranges()]
    if not found:
        raise ReceiptError(f"no receipts to register: {area}")
    for path, n in found:
        g._mark(path, n, adopted=note)
    manifest = {"config": g.config, "config_digest": g.config_digest, "adopted": note}
    (area / "manifest.json").write_bytes(json.dumps(manifest, ensure_ascii=False, indent=1).encode("utf-8"))
    return Receipts(area, config, keys, seed0, key_of, check_row, seed_step=seed_step)
