"""Complete mjai game logs from a folder or a zip, one file for each game.

A log is a list of events with the tiles of all four players visible, written as one event per line (``.jsonl``,
``.mjson``) or as one JSON list (``.json``), plain or compressed (``.gz``).  The file name without its ending is the id
of the game.
Games come in the order of a hash of their ids, so that any part of a collection is a random sample of it.

    left_out = Counter()
    for game, events in usable_games("games.zip", left_out):
        ...
    print(left_out)                             # how many games were left out, by reason
"""

from __future__ import annotations

import contextlib
import gzip
import hashlib
import json
import zipfile
import zlib
from collections import Counter
from pathlib import Path

ENDINGS = (".jsonl.gz", ".mjson.gz", ".json.gz", ".jsonl", ".mjson", ".json")
# what a replay raises when the events contradict each other
CONTRADICTIONS = (ValueError, KeyError, IndexError, TypeError, AttributeError, StopIteration)


def game_id(name: str) -> str:
    """The file name without its folder and ending."""
    name = Path(name).name
    return name[:-len(next(e for e in ENDINGS if name.endswith(e)))]


def log_names(source: Path) -> list[tuple[str, str]]:
    """(game id, file name) of the logs in a zip or in a folder and the folders inside it; a single log is taken as a
    collection of one.  Two logs of one id would be mixed up later and are refused."""
    source = Path(source)
    if source.suffix == ".zip":
        with zipfile.ZipFile(source) as z:
            files = z.namelist()
    elif source.is_file():
        files = [source.name]
    else:
        files = [p.relative_to(source).as_posix() for p in source.rglob("*") if p.is_file()]
    ids: dict[str, str] = {}
    for name in files:
        if name.endswith(ENDINGS) and Path(name).name != "games.json":            # the index of a RiichiLab pack
            if ids.setdefault(game_id(name), name) != name:
                raise ValueError(f"two logs have the name {game_id(name)}: {ids[game_id(name)]} and {name}")
    if not ids:
        raise FileNotFoundError(f"no logs in {source}; their names must end in {', '.join(ENDINGS)}")
    return sorted(ids.items(), key=lambda pair: hashlib.sha256(f"fresh-20261225|{pair[0]}".encode()).hexdigest()[:15])


def read_events(text: str) -> list[dict]:
    text = text.strip()
    if text.startswith("["):
        return json.loads(text)
    return [json.loads(line) for line in text.splitlines() if line.strip()]


def why_not(events: list[dict]) -> str | None:
    """What makes a log unusable for every program here, None if nothing does."""
    hands = [e for e in events if e["type"] == "start_kyoku"]
    if not hands:
        return "no hand in the log"
    if any(len(e["scores"]) != 4 or len(e["tehais"]) != 4 for e in hands):
        return "not a four-player game"
    if any("?" in tiles for e in hands for tiles in e["tehais"]):
        return "hidden tiles"
    return None


def contradiction(problem: Exception) -> str:
    return f"the events cannot be replayed ({type(problem).__name__}: {problem})"


def usable_games(source: Path, left_out: Counter, names=None):
    """(game id, events) of the logs in ``names`` (default: all of ``log_names``) that are complete four-player games;
    the others are counted in ``left_out`` with the reason."""
    source = Path(source)
    with zipfile.ZipFile(source) if source.suffix == ".zip" else contextlib.nullcontext() as z:
        for game, name in log_names(source) if names is None else names:
            raw = z.read(name) if z else (source if source.is_file() else source / name).read_bytes()
            try:
                events = read_events((gzip.decompress(raw) if name.endswith(".gz") else raw).decode())
                reason = why_not(events)
            except (*CONTRADICTIONS, OSError, EOFError, zlib.error) as problem:
                reason = f"the log cannot be read ({type(problem).__name__})"
            if reason:
                left_out[reason] += 1
            else:
                yield game, events
