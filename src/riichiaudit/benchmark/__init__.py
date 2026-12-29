"""The public benchmark: questions from AI games, answer keys, the answers of our models and the scorer."""

import argparse
import gzip
import itertools
import json
from pathlib import Path

#: The benchmark data shipped with a clone of the repository (install the package with ``pip install -e .``).
DATA_DIR = Path(__file__).resolve().parents[3] / "benchmark"


def refuse_published(parser, out: Path | None, published: Path = DATA_DIR) -> None:
    """Stops a program whose output would lie among the published files."""
    if out and out.resolve().is_relative_to(published.resolve()):
        parser.error(f"--out is in the folder of the published files ({published}); choose another one")


def refuse_existing(parser, out: Path, names) -> None:
    """Stops a program that would put new questions beside a key or answers that belong to other ones."""
    there = [name for name in names if (out / name).exists()]
    if there:
        parser.error(f"--out already holds {', '.join(there)}; choose a new folder for every new set of questions")


def at_least_one(text: str) -> int:
    """The type of an argument that counts something."""
    if not text.isdecimal() or int(text) < 1:
        raise argparse.ArgumentTypeError(f"{text!r} is not a whole number of at least 1")
    return int(text)


def questions(data: Path = DATA_DIR, limit: int | None = None):
    """The questions in order, one dictionary each."""
    with gzip.open(data / "questions.jsonl.gz", "rt", encoding="utf-8") as handle:
        for line in itertools.islice(handle, limit):
            yield json.loads(line)
