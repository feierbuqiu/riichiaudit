"""The public benchmark: questions from AI games, answer keys, the answers of our models and the scorer."""

import gzip
import itertools
import json
from pathlib import Path

#: The benchmark data shipped with a clone of the repository (install the package with ``pip install -e .``).
DATA_DIR = Path(__file__).resolve().parents[3] / "benchmark"


def questions(data: Path = DATA_DIR, limit: int | None = None):
    """The questions in order, one dictionary each."""
    with gzip.open(data / "questions.jsonl.gz", "rt", encoding="utf-8") as handle:
        for line in itertools.islice(handle, limit):
            yield json.loads(line)
