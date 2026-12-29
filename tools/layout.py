"""Common paths for tabulation after the full set of experiments."""

from pathlib import Path

root = Path(__file__).resolve().parents[1] / "results"
out = root / "tables"


def branch(k):
    return "random"
