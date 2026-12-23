"""Check that the public class report accounts for each supplied test sample."""

import json
from pathlib import Path

from basira.letters import LETTERS


def test_confusion_totals():
    folder = Path(__file__).resolve().parents[1] / "docs"
    rows = json.loads((folder / "letters.json").read_text())
    assert tuple(r["letter"] for r in rows) == LETTERS
    for index, row in enumerate(rows):
        assert len(row["counts"]) == 28
        assert sum(row["counts"]) == row["count"] == 120
        assert row["counts"][index] == row["correct"]
        assert 0 <= row["correct"] <= row["top3"] <= 120
        if row["confused_with"]:
            other = LETTERS.index(row["confused_with"])
            assert index != other
            assert row["counts"][other] == row["confusion_count"]

    report = json.loads((folder / "results.json").read_text())
    n = report["test_images"]
    assert n == sum(r["count"] for r in rows)
    network = report["networks"]["model"]
    for key, score in (("correct", "accuracy"), ("top3", "top3_accuracy")):
        assert round(sum(r[key] for r in rows) / n, 4) == network[score]
