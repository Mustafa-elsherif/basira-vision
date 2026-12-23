"""Export aggregate per-letter performance without publishing handwriting images."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import torch

from basira.data import load
from basira.export import load as load_network
from basira.letters import LETTERS, NAMES
from basira.train import logits_of, to_tensor

ROOT = Path(__file__).resolve().parents[1]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run", default="pilot")
    args = parser.parse_args()
    torch.set_num_threads(2)
    _, test = load(ROOT / "data/letters.npz")
    model, _ = load_network(ROOT / "runs" / args.run)
    x, y = to_tensor(test)
    top = logits_of(model, x).topk(3, 1).indices.numpy()
    matrix = np.zeros((len(LETTERS), len(LETTERS)), dtype=int)
    np.add.at(matrix, (y.numpy(), top[:, 0]), 1)
    report = []
    for index, row in enumerate(matrix):
        n = int(row.sum())
        right = int(row[index])
        errors = row.copy()
        errors[index] = 0
        third = int((top[y.numpy() == index] == index).any(axis=1).sum())
        report.append(
            dict(
                letter=LETTERS[index],
                name=NAMES[index],
                count=n,
                correct=right,
                top3=third,
                confused_with=LETTERS[errors.argmax()] if errors.any() else None,
                confusion_count=int(errors.max()),
                counts=row.tolist(),
            )
        )
    (ROOT / "docs/letters.json").write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n")


if __name__ == "__main__":
    main()
