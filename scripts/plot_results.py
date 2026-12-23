"""Draw the README chart from docs/results.json."""

from __future__ import annotations

import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

DOCS = Path(__file__).resolve().parent.parent / "docs"
NAMES = {
    "Logistic regression": "Logistic regression",
    "k nearest neighbours": "Nearest neighbours",
    "PCA and RBF support vector machine": "Support vector machine",
}


def main() -> None:
    report = json.loads((DOCS / "results.json").read_text(encoding="utf-8"))
    rows = [(label, report["baselines"][name]) for name, label in NAMES.items()]
    rows.append(("Network, no tilt or shift", report["networks"]["no-augmentation"]))
    rows.append(("Basira", report["networks"]["model"]))
    fig, ax = plt.subplots(figsize=(8, 3), layout="constrained")
    for i, (_, row) in enumerate(rows):
        color = "#2f5d8a" if i >= 3 else "#b3aa9c"
        ax.plot(row["ci95"], [i, i], color=color, linewidth=3, solid_capstyle="round")
        ax.plot(row["accuracy"], i, "o", color=color, markersize=8)
        ax.annotate(
            f"{row['accuracy']:.1%}",
            (row["accuracy"], i),
            (0, 8),
            textcoords="offset points",
            ha="center",
            fontsize=9,
        )
    ax.set_yticks(range(len(rows)), [name for name, _ in rows])
    ax.set_ylim(-0.5, len(rows) - 0.3)
    ax.set_xlim(0.75, 1.0)
    ax.xaxis.set_major_formatter(lambda v, _: f"{v:.0%}")
    ax.set_title("Letters read correctly, unseen writers, 95% intervals", loc="left", fontsize=10)
    ax.spines[["top", "right", "left"]].set_visible(False)
    ax.tick_params(axis="y", length=0)
    fig.savefig(DOCS / "accuracy.png", dpi=160, facecolor="white")


if __name__ == "__main__":
    main()
