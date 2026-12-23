"""Accuracy with intervals that respect writers, calibration error and confusions."""

from __future__ import annotations

from collections import Counter

import numpy as np

from .letters import LETTERS, same_family


def writer_interval(
    correct: np.ndarray, writers: np.ndarray, rounds: int = 2000, seed: int = 7
) -> list[float]:
    """95% bootstrap interval that resamples whole writers."""
    _, group = np.unique(writers, return_inverse=True)
    sums = np.bincount(group, weights=correct.astype(float))
    counts = np.bincount(group)
    picks = np.random.default_rng(seed).integers(0, len(sums), (rounds, len(sums)))
    means = sums[picks].sum(1) / counts[picks].sum(1)
    return [round(float(v), 4) for v in np.percentile(means, [2.5, 97.5])]


def calibration_error(probabilities: np.ndarray, labels: np.ndarray, bins: int = 15) -> float:
    """Expected calibration error: the gap between confidence and accuracy, by bin."""
    confidence = probabilities.max(1)
    correct = probabilities.argmax(1) == labels
    edges = np.linspace(0, 1, bins + 1)
    total = 0.0
    for low, high in zip(edges[:-1], edges[1:], strict=True):
        inside = (confidence > low) & (confidence <= high)
        if inside.any():
            total += inside.mean() * abs(confidence[inside].mean() - correct[inside].mean())
    return float(total)


def top_confusions(predicted: np.ndarray, labels: np.ndarray, n: int = 8) -> list[dict]:
    pairs = Counter(
        (LETTERS[t], LETTERS[p]) for t, p in zip(labels, predicted, strict=True) if t != p
    )
    return [
        {"true": t, "predicted": p, "count": c, "same_family": same_family(t, p)}
        for (t, p), c in pairs.most_common(n)
    ]


def share_within_family(predicted: np.ndarray, labels: np.ndarray) -> float:
    wrong = [(LETTERS[t], LETTERS[p]) for t, p in zip(labels, predicted, strict=True) if t != p]
    return sum(same_family(t, p) for t, p in wrong) / max(len(wrong), 1)
