"""Reading the dataset and splitting it without mixing writers."""

from __future__ import annotations

import io
import zipfile
from dataclasses import dataclass
from pathlib import Path

import numpy as np

SIDE = 32


@dataclass(frozen=True)
class Letters:
    images: np.ndarray  # uint8, shape (n, 32, 32), ink is bright
    labels: np.ndarray  # int64, 0 to 27

    def __post_init__(self) -> None:
        if self.images.shape != (len(self.labels), SIDE, SIDE):
            raise ValueError("images and labels do not match")

    def __len__(self) -> int:
        return len(self.labels)

    def take(self, index: np.ndarray) -> Letters:
        return Letters(self.images[index], self.labels[index])


def _table(archive: zipfile.ZipFile, word: str) -> np.ndarray:
    name = next(n for n in archive.namelist() if word in n)
    return np.loadtxt(io.BytesIO(archive.read(name)), delimiter=",", dtype=np.int64)


def read_csv_archive(source: Path, target: Path) -> None:
    """Convert the published CSV files. They store images by column, so transpose."""
    with zipfile.ZipFile(source) as archive:
        arrays = {}
        for split in ("Train", "Test"):
            pixels = _table(archive, f"csv{split}Images").astype(np.uint8)
            arrays[f"{split.lower()}_images"] = pixels.reshape(-1, SIDE, SIDE).transpose(0, 2, 1)
            arrays[f"{split.lower()}_labels"] = _table(archive, f"csv{split}Label") - 1
    np.savez_compressed(target, **arrays)


def load(path: str | Path) -> tuple[Letters, Letters]:
    with np.load(path, allow_pickle=False) as f:
        return (
            Letters(f["train_images"], f["train_labels"]),
            Letters(f["test_images"], f["test_labels"]),
        )


def split_validation(
    train: Letters, share: float = 0.15, block: int = 8
) -> tuple[Letters, Letters]:
    """Hold out the last blocks of every letter.

    The files do not name the writers, but each writer's samples sit next to
    each other in blocks of eight. A random split would put one person's
    writing on both sides and make validation look better than it is.
    """
    held = np.zeros(len(train), dtype=bool)
    for letter in np.unique(train.labels):
        index = np.flatnonzero(train.labels == letter)
        count = round(len(index) * share / block) * block
        held[index[len(index) - count :]] = True
    return train.take(np.flatnonzero(~held)), train.take(np.flatnonzero(held))
