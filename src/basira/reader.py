"""Read a letter from an image file."""

from __future__ import annotations

from dataclasses import dataclass
from importlib import resources
from pathlib import Path

import numpy as np
import torch
from PIL import Image

from .export import load
from .letters import LETTERS, NAMES
from .normalize import normalize

MAX_PIXELS = 20_000_000


@dataclass(frozen=True)
class Guess:
    letter: str
    name: str
    probability: float


def image_to_ink(image: Image.Image) -> np.ndarray:
    """Grey values in [0, 1] with bright ink, whichever way round the photo is."""
    if image.width * image.height > MAX_PIXELS:
        raise ValueError("the image is too large")
    if "A" in image.getbands() or "transparency" in image.info:
        rgba = image.convert("RGBA")
        image = Image.alpha_composite(Image.new("RGBA", image.size, "white"), rgba)
    grey = np.asarray(image.convert("L"), dtype=np.float64) / 255
    # Most of a page is background, so a bright median means dark ink.
    return 1 - grey if np.median(grey) > 0.5 else grey


class Reader:
    def __init__(self, folder: str | Path | None = None) -> None:
        if folder is None:
            with resources.as_file(resources.files("basira") / "weights") as path:
                self.model, self.temperature = load(path)
        else:
            self.model, self.temperature = load(folder)

    @torch.inference_mode()
    def read_ink(self, ink: np.ndarray, top: int = 3) -> list[Guess]:
        if not 1 <= top <= len(LETTERS):
            raise ValueError("top must be between 1 and 28")
        if ink.ndim != 2 or ink.size > MAX_PIXELS or not np.isfinite(ink).all():
            raise ValueError("expected a bounded, finite grayscale image")
        x = torch.from_numpy(normalize(ink))[None, None]
        if not x.any():
            return []
        p = torch.softmax(self.model(x)[0] / self.temperature, 0)
        best = p.topk(top)
        return [
            Guess(LETTERS[i], NAMES[i], round(float(v), 4))
            for v, i in zip(best.values, best.indices.tolist(), strict=True)
        ]

    def read_file(self, path: str | Path, top: int = 3) -> list[Guess]:
        with Image.open(path) as image:
            return self.read_ink(image_to_ink(image), top)
