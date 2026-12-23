"""Bring any drawing into the dataset's frame: cropped, squared, 20 px, centred.

``docs/basira.js`` repeats this procedure step by step, so a letter drawn in
the browser reaches the model in the same form as the training images.
"""

from __future__ import annotations

import numpy as np

SIDE, INNER, THRESHOLD, SAMPLES = 32, 20, 0.15, 4


def _bilinear(image: np.ndarray, y: np.ndarray, x: np.ndarray) -> np.ndarray:
    h, w = image.shape
    y, x = np.clip(y, 0, h - 1), np.clip(x, 0, w - 1)
    y0, x0 = np.floor(y).astype(int), np.floor(x).astype(int)
    y1, x1 = np.minimum(y0 + 1, h - 1), np.minimum(x0 + 1, w - 1)
    fy, fx = y - y0, x - x0
    top = image[y0, x0] * (1 - fx) + image[y0, x1] * fx
    bottom = image[y1, x0] * (1 - fx) + image[y1, x1] * fx
    return top * (1 - fy) + bottom * fy


def normalize(image: np.ndarray) -> np.ndarray:
    """``image`` holds bright ink on a dark ground, values 0 to 1. Returns 32x32 float32."""
    image = np.asarray(image, dtype=np.float64)
    if image.ndim != 2 or min(image.shape) < 1:
        raise ValueError("expected one two-dimensional image")
    out = np.zeros((SIDE, SIDE), dtype=np.float32)
    rows = np.flatnonzero((image > THRESHOLD).any(1))
    cols = np.flatnonzero((image > THRESHOLD).any(0))
    if not rows.size:
        return out
    top, left = rows[0], cols[0]
    height, width = rows[-1] - top + 1, cols[-1] - left + 1
    side = max(height, width)
    # Centre the ink inside a square of the longer side.
    y0, x0 = top - (side - height) / 2, left - (side - width) / 2
    step = side / INNER
    offsets = (np.arange(SAMPLES) + 0.5) / SAMPLES
    grid = (np.arange(INNER)[:, None] + offsets[None, :]).ravel() * step - 0.5
    ys, xs = np.meshgrid(y0 + grid, x0 + grid, indexing="ij")
    inside = (ys > -0.5) & (ys < image.shape[0] - 0.5) & (xs > -0.5) & (xs < image.shape[1] - 0.5)
    values = np.where(inside, _bilinear(image, ys, xs), 0.0)
    small = values.reshape(INNER, SAMPLES, INNER, SAMPLES).mean((1, 3))
    start = (SIDE - INNER) // 2
    out[start : start + INNER, start : start + INNER] = small
    return out
