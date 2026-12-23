"""Changes that a real hand makes: tilt, size, position and pen width.

Mirroring is left out on purpose: a mirrored letter is not the same letter.
"""

from __future__ import annotations

import math

import torch
import torch.nn.functional as F
from torch import Tensor


def augment(batch: Tensor, generator: torch.Generator, strength: float = 1.0) -> Tensor:
    """``batch`` is (n, 1, 32, 32) in [0, 1]."""
    n = batch.shape[0]

    def uniform(low: float, high: float) -> Tensor:
        return low + (high - low) * torch.rand(n, generator=generator)

    angle = uniform(-12, 12) * strength * math.pi / 180
    scale = 1 + uniform(-0.12, 0.12) * strength
    shear = uniform(-0.15, 0.15) * strength
    shift = torch.stack([uniform(-0.12, 0.12), uniform(-0.12, 0.12)], 1) * strength
    cos, sin = torch.cos(angle) / scale, torch.sin(angle) / scale
    theta = torch.stack(
        [torch.stack([cos, -sin + shear, shift[:, 0]], 1), torch.stack([sin, cos, shift[:, 1]], 1)],
        1,
    )
    grid = F.affine_grid(theta, list(batch.shape), align_corners=False)
    out = F.grid_sample(batch, grid, align_corners=False, padding_mode="zeros")
    # Thicker or thinner pen, chosen per image.
    pen = torch.rand(n, generator=generator)
    thick = F.max_pool2d(out, 3, 1, 1)
    thin = -F.max_pool2d(-out, 3, 1, 1)
    out = torch.where((pen < 0.2)[:, None, None, None], thick, out)
    out = torch.where((pen > 0.9)[:, None, None, None], thin, out)
    return out.clamp(0, 1)
