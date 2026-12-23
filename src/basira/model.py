"""A small convolutional network, sized to run in a browser without a library."""

from __future__ import annotations

import torch
from torch import Tensor, nn

from .letters import LETTERS


def _conv(a: int, b: int) -> list[nn.Module]:
    return [nn.Conv2d(a, b, 3, padding=1, bias=False), nn.BatchNorm2d(b), nn.ReLU()]


class LetterNet(nn.Module):
    def __init__(self, width: int = 32, dropout: float = 0.3) -> None:
        super().__init__()
        w = width
        self.features = nn.Sequential(
            *_conv(1, w), *_conv(w, w), nn.MaxPool2d(2),
            *_conv(w, 2 * w), *_conv(2 * w, 2 * w), nn.MaxPool2d(2),
            *_conv(2 * w, 4 * w), nn.MaxPool2d(2),
        )  # fmt: skip
        self.head = nn.Sequential(nn.Dropout(dropout), nn.Linear(4 * w, len(LETTERS)))

    def forward(self, x: Tensor) -> Tensor:
        return self.head(self.features(x).mean((2, 3)))

    def size(self) -> int:
        return sum(p.numel() for p in self.parameters())


def fold(model: LetterNet) -> list[dict]:
    """Merge each batch norm into the convolution before it.

    The result is a plain list of layers that ``docs/basira.js`` can run.
    """
    layers: list[dict] = []
    modules = list(model.features)
    for i, module in enumerate(modules):
        if isinstance(module, nn.Conv2d):
            norm = modules[i + 1]
            factor = norm.weight / torch.sqrt(norm.running_var + norm.eps)
            weight = module.weight * factor[:, None, None, None]
            bias = norm.bias - norm.running_mean * factor
            layers.append({"type": "conv", "weight": weight.detach(), "bias": bias.detach()})
        elif isinstance(module, nn.MaxPool2d):
            layers.append({"type": "pool"})
    linear = model.head[1]
    layers.append({"type": "dense", "weight": linear.weight.detach(), "bias": linear.bias.detach()})
    return layers


def run_folded(layers: list[dict], x: Tensor) -> Tensor:
    """Reference forward pass over folded layers, matching the browser code."""
    for layer in layers:
        if layer["type"] == "conv":
            x = torch.relu(nn.functional.conv2d(x, layer["weight"], layer["bias"], padding=1))
        elif layer["type"] == "pool":
            x = nn.functional.max_pool2d(x, 2)
        else:
            x = nn.functional.linear(x.mean((2, 3)), layer["weight"], layer["bias"])
    return x
