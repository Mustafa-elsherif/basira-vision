"""Training and calibration."""

from __future__ import annotations

import math
import time
from dataclasses import dataclass

import numpy as np
import torch
import torch.nn.functional as F
from torch import Tensor

from .augment import augment
from .data import Letters
from .model import LetterNet
from .normalize import normalize


def to_tensor(letters: Letters) -> tuple[Tensor, Tensor]:
    """Normalise every image the way the browser will."""
    images = np.stack([normalize(i / 255.0) for i in letters.images])
    return torch.from_numpy(images)[:, None], torch.from_numpy(letters.labels)


@dataclass
class Settings:
    epochs: int = 30
    batch: int = 128
    rate: float = 3e-3
    weight_decay: float = 5e-4
    smoothing: float = 0.05
    strength: float = 1.0
    seed: int = 7


@torch.inference_mode()
def logits_of(model: LetterNet, x: Tensor, batch: int = 512) -> Tensor:
    model.eval()
    return torch.cat([model(x[i : i + batch]) for i in range(0, len(x), batch)])


def accuracy(model: LetterNet, x: Tensor, y: Tensor) -> float:
    return float((logits_of(model, x).argmax(1) == y).float().mean())


def fit(
    train: tuple[Tensor, Tensor],
    valid: tuple[Tensor, Tensor],
    settings: Settings,
    log=print,
) -> tuple[LetterNet, list[dict]]:
    """Train with one-cycle learning rates; keep the weights with the best validation score."""
    torch.manual_seed(settings.seed)
    generator = torch.Generator().manual_seed(settings.seed)
    model = LetterNet()
    optimizer = torch.optim.AdamW(
        model.parameters(), lr=settings.rate, weight_decay=settings.weight_decay
    )
    x, y = train
    steps = settings.epochs * math.ceil(len(x) / settings.batch)
    schedule = torch.optim.lr_scheduler.OneCycleLR(optimizer, settings.rate, total_steps=steps)
    history, best, kept = [], -1.0, None
    started = time.perf_counter()
    for epoch in range(settings.epochs):
        model.train()
        order = torch.randperm(len(x), generator=generator)
        total = 0.0
        for start in range(0, len(x), settings.batch):
            index = order[start : start + settings.batch]
            images = augment(x[index], generator, settings.strength)
            loss = F.cross_entropy(model(images), y[index], label_smoothing=settings.smoothing)
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            optimizer.step()
            schedule.step()
            total += loss.item() * len(index)
        score = accuracy(model, *valid)
        history.append(
            {
                "epoch": epoch + 1,
                "loss": round(total / len(x), 4),
                "valid_accuracy": round(score, 4),
                "minutes": round((time.perf_counter() - started) / 60, 1),
            }
        )
        log(history[-1])
        if score > best:
            best, kept = score, {k: v.clone() for k, v in model.state_dict().items()}
    model.load_state_dict(kept)
    return model.eval(), history


def fit_temperature(logits: Tensor, labels: Tensor) -> float:
    """One number that makes confidence match accuracy on held-out data."""
    # LBFGS needs ordinary tensors to differentiate with respect to temperature.
    logits, labels = logits.detach().clone(), labels.detach().clone()
    log_t = torch.zeros(1, requires_grad=True)
    optimizer = torch.optim.LBFGS([log_t], lr=0.1, max_iter=200)

    def closure():
        optimizer.zero_grad()
        loss = F.cross_entropy(logits / log_t.exp(), labels)
        loss.backward()
        return loss

    optimizer.step(closure)
    return float(log_t.detach().exp())
