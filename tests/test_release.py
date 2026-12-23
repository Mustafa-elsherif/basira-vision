"""The shipped files agree with each other and can read a drawn letter."""

from pathlib import Path

import numpy as np
import torch

from basira.export import read_web
from basira.model import run_folded
from basira.reader import Reader

PAGE_MODEL = Path(__file__).resolve().parent.parent / "docs" / "model.json"


def test_package_and_page_hold_the_same_model():
    x = torch.rand(2, 1, 32, 32)
    with torch.inference_mode():
        a, b = Reader().model(x), run_folded(read_web(PAGE_MODEL), x)
    assert torch.allclose(a, b, atol=1e-3)


def test_a_drawn_baa_is_read():
    ink = np.zeros((280, 280))
    t = np.linspace(0, np.pi, 400)
    for x, y in zip(140 + 90 * np.cos(t), 110 + 45 * np.sin(t), strict=True):
        ink[int(y) - 8 : int(y) + 8, int(x) - 8 : int(x) + 8] = 1
    ink[195:215, 130:150] = 1
    assert Reader().read_ink(ink)[0].letter == "ب"
