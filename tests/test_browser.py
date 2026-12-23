"""The browser code must give the same results as the Python code."""

import json
import shutil
import subprocess
from pathlib import Path

import numpy as np
import pytest
import torch

from basira.export import save
from basira.model import LetterNet
from basira.normalize import normalize

RUNNER = Path(__file__).with_name("run_js.js")
pytestmark = pytest.mark.skipif(shutil.which("node") is None, reason="needs Node.js")


def run(job):
    done = subprocess.run(
        ["node", str(RUNNER)], input=json.dumps(job), capture_output=True, text=True,
        check=True, timeout=120,
    )  # fmt: skip
    return json.loads(done.stdout)


@pytest.mark.parametrize("shape", [(32, 32), (280, 200), (17, 90)])
def test_normalisation_matches(shape):
    rng = np.random.default_rng(sum(shape))
    image = np.zeros(shape)
    h, w = shape
    image[h // 5 : h - h // 4, w // 3 : w // 3 + max(w // 6, 2)] = rng.random()
    image += (rng.random(shape) > 0.97) * rng.random(shape)
    image = image.clip(0, 1)
    got = np.array(run({"image": image.ravel().tolist(), "h": h, "w": w})["normalized"])
    assert np.abs(got - normalize(image).ravel()).max() < 1e-5


def test_scores_match(tmp_path):
    torch.manual_seed(0)
    model = LetterNet().train()
    model(torch.rand(32, 1, 32, 32))
    model.eval()
    save(tmp_path, model, torch.randn(20, 28), torch.randint(0, 28, (20,)))
    x = torch.rand(3, 1, 32, 32)
    out = run({"model": str(tmp_path / "web.json"), "inputs": x.flatten(1).tolist()})
    assert np.abs(np.array(out["scores"]) - model(x).detach().numpy()).max() < 1e-3
