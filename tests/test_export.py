import json

import pytest
import torch

from basira.export import load, read_web, save
from basira.model import LetterNet, run_folded


@pytest.fixture
def folder(tmp_path):
    torch.manual_seed(0)
    model = LetterNet().eval()
    logits, labels = torch.randn(50, 28), torch.randint(0, 28, (50,))
    save(tmp_path, model, logits, labels)
    return tmp_path, model


def test_both_files_reproduce_the_model(folder):
    path, model = folder
    x = torch.rand(2, 1, 32, 32)
    again, temperature = load(path)
    assert temperature > 0
    assert torch.allclose(again(x), model(x))
    assert torch.allclose(run_folded(read_web(path / "web.json"), x), model(x), atol=1e-4)


def test_tampered_shapes_are_refused(folder):
    path, _ = folder
    payload = json.loads((path / "web.json").read_text())
    payload["layers"][0]["weight_shape"] = [1, 1, 1, 1]
    (path / "web.json").write_text(json.dumps(payload))
    with pytest.raises(ValueError, match="shape"):
        read_web(path / "web.json")
