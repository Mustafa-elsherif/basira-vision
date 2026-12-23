import torch
from torch.nn import functional as F

from basira.train import fit_temperature


def test_calibrate_inference_outputs_without_changing_predictions():
    with torch.inference_mode():
        logits = torch.tensor([[9.0, 0.0], [9.0, 0.0], [9.0, 0.0], [0.0, 9.0]])
        labels = torch.zeros(4, dtype=torch.long)
    temperature = fit_temperature(logits, labels)
    assert 1 < temperature < 20
    scaled = logits / temperature
    assert F.cross_entropy(scaled, labels) < F.cross_entropy(logits, labels)
    assert torch.equal(scaled.argmax(1), logits.argmax(1))
