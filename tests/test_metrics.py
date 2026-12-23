import numpy as np
import pytest
import torch

from basira.metrics import calibration_error, share_within_family, top_confusions, writer_interval
from basira.train import fit_temperature


def test_perfectly_calibrated_scores_have_no_error():
    probabilities = np.array([[0.75, 0.25]] * 4)
    assert calibration_error(probabilities, np.array([0, 0, 0, 1])) == pytest.approx(0)


def test_overconfidence_is_measured():
    probabilities = np.array([[0.99, 0.01]] * 2)
    assert calibration_error(probabilities, np.array([0, 1])) == pytest.approx(0.49)


def test_writer_interval_contains_the_mean():
    correct = np.array([1, 0] * 50)
    low, high = writer_interval(correct, np.arange(100) // 10)
    assert low <= 0.5 <= high


def test_confusions_and_families():
    labels, predicted = np.array([1, 1, 1, 4]), np.array([2, 2, 1, 9])
    assert top_confusions(predicted, labels)[0] == {
        "true": "ب", "predicted": "ت", "count": 2, "same_family": True
    }  # fmt: skip
    assert share_within_family(predicted, labels) == pytest.approx(2 / 3)


def test_temperature_cools_overconfident_scores():
    torch.manual_seed(0)
    labels = torch.randint(0, 5, (500,))
    logits = torch.randn(500, 5)
    logits[torch.arange(250), labels[:250]] += 3  # Half are right.
    assert fit_temperature(logits * 10, labels) > 3


def test_temperature_accepts_scores_from_inference_mode():
    with torch.inference_mode():
        logits = torch.randn(50, 5)
    assert fit_temperature(logits, torch.randint(0, 5, (50,))) > 0
