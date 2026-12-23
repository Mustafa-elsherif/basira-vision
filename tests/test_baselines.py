import numpy as np
import pytest

from basira.baselines import baselines, flat


@pytest.mark.parametrize("name", list(baselines()))
def test_each_baseline_learns_a_simple_pattern(name):
    rng = np.random.default_rng(0)
    labels = np.arange(200) % 2
    images = rng.random((200, 1, 32, 32)) * 0.2
    images[labels == 1, :, :, :16] += 0.8
    model = baselines()[name].fit(flat(images[:150]), labels[:150])
    assert (model.predict(flat(images[150:])) == labels[150:]).mean() > 0.95
