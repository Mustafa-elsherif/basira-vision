import numpy as np
import pytest

from basira.normalize import INNER, SIDE, normalize


def square(size, top, left, side):
    image = np.zeros((size, size))
    image[top : top + side, left : left + side] = 1.0
    return image


def ink_box(image):
    rows = np.flatnonzero((image > 0.15).any(1))
    cols = np.flatnonzero((image > 0.15).any(0))
    return rows[0], rows[-1], cols[0], cols[-1]


@pytest.mark.parametrize(("size", "top", "left", "side"), [(32, 3, 20, 8), (400, 10, 250, 120)])
def test_any_position_and_size_ends_up_centred(size, top, left, side):
    assert ink_box(normalize(square(size, top, left, side))) == (6, 25, 6, 25)


def test_tall_strokes_keep_their_shape():
    image = np.zeros((100, 100))
    image[10:90, 48:52] = 1
    top, bottom, left, right = ink_box(normalize(image))
    assert bottom - top + 1 == INNER
    assert right - left + 1 <= 3


def test_blank_and_bad_input():
    assert not normalize(np.zeros((50, 50))).any()
    assert normalize(np.zeros((50, 50))).shape == (SIDE, SIDE)
    with pytest.raises(ValueError, match="two-dimensional"):
        normalize(np.zeros(5))


def test_values_stay_in_range():
    out = normalize(np.random.default_rng(0).random((60, 40)))
    assert out.min() >= 0 and out.max() <= 1
