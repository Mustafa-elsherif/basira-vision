import zipfile

import numpy as np
import pytest

from basira.data import Letters, load, read_csv_archive, split_validation


def test_archive_is_transposed_and_labels_start_at_zero(tmp_path):
    image = np.arange(1024) % 256
    row = ",".join(map(str, image)) + "\n"
    with zipfile.ZipFile(tmp_path / "a.zip", "w") as z:
        for split in ("Train", "Test"):
            z.writestr(f"csv{split}Images 2x1024.csv", row * 2)
            z.writestr(f"csv{split}Label 2x1.csv", "1\n28\n")
    read_csv_archive(tmp_path / "a.zip", tmp_path / "a.npz")
    train, _ = load(tmp_path / "a.npz")
    assert train.labels.tolist() == [0, 27]
    assert train.images[0, 5, 3] == image[3 * 32 + 5]


def test_validation_takes_whole_blocks_from_the_end():
    labels = np.tile(np.repeat([0, 1], 8), 20)
    images = np.arange(320, dtype=np.uint8)[:, None, None].repeat(32, 1).repeat(32, 2)
    train, held = split_validation(Letters(images, labels), 0.15)
    assert np.bincount(held.labels).tolist() == [24, 24]
    assert len(train) + len(held) == 320
    assert held.images[:, 0, 0].tolist() == [*range(16, 64)]


def test_mismatched_arrays_are_refused():
    with pytest.raises(ValueError, match="match"):
        Letters(np.zeros((2, 32, 32), np.uint8), np.zeros(3, int))
