import torch

from basira.augment import augment


def test_shape_and_range_are_kept():
    batch = torch.rand(8, 1, 32, 32)
    out = augment(batch, torch.Generator().manual_seed(0))
    assert out.shape == batch.shape
    assert out.min() >= 0 and out.max() <= 1


def test_zero_strength_only_changes_pen_width():
    batch = torch.zeros(64, 1, 32, 32)
    batch[:, :, 10:22, 15:17] = 1
    out = augment(batch, torch.Generator().manual_seed(0), strength=0)
    same = ((out - batch).abs() < 1e-5).flatten(1).all(1).float().mean()
    assert 0.6 < same < 0.8


def test_same_seed_same_result():
    batch = torch.rand(4, 1, 32, 32)
    first = augment(batch, torch.Generator().manual_seed(3))
    assert torch.equal(first, augment(batch, torch.Generator().manual_seed(3)))
