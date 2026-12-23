import torch
import torch.nn.functional as F

from basira.augment import augment


def test_shape_and_range_are_kept():
    batch = torch.rand(8, 1, 32, 32)
    out = augment(batch, torch.Generator().manual_seed(0))
    assert out.shape == batch.shape
    assert out.min() >= 0 and out.max() <= 1


def test_zero_strength_only_changes_pen_width():
    batch = torch.zeros(64, 1, 32, 32)
    batch[:, :, 10:22, 14:18] = 1
    out = augment(batch, torch.Generator().manual_seed(0), strength=0)
    thick = F.max_pool2d(batch, 3, 1, 1)
    thin = -F.max_pool2d(-batch, 3, 1, 1)
    for image, a, b, c in zip(out, batch, thick, thin, strict=True):
        assert any(torch.allclose(image, option, atol=1e-5) for option in (a, b, c))


def test_same_seed_same_result():
    batch = torch.rand(4, 1, 32, 32)
    first = augment(batch, torch.Generator().manual_seed(3))
    assert torch.equal(first, augment(batch, torch.Generator().manual_seed(3)))
