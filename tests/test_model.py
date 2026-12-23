import torch

from basira.model import LetterNet, fold, run_folded


def test_output_has_one_score_per_letter():
    assert LetterNet()(torch.rand(3, 1, 32, 32)).shape == (3, 28)


def test_folded_layers_give_the_same_scores():
    torch.manual_seed(0)
    model = LetterNet(width=8)
    model.train()
    for _ in range(3):
        model(torch.rand(16, 1, 32, 32))  # Give batch norm non-trivial statistics.
    model.eval()
    x = torch.rand(4, 1, 32, 32)
    assert torch.allclose(run_folded(fold(model), x), model(x), atol=1e-4)


def test_size_is_small_enough_for_a_page():
    assert LetterNet().size() < 200_000
