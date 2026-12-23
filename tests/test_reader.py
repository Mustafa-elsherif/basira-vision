import numpy as np
import pytest
import torch
from PIL import Image

from basira.cli import main
from basira.export import save
from basira.model import LetterNet
from basira.reader import Reader, image_to_ink


@pytest.fixture(scope="module")
def reader(tmp_path_factory):
    folder = tmp_path_factory.mktemp("model")
    torch.manual_seed(0)
    save(folder, LetterNet().eval(), torch.randn(30, 28), torch.randint(0, 28, (30,)))
    return Reader(folder)


def test_dark_ink_on_paper_is_inverted():
    page = np.full((40, 40), 230, np.uint8)
    page[10:30, 18:22] = 20
    ink = image_to_ink(Image.fromarray(page))
    assert ink[20, 20] > 0.9 and ink[0, 0] < 0.1


def test_three_ranked_guesses(reader):
    ink = np.zeros((64, 64))
    ink[10:50, 30:34] = 1
    guesses = reader.read_ink(ink)
    assert len(guesses) == 3
    assert guesses[0].probability >= guesses[1].probability >= guesses[2].probability


def test_blank_image_gives_no_guess(reader):
    assert reader.read_ink(np.zeros((32, 32))) == []


def test_huge_images_are_refused():
    with pytest.raises(ValueError, match="large"):
        image_to_ink(Image.new("L", (5000, 5000)))


def test_command_reports_unreadable_files(tmp_path, capsys, monkeypatch, reader):
    monkeypatch.setattr("basira.cli.Reader", lambda: reader)
    bad = tmp_path / "x.png"
    bad.write_bytes(b"not an image")
    good = tmp_path / "a.png"
    Image.new("L", (40, 40), 255).save(good)
    assert main(["read", str(bad), str(good)]) == 1
    assert "cannot read" in capsys.readouterr().err


def test_file_limits_do_not_change_process_settings(reader, tmp_path):
    path = tmp_path / "blank.png"
    Image.new("L", (12, 12), 255).save(path)
    original = Image.MAX_IMAGE_PIXELS
    assert not reader.read_file(path)
    assert original == Image.MAX_IMAGE_PIXELS


@pytest.mark.parametrize("top", [-1, 0, 29])
def test_invalid_result_count(reader, top):
    with pytest.raises(ValueError, match="top"):
        reader.read_ink(np.zeros((4, 4)), top)


def test_invalid_pixels(reader):
    with pytest.raises(ValueError, match="finite"):
        reader.read_ink(np.full((4, 4), np.nan))


def test_transparent_black_canvas_is_paper():
    image = Image.new("RGBA", (24, 24), (0, 0, 0, 0))
    image.putpixel((12, 12), (0, 0, 0, 255))
    ink = image_to_ink(image)
    assert ink[0, 0] == 0
    assert ink[12, 12] == 1
