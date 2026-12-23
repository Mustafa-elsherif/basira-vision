"""Fit on grouped samples and select the best validation epoch."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import torch
from safetensors.torch import save_file

from basira.data import load, split_validation
from basira.export import save
from basira.train import Settings, fit, logits_of, to_tensor

ROOT = Path(__file__).resolve().parent.parent


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--epochs", type=int, default=30)
    parser.add_argument("--strength", type=float, default=1.0)
    parser.add_argument("--name", default="model")
    args = parser.parse_args()
    torch.set_num_threads(2)
    train_all, _ = load(ROOT / "data" / "letters.npz")
    train, valid = split_validation(train_all)
    settings = Settings(epochs=args.epochs, strength=args.strength)
    model, history = fit(to_tensor(train), to_tensor(valid), settings)
    valid_x, valid_y = to_tensor(valid)
    folder = ROOT / "runs" / args.name
    folder.mkdir(parents=True, exist_ok=True)
    save_file(model.state_dict(), folder / "before_calibration.safetensors")
    save(folder, model, logits_of(model, valid_x), valid_y)
    (folder / "history.json").write_text(json.dumps(history, indent=1) + "\n")


if __name__ == "__main__":
    main()
