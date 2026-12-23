"""Save the model for Python (safetensors) and for the browser (JSON with base64 floats)."""

from __future__ import annotations

import base64
import json
from pathlib import Path

import numpy as np
import torch
from safetensors.torch import load_file, save_file

from .letters import LETTERS
from .model import LetterNet, fold
from .train import fit_temperature

FORMAT = "basira-1"


def save(folder: str | Path, model: LetterNet, valid_logits, valid_labels) -> float:
    folder = Path(folder)
    folder.mkdir(parents=True, exist_ok=True)
    # Weights first, so a later failure cannot lose a finished training run.
    save_file(model.state_dict(), folder / "model.safetensors")
    temperature = fit_temperature(valid_logits, valid_labels)
    layers = []
    for layer in fold(model):
        entry = {"type": layer["type"]}
        for key in ("weight", "bias"):
            if key in layer:
                array = layer[key].float().contiguous().numpy()
                entry[key] = base64.b64encode(array.astype("<f4").tobytes()).decode()
                entry[f"{key}_shape"] = list(array.shape)
        layers.append(entry)
    web = {
        "format": FORMAT,
        "letters": "".join(LETTERS),
        "temperature": temperature,
        "layers": layers,
    }
    (folder / "web.json").write_text(json.dumps(web, separators=(",", ":")))
    (folder / "meta.json").write_text(json.dumps({"temperature": temperature}) + "\n")
    return temperature


def load(folder: str | Path) -> tuple[LetterNet, float]:
    folder = Path(folder)
    model = LetterNet()
    model.load_state_dict(load_file(folder / "model.safetensors"))
    temperature = json.loads((folder / "meta.json").read_text())["temperature"]
    return model.eval(), float(temperature)


def read_web(path: str | Path) -> list[dict]:
    """Decode the browser file, checking every shape, as the browser does."""
    payload = json.loads(Path(path).read_text())
    if payload.get("format") != FORMAT:
        raise ValueError("unknown model format")
    layers = []
    for entry in payload["layers"]:
        layer = {"type": entry["type"]}
        for key in ("weight", "bias"):
            if key in entry:
                raw = base64.b64decode(entry[key], validate=True)
                shape = entry[f"{key}_shape"]
                if len(raw) != 4 * int(np.prod(shape)):
                    raise ValueError("a weight does not match its shape")
                layer[key] = torch.from_numpy(np.frombuffer(raw, "<f4").reshape(shape).copy())
        layers.append(layer)
    return layers
