"""Score the network, the baselines and the browser path on the published test split."""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

from basira.augment import augment
from basira.baselines import baselines, flat
from basira.data import load, split_validation
from basira.export import load as load_model
from basira.metrics import (
    calibration_error,
    share_within_family,
    top_confusions,
    writer_interval,
)
from basira.train import logits_of, to_tensor

ROOT = Path(__file__).resolve().parent.parent
# Writer ids are not published. Each run of 56 test images covers the alphabet
# twice in order. This is a block bootstrap, not verified writer identity.
BLOCK = 56


def summary(correct: np.ndarray, blocks: np.ndarray) -> dict:
    return {"accuracy": round(float(correct.mean()), 4), "ci95": writer_interval(correct, blocks)}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--runs", nargs="+", default=["model"])
    parser.add_argument("--baselines", action="store_true")
    args = parser.parse_args()
    torch.set_num_threads(2)
    train_all, test = load(ROOT / "data" / "letters.npz")
    x, y = to_tensor(test)
    labels = y.numpy()
    blocks = np.arange(len(test)) // BLOCK
    out_path = ROOT / "docs" / "results.json"
    report = json.loads(out_path.read_text()) if out_path.exists() else {}
    report.update({"test_images": len(test), "test_blocks": int(blocks.max() + 1)})

    for run in args.runs:
        model, temperature = load_model(ROOT / "runs" / run)
        logits = logits_of(model, x)
        predicted = logits.argmax(1).numpy()
        correct = predicted == labels
        raw = F.softmax(logits, 1).numpy()
        calibrated = F.softmax(logits / temperature, 1).numpy()
        top3 = (logits.topk(3, 1).indices.numpy() == labels[:, None]).any(1)
        entry = {
            "parameters": model.size(),
            **summary(correct, blocks),
            "top3_accuracy": round(float(top3.mean()), 4),
            "temperature": round(temperature, 3),
            "calibration_error_raw": round(calibration_error(raw, labels), 4),
            "calibration_error_calibrated": round(calibration_error(calibrated, labels), 4),
            "errors_within_family": round(share_within_family(predicted, labels), 4),
            "confusions": top_confusions(predicted, labels),
        }
        confident = calibrated.max(1) >= 0.6
        entry["answered_when_sure"] = round(float(confident.mean()), 4)
        entry["accuracy_when_sure"] = round(float(correct[confident].mean()), 4)
        # Harder handwriting than the test set has: stronger tilt, shear and pen changes.
        robust = {}
        for strength in (1.0, 2.0):
            g = torch.Generator().manual_seed(11)
            shifted = augment(x, g, strength)
            hits = logits_of(model, shifted).argmax(1).numpy() == labels
            robust[f"strength_{strength:g}"] = round(float(hits.mean()), 4)
        entry["distorted_test"] = robust
        started = time.perf_counter()
        logits_of(model, x[:1])
        for i in range(50):
            logits_of(model, x[i : i + 1])
        entry["python_ms_per_letter"] = round((time.perf_counter() - started) * 20, 2)
        report.setdefault("networks", {})[run] = entry
        print(run, entry["accuracy"], entry["ci95"])

    if args.baselines:
        train, _ = split_validation(train_all)
        tx, ty = to_tensor(train)  # The same samples the network learned from.
        result = {}
        for name, estimator in baselines().items():
            started = time.perf_counter()
            estimator.fit(flat(tx.numpy()), ty.numpy())
            correct = estimator.predict(flat(x.numpy())) == labels
            result[name] = {
                **summary(correct, blocks),
                "fit_seconds": round(time.perf_counter() - started, 1),
            }
            print(name, result[name])
        report["baselines"] = result
    out_path.write_text(json.dumps(report, indent=2, ensure_ascii=False) + "\n")


if __name__ == "__main__":
    main()
