# Contributing

Use Python 3.12 with CPU PyTorch and Node.js 22 or newer.

```sh
python -m pip install -e ".[dev]"
python -m pytest -q
node --test tests/model.test.js
ruff check . && ruff format --check .
```

Follow the [release recipe](README.md#reproduce-this-run) on a separate branch. Choose hyperparameters on validation data. Keep the test partition for final measurement. For a new checkpoint, update all of the following together.

- Python safetensors file and folded web weights
- Training history and calibration measurements
- Per-letter confusion matrix and comparison report
- Model limitations and any changes to preprocessing
- Mobile and desktop drawing checks using the Pages workflow

Keep raw scans and runs out of Git. Reproduce UI problems with simple drawn strokes rather than identifying samples.
