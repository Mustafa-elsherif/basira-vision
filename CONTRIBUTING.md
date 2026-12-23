# Contributing

```bash
pip install torch --index-url https://download.pytorch.org/whl/cpu
pip install -e ".[dev]"
pytest              # browser tests also need Node.js
ruff check . && ruff format --check .
```

To retrain:

```bash
python scripts/prepare_data.py
python scripts/train.py                  # about 10 minutes on two CPU cores
python scripts/evaluate.py --baselines
python scripts/publish.py                # copies the browser weights into docs/
```

Choose settings on the validation writers. The test writers are for the final report only.
