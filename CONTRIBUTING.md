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
python scripts/train.py                  # about 8 minutes on two CPU cores
python scripts/train.py --strength 0 --name no-augmentation
python scripts/evaluate.py --runs model no-augmentation --baselines
python scripts/publish.py                # copies the browser weights into docs/
```

Choose settings on the validation writers. The test writers are for the final report only.
