# Basira · بصيرة

[**Live Arabic demo**](https://mustafa-elsherif.github.io/basira-vision/) · [Release files](https://github.com/Mustafa-elsherif/basira-vision/releases) · [Private security reports](https://github.com/Mustafa-elsherif/basira-vision/security/advisories/new)

ارسم حرفًا واحدًا على الشاشة وجرّب وضع التدريب. يتعرّف النموذج على الحروف المنفصلة فقط.

The browser evaluates the folded CNN locally. Draw one isolated character at a time. Predictions are suggestions for practice. Do not use them to grade learners.

![Live browser interface](docs/images/live.png)

Draw one Arabic letter. See three predictions, practice a requested character, or inspect which letters are hardest to tell apart. The interactive page uses canvas and a compact convolutional network with no remote inference endpoint.

[Model performance](#results) · [Training log](docs/history.json) · [Data provenance](docs/DATA.md) · [Security](SECURITY.md)

## Results

The selected **142,780 parameter** CNN was evaluated on **3,360 held-out scans**. All methods used the same fitting subset.

| Method | Top-1 | Top-3 |
|---|---:|---:|
| Logistic regression | 79.26% | — |
| k nearest neighbours | 83.27% | — |
| PCA and RBF support vector machine | 87.53% | — |
| Basira CNN | **97.50%** | **99.67%** |

The 95% block bootstrap interval for top-1 was 96.64% to 98.27%. Expected calibration error changed from 6.77% to 1.02%. Under the stronger synthetic distortion setting, top-1 fell to 92.80%. The augmented test is a stress check on the same images.

The top-three column measures how often the right letter appears among three choices. Confidence is calibrated using a temperature fitted on validation examples. Inspect the [complete metrics](docs/results.json) or the [28 × 28 confusion counts](docs/letters.json). Each row is one true character in Arabic alphabet order and each column is a predicted character. Drawings from a phone can look quite different from the scanned samples.

## From ink to a prediction

1. Find the ink bounds, center the crop in a square, resample with bilinear interpolation and place a 20 × 20 image inside a 32 × 32 field.
2. Run five convolutional layers with batch normalization and ReLU, three max-pooling stages, global averaging and a 28-class head. Training adds geometric and stroke variation without mirroring.
3. Fold normalization parameters into the convolutions and export float arrays for the browser. Tests compare the released JavaScript scores to PyTorch on the same inputs.
4. Show a confidence warning below 60% and compare dot patterns during practice. A confident prediction can still be wrong.

## Run locally

Use Python 3.12, Node.js 22 or newer and a CPU installation of PyTorch. The wheel contains the trained model.

```sh
git clone https://github.com/Mustafa-elsherif/basira-vision
cd basira-vision
python -m venv .venv
. .venv/bin/activate
python -m pip install ".[dev]"
basira read letter.png --json
python -m pytest -q
node --test tests/model.test.js
python -m http.server 8080 --directory docs --bind 127.0.0.1
```

Open [the local pad](http://127.0.0.1:8080). The CLI accepts one or more single-letter crops and returns no guesses for a blank image.

## Reproduce this run

From the checkout, install in editable mode so scripts use the current source. The first step downloads and verifies the upstream CSV archive. Training writes to the ignored runs directory. Evaluation and publication refresh versioned assets, so work on a separate branch.

```sh
python -m pip install -e ".[dev]"
python scripts/prepare_data.py
python scripts/train.py --epochs 12 --name pilot
python scripts/evaluate.py --runs pilot --baselines
python scripts/letter_report.py --run pilot
python scripts/publish.py --run pilot
cp runs/pilot/history.json docs/history.json
python -m pytest -q
```

The release used seed 7, AdamW, a one-cycle learning rate schedule and label smoothing of 0.05. The split uses the original test partition and holds back contiguous training samples for model selection. Writer identities are unavailable in the CSV. See the [split and calibration notes](docs/DATA.md).

## Credits

Mustafa ElSherif · [MIT code license](LICENSE). Data by Ahmed El-Sawy, Mohamed Loey and Hazem EL-Bakry. The original handwriting images are not bundled.
