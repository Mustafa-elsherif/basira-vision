# Basira · بصيرة

[**Live Arabic demo**](https://mustafa-elsherif.github.io/basira-vision/) · [Release files](https://github.com/Mustafa-elsherif/basira-vision/releases) · [Private security reports](https://github.com/Mustafa-elsherif/basira-vision/security/advisories/new)

**كراسة تقرأ خطك.** اكتب حرفًا عربيًا بإصبعك على ورقة مسطّرة كورق كراسات الخط، فتقرؤه شبكة صغيرة داخل المتصفح وتريك أول ثلاثة اختيارات وثقتها. وفي وضع التدريب تطلب منك حرفًا وتقول لك إن كان ما كتبته هو أو من عائلته.

A practice book that reads your handwriting. Write one isolated Arabic letter on a ruled sheet and a 142,780-parameter CNN reads it in the browser, with calibrated confidence for its first three choices. Nothing is sent anywhere. Predictions are suggestions for practice; do not use them to grade learners.

![The practice sheet on a desk screen, with the letter baa read at 97%](docs/images/desk.webp)

<p align="center"><img src="docs/images/phone.webp" width="300" alt="The same sheet on a phone"></p>

The page is set in Aref Ruqaa and Amiri, served from the site, and its photographs are of the tools the letters were written with for centuries: a knife trimming a reed pen, a pen from Roman Egypt and an Islamic stone inkwell. Below the sheet, the 28 letters are coloured by how often the network was right on the held-out scans; choose one to see what it was mistaken for.

![The 28 letters, coloured by test accuracy, with dhal selected](docs/images/letters.webp)

[Model performance](#results) · [Training log](docs/history.json) · [Data provenance](docs/DATA.md) · [Security](SECURITY.md)

## Results

The selected **142,780 parameter** CNN was evaluated on **3,360 held-out scans**. All methods used the same fitting subset.

![Letters read correctly at the first try. Share of held-out scans.](docs/diagrams/results.webp)

| Method | Top-1 | Top-3 |
|---|---:|---:|
| Logistic regression | 79.26% | — |
| k nearest neighbours | 83.27% | — |
| PCA and RBF support vector machine | 87.53% | — |
| Basira CNN | **98.10%** | **99.85%** |

The 95% block bootstrap interval for top-1 was 97.26% to 98.81%. The paper that introduced the data reports 94.9% on the same test set. Expected calibration error changed from 6.24% to 0.58%. Under the stronger synthetic distortion setting, top-1 fell to 94.05%. The augmented test is a stress check on the same images.

Training without tilt, size and position changes reached 97.23%, and only 86.93% under strong distortion. The [evaluation](docs/evaluation.md) compares the two runs.

The top-three column measures how often the right letter appears among three choices. Confidence is calibrated using a temperature fitted on validation examples. Inspect the [complete metrics](docs/results.json) or the [28 × 28 confusion counts](docs/letters.json). Each row is one true character in Arabic alphabet order and each column is a predicted character. Drawings from a phone can look quite different from the scanned samples.

## From ink to a prediction

1. Find the ink bounds, center the crop in a square, resample with bilinear interpolation and place a 20 × 20 image inside a 32 × 32 field.
2. Run five convolutional layers with batch normalization and ReLU, three max-pooling stages, global averaging and a 28-class head. Training adds geometric and stroke variation without mirroring.
3. Fold normalization parameters into the convolutions and export float arrays for the browser. Tests compare the released JavaScript scores to PyTorch on the same inputs.
4. Show a confidence warning below 60% and compare dot patterns during practice. A confident prediction can still be wrong.

## How it works

![How it works. Drawing: One isolated letter on a ruled sheet. Clean-up: Centred and scaled like the scans it learned from. CNN: 142,780 parameters, in the browser. Calibration: Confidence that means what it says. Three choices: The first is right 98.10% of the time, one of three 99.85%.](docs/diagrams/how-it-works.webp)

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
python scripts/train.py --name model
python scripts/train.py --strength 0 --name no-augmentation
python scripts/evaluate.py --runs model no-augmentation --baselines
python scripts/letter_report.py --run model
python scripts/publish.py --run model
cp runs/model/history.json docs/history.json
python -m pytest -q
```

The release used seed 7, AdamW, a one-cycle learning rate schedule and label smoothing of 0.05. The split uses the original test partition and holds back contiguous training samples for model selection. Writer identities are unavailable in the CSV. See the [split and calibration notes](docs/DATA.md).

## Credits

Mustafa ElSherif · [MIT code license](LICENSE). Photographs and typefaces are credited in [CREDITS.md](CREDITS.md). Data by Ahmed El-Sawy, Mohamed Loey and Hazem EL-Bakry. The original handwriting images are not bundled.
