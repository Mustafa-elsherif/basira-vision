# Basira · بصيرة

Reads handwritten Arabic letters in the browser, without sending your drawing anywhere.

[![ci](https://github.com/Mustafa-elsherif/basira-vision/actions/workflows/ci.yml/badge.svg)](https://github.com/Mustafa-elsherif/basira-vision/actions/workflows/ci.yml)
[![security](https://github.com/Mustafa-elsherif/basira-vision/actions/workflows/security.yml/badge.svg)](https://github.com/Mustafa-elsherif/basira-vision/actions/workflows/security.yml)
[![licence](https://img.shields.io/badge/licence-MIT-2f5d8a)](LICENSE)

Draw a letter and Basira names it. In practice mode it asks for a letter, and if you write ت in place of ث it tells you to check the dots. The network runs on your device in plain JavaScript, with no library, account or upload.

<img src="docs/page.png" alt="The page reading a drawn letter thaa with 99% confidence" width="420">

## Try it

```bash
git clone https://github.com/Mustafa-elsherif/basira-vision && cd basira-vision
python -m http.server --directory docs 8000     # then open http://localhost:8000
```

Read letters from image files with Python:

```bash
pip install torch --index-url https://download.pytorch.org/whl/cpu
pip install .
basira read letter.png
```

## Results

![Accuracy of each model with intervals](docs/accuracy.png)

Basira reads **98.1%** of 3,360 letters by people it never saw. The paper that introduced the data reports 94.9% on the same test set. Most of the remaining mistakes are between similar shapes, and 41% differ only by dots.

Children's writing, joined letters and finger drawing were not measured. [The evaluation](docs/evaluation.md) has the comparisons, intervals and limits.

## How it works

| Step | File |
|---|---|
| Crop and centre any drawing | [`normalize.py`](src/basira/normalize.py), repeated in [`basira.js`](docs/basira.js) |
| Vary tilt, size, position and pen in training | [`augment.py`](src/basira/augment.py) |
| Small convolutional network | [`model.py`](src/basira/model.py) |
| Make confidence match reality | [`train.py`](src/basira/train.py) |
| Export for the browser | [`export.py`](src/basira/export.py) |

Tests run the JavaScript and Python versions side by side and compare every number. More in the [design notes](docs/architecture.md) and the [model card](docs/model_card.md).

## Privacy and security

Drawings stay in the page's memory. A content policy blocks scripts and connections from any other site. Details are in [SECURITY.md](SECURITY.md).

## بالعربية

ارسم حرفا عربيا فيتعرف عليه بصيرة داخل متصفحك، دون أن يرسل رسمك إلى أي مكان. وفي وضع التدريب يطلب منك حرفا وينبهك إلى النقاط إذا كتبت حرفا يشبهه.

## Licence

The code is MIT. The dataset belongs to its authors and is credited in the [model card](docs/model_card.md).
