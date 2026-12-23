# Data and evaluation boundaries

The [Arabic Handwritten Characters Dataset](https://github.com/mloey/Arabic-Handwritten-Characters-Dataset/tree/13dd6509a70442d5cb81a687c4dbb28d5de78882) is credited to Ahmed El-Sawy, Mohamed Loey and Hazem EL-Bakry, *Arabic Handwritten Characters Recognition using Convolutional Neural Network*, WSEAS, 2017. The upstream description reports 60 participants and disjoint training and test writers.

The preparation script checks the pinned CSV archive digest. It converts column-major scans to row-major images and maps labels to 0–27. The original scans are excluded from this repository. The MIT license covers the project code. Check the upstream terms independently before reusing data or weights commercially.

## Split and calibration

- The supplied 13,440 training examples contain 480 samples of each letter. Keep the last 72 per class for validation in contiguous groups of eight. This leaves 11,424 fitting and 2,016 validation samples.
- Use validation accuracy to pick the epoch. Fit a single positive temperature to validation logits and apply it before softmax. Scaling changes confidence without changing the class order.
- Evaluate the frozen checkpoint on the supplied 3,360 test examples. The CSV has no explicit writer IDs. Reported intervals resample 60 consecutive blocks of 56 examples. They do not establish subject-level coverage.
- Test accuracy concerns scanned, isolated letters. Touchscreen strokes, connected script and unfamiliar writing styles may behave differently. A high score does not certify legibility.
