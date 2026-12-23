# Evaluation

Raw numbers: [`results.json`](results.json).

## Data

The [Arabic Handwritten Characters Dataset](https://github.com/mloey/Arabic-Handwritten-Characters-Dataset) holds 16,800 letters by 60 people. Its authors state that the people in the test set (3,360 images) do not appear in the training set (13,440 images).

The files do not name the writers. Each person's samples sit next to each other, so validation takes the last 15% of every letter instead of a random share. One person may still fall on both sides of that cut. Intervals resample runs of 56 test images, which cover the alphabet twice in order.

## Accuracy, test set

| Model | Accuracy | 95% interval |
|---|---|---|
| Logistic regression | 79.2% | 76.6 to 81.7 |
| Nearest neighbours | 83.3% | 81.2 to 85.3 |
| Support vector machine | 87.5% | 85.5 to 89.3 |
| Network without tilt, size or shift changes in training | 97.2% | 96.4 to 98.0 |
| **Basira** | **98.1%** | 97.3 to 98.8 |

The paper that introduced the data (El-Sawy, Loey and El-Bakry, 2017) reports 94.9% on the same test set.

Varying tilt, size and position during training adds 0.9 points (interval 0.4 to 1.3). The gain is larger on harder writing: when the test letters are distorted strongly, accuracy is 94.1% with it and 86.9% without it. Both networks saw changes in pen width.

## Mistakes

The most common are ظ read as ط, and ذ read as ز, six times each. Of all mistakes, 41% are between letters that differ only by dots. The right letter is among the first three guesses 99.9% of the time.

## Confidence

A stated confidence should match how often the model is right. The average gap was 6.2 points before calibration and 0.6 after it, using one number fitted on validation. The page says "maybe" below 60% confidence. That happens for 1.6% of the test letters, and the rest are read correctly 98.7% of the time.

## Limits

- One training run per setting. The spread between runs is unknown.
- Writers were 19 to 40 years old. **Children's writing was not measured**, although the practice mode may interest them.
- Isolated letters only. Joined letters, words and forms such as آ and ة are not supported.
- Drawing with a mouse or finger differs from scanned pen writing. Three drawn letters were read correctly in a browser check, one of them with low confidence. That is a smoke test, not a measurement.
