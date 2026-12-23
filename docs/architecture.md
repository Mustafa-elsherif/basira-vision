# Architecture

```mermaid
flowchart LR
    D[Drawing or image] --> N[Crop, square, scale to 20 px, centre in 32 px]
    N --> C1[2 convolutions, 32 channels]
    C1 --> C2[2 convolutions, 64 channels]
    C2 --> C3[1 convolution, 128 channels]
    C3 --> A[Average]
    A --> L[28 scores, divided by the calibration number]
```

The network has 142,780 parameters. In the browser one letter takes about 70 ms in plain JavaScript on the development machine.

**One preparation step, written twice.** Training images, files and drawings all go through the same crop and scale. The JavaScript version repeats the Python one, and tests compare their outputs value by value.

**No library in the browser.** `basira.js` is about 150 lines. A general runtime would be faster but would add megabytes and a third-party script to a page that promises privacy.

**Folded layers.** Batch normalisation is merged into the convolution before it when the model is exported, so the browser runs fewer steps for the same result.

**No mirrored images in training.** Flipping is a common trick in vision, but a mirrored letter is a different shape.
