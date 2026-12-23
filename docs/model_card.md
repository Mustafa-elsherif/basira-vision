# Model card

| | |
|---|---|
| Type | Convolutional network, 142,780 parameters |
| Reads | One isolated Arabic letter, 28 classes |
| Trained on | 11,424 images, 30 passes, 8 minutes on two CPU cores |
| Accuracy | 98.1% on unseen writers |

**Meant for:** practising letters, demonstrations and learning how a vision model works.

**Not meant for:** grading pupils, reading documents, or recognising who wrote something.

**Data.** Ahmed El-Sawy, Mohamed Loey and Hazem El-Bakry, *Arabic Handwritten Characters Recognition using Convolutional Neural Network*, WSEAS, 2017. The repository of the dataset states no licence, so the images are downloaded by script and not copied here. Check with the authors before you use the model commercially.

Known weaknesses are in the [evaluation](evaluation.md#limits).
