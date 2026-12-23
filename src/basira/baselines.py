"""Classic models on the same normalised pixels, to show what the network adds."""

from __future__ import annotations

import numpy as np
from sklearn.decomposition import PCA
from sklearn.linear_model import LogisticRegression
from sklearn.neighbors import KNeighborsClassifier
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC


def baselines(seed: int = 7) -> dict:
    return {
        "Logistic regression": make_pipeline(
            StandardScaler(), LogisticRegression(C=0.05, max_iter=2000)
        ),
        "k nearest neighbours": make_pipeline(PCA(60, random_state=seed), KNeighborsClassifier(5)),
        "PCA and RBF support vector machine": make_pipeline(
            PCA(60, whiten=True, random_state=seed), SVC(C=10, gamma="scale")
        ),
    }


def flat(images: np.ndarray) -> np.ndarray:
    return images.reshape(len(images), -1)
