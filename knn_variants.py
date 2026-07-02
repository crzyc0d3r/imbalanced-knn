"""kNN variants for imbalanced classification.

Plain kNN votes by *count* among the k nearest neighbors, so with k=7 a
class that has only 3 training samples can never win the vote no matter
how close it is. Two fixes:

1. **Distance-weighted voting** -- each neighbor's vote is weighted by
   1/distance, so a few very close minority samples can outvote several
   farther majority samples. (In scikit-learn this is
   ``KNeighborsClassifier(weights="distance")`` -- not the default.)

2. **Dynamic k** -- adapt k per test instance:
   a. find the k nearest neighbors as usual;
   b. for every class present among them, look up its *total* number of
      training samples;
   c. shrink k to k' = min(k, smallest such class size);
   d. majority-vote among only the k' nearest neighbors.
   If a minority class shows up in the neighborhood, k shrinks so the
   majority class cannot drown it out; if it doesn't, k stays large and
   the vote stays holistic. This variant isn't found in mainstream
   libraries, so it is implemented from scratch here.
"""

from __future__ import annotations

import numpy as np


def _pairwise_distances(x_test: np.ndarray, x_train: np.ndarray) -> np.ndarray:
    """Euclidean distances, shape (n_test, n_train)."""
    diff = x_test[:, None, :] - x_train[None, :, :]
    return np.sqrt((diff**2).sum(axis=2))


class UniformKNN:
    """Plain count-based kNN (baseline)."""

    def __init__(self, k: int = 7) -> None:
        self.k = k

    def fit(self, x: np.ndarray, y: np.ndarray) -> "UniformKNN":
        self.x_ = np.asarray(x, dtype=float)
        self.y_ = np.asarray(y)
        self.classes_ = np.unique(self.y_)
        return self

    def predict(self, x: np.ndarray) -> np.ndarray:
        dist = _pairwise_distances(np.asarray(x, dtype=float), self.x_)
        idx = np.argsort(dist, axis=1)[:, : self.k]
        preds = []
        for row in idx:
            labels = self.y_[row]
            values, counts = np.unique(labels, return_counts=True)
            preds.append(values[np.argmax(counts)])
        return np.array(preds)


class DistanceWeightedKNN:
    """Votes weighted by inverse distance."""

    def __init__(self, k: int = 7, eps: float = 1e-9) -> None:
        self.k = k
        self.eps = eps

    def fit(self, x: np.ndarray, y: np.ndarray) -> "DistanceWeightedKNN":
        self.x_ = np.asarray(x, dtype=float)
        self.y_ = np.asarray(y)
        self.classes_ = np.unique(self.y_)
        return self

    def predict(self, x: np.ndarray) -> np.ndarray:
        dist = _pairwise_distances(np.asarray(x, dtype=float), self.x_)
        order = np.argsort(dist, axis=1)[:, : self.k]
        preds = []
        for i, row in enumerate(order):
            weights = 1.0 / (dist[i, row] + self.eps)
            labels = self.y_[row]
            scores = {
                cls: weights[labels == cls].sum() for cls in np.unique(labels)
            }
            preds.append(max(scores, key=scores.get))
        return np.array(preds)


class DynamicKKNN:
    """Per-instance adaptive k based on class sizes in the neighborhood."""

    def __init__(self, k: int = 7) -> None:
        self.k = k

    def fit(self, x: np.ndarray, y: np.ndarray) -> "DynamicKKNN":
        self.x_ = np.asarray(x, dtype=float)
        self.y_ = np.asarray(y)
        values, counts = np.unique(self.y_, return_counts=True)
        self.class_sizes_ = dict(zip(values.tolist(), counts.tolist()))
        return self

    def predict(self, x: np.ndarray) -> np.ndarray:
        dist = _pairwise_distances(np.asarray(x, dtype=float), self.x_)
        order = np.argsort(dist, axis=1)[:, : self.k]
        preds = []
        for row in order:
            labels = self.y_[row]  # sorted nearest-first
            present = np.unique(labels)
            # smallest global training count among classes in the hood
            k_prime = min(self.k, min(self.class_sizes_[c] for c in present))
            k_prime = max(k_prime, 1)
            top = labels[:k_prime]
            values, counts = np.unique(top, return_counts=True)
            preds.append(values[np.argmax(counts)])
        return np.array(preds)
