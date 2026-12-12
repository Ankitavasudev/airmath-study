"""Classifiers compared in the study.

    M0  one-nearest-neighbour (what AirMath ships today)
    M1  k-nearest-neighbour, distance weighted (k = 5)
    M2  multinomial logistic regression
    M3  one-nearest-neighbour with test-time augmentation (rotations averaged)

Every model exposes `predict_proba` so calibration and abstention can be
measured on the same scale.
"""

from __future__ import annotations

import numpy as np
from scipy import ndimage
from sklearn.linear_model import LogisticRegression

SHAPE = (28, 28)
CHUNK = 512


def _sq_dists(queries: np.ndarray, reference: np.ndarray) -> np.ndarray:
    q2 = np.einsum("ij,ij->i", queries, queries)[:, None]
    r2 = np.einsum("ij,ij->i", reference, reference)[None, :]
    out = np.empty((queries.shape[0], reference.shape[0]), dtype=np.float32)
    for start in range(0, queries.shape[0], CHUNK):
        stop = min(start + CHUNK, queries.shape[0])
        block = q2[start:stop] + r2 - 2.0 * (queries[start:stop] @ reference.T)
        out[start:stop] = block
    np.maximum(out, 0.0, out=out)
    return out


def _softmax(scores: np.ndarray) -> np.ndarray:
    scores = scores - scores.max(axis=1, keepdims=True)
    exp = np.exp(scores)
    return exp / exp.sum(axis=1, keepdims=True)


def _per_class_min(dists: np.ndarray, labels: np.ndarray, n_classes: int = 10) -> np.ndarray:
    mins = np.empty((dists.shape[0], n_classes), dtype=np.float32)
    for digit in range(n_classes):
        mins[:, digit] = dists[:, labels == digit].min(axis=1)
    return mins


class NearestNeighbour:
    """1-NN with a temperature so its distances become a distribution."""

    def __init__(self, temperature: float = 1.0):
        self.temperature = temperature

    def fit(self, X: np.ndarray, y: np.ndarray) -> "NearestNeighbour":
        self.X = X.astype(np.float32)
        self.y = y.astype(np.int64)
        return self

    def class_distances(self, X: np.ndarray) -> np.ndarray:
        """Per-class nearest distance, streamed so a 10k x 12k run stays small."""
        X = X.astype(np.float32)
        out = np.empty((X.shape[0], 10), dtype=np.float32)
        for start in range(0, X.shape[0], CHUNK):
            stop = min(start + CHUNK, X.shape[0])
            out[start:stop] = _per_class_min(_sq_dists(X[start:stop], self.X), self.y)
        return out

    def predict_proba(self, X: np.ndarray) -> np.ndarray:
        return _softmax(-self.class_distances(X) / max(self.temperature, 1e-6))

    def predict(self, X: np.ndarray) -> np.ndarray:
        return self.class_distances(X).argmin(axis=1)

    def calibrate(self, X: np.ndarray, y: np.ndarray) -> float:
        """Pick the temperature that minimises validation NLL."""
        dists = self.class_distances(X)
        best_t, best_nll = 1.0, np.inf
        for temperature in np.logspace(-2, 2, 40):
            probs = _softmax(-dists / temperature)
            nll = -np.log(np.clip(probs[np.arange(len(y)), y], 1e-12, None)).mean()
            if nll < best_nll:
                best_t, best_nll = float(temperature), nll
        self.temperature = best_t
        return best_t


class KNearestNeighbour:
    def __init__(self, k: int = 5):
        self.k = k

    def fit(self, X: np.ndarray, y: np.ndarray) -> "KNearestNeighbour":
        self.X = X.astype(np.float32)
        self.y = y.astype(np.int64)
        return self

    def predict_proba(self, X: np.ndarray) -> np.ndarray:
        dists = _sq_dists(X.astype(np.float32), self.X)
        idx = np.argpartition(dists, self.k - 1, axis=1)[:, : self.k]
        chosen = np.take_along_axis(dists, idx, axis=1)
        weights = 1.0 / (np.sqrt(chosen) + 1e-3)
        labels = self.y[idx]
        probs = np.zeros((X.shape[0], 10), dtype=np.float32)
        for i in range(X.shape[0]):
            np.add.at(probs[i], labels[i], weights[i])
        return probs / probs.sum(axis=1, keepdims=True)

    def predict(self, X: np.ndarray) -> np.ndarray:
        return self.predict_proba(X).argmax(axis=1)


class Logistic:
    def __init__(self, max_iter: int = 2000):
        self.model = LogisticRegression(max_iter=max_iter)

    def fit(self, X: np.ndarray, y: np.ndarray) -> "Logistic":
        self.model.fit(X, y)
        return self

    def predict_proba(self, X: np.ndarray) -> np.ndarray:
        return self.model.predict_proba(X)

    def predict(self, X: np.ndarray) -> np.ndarray:
        return self.model.predict(X)


def _rotate_batch(images: np.ndarray, angle: float) -> np.ndarray:
    a = np.deg2rad(angle)
    rot = np.array([[np.cos(a), -np.sin(a)], [np.sin(a), np.cos(a)]], dtype=np.float64)
    center = (np.array(SHAPE, dtype=np.float64) - 1.0) / 2.0
    offset = center - rot @ center
    out = np.empty_like(images, dtype=np.float32)
    for i, row in enumerate(images):
        out[i] = ndimage.affine_transform(
            row.reshape(SHAPE), rot, offset=offset, order=1, mode="constant", cval=0.0
        ).reshape(-1)
    return out


class TestTimeAugmentation:
    """Average a base model's probabilities over small rotations."""

    def __init__(self, base: NearestNeighbour, angles: tuple[float, ...] = (-8.0, 0.0, 8.0)):
        self.base = base
        self.angles = angles

    def fit(self, X: np.ndarray, y: np.ndarray) -> "TestTimeAugmentation":
        self.base.fit(X, y)
        return self

    def predict_proba(self, X: np.ndarray) -> np.ndarray:
        total = None
        for angle in self.angles:
            rotated = X if angle == 0.0 else _rotate_batch(X, angle)
            probs = self.base.predict_proba(rotated)
            total = probs if total is None else total + probs
        return total / len(self.angles)

    def predict(self, X: np.ndarray) -> np.ndarray:
        return self.predict_proba(X).argmax(axis=1)
