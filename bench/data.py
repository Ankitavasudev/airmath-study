"""Datasets for the study.

Two arrays are all we need:

* a **reference** set (the 12k MNIST training subset AirMath ships) used as the
  neighbour pool for the 1-NN / k-NN baselines and as training data for the
  parametric baselines;
* a **test** set (the MNIST 10k split) that is never seen during fitting.

Both are returned as float32 in [0, 1] with shape (n, 784).
"""

from __future__ import annotations

from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
DATA = ROOT / "data"

REFERENCE = DATA / "mnist_reference.npz"
TEST = DATA / "mnist_test.npz"


def _as_unit(images: np.ndarray) -> np.ndarray:
    out = images.astype(np.float32)
    peak = float(out.max()) if out.size else 0.0
    if peak > 1.0:
        out /= 255.0
    return out


def _load(path: Path) -> tuple[np.ndarray, np.ndarray]:
    if not path.exists():
        raise FileNotFoundError(
            f"{path} is missing - run `python scripts/fetch_mnist.py` "
            f"(and copy the AirMath digits.npz to data/mnist_reference.npz)"
        )
    blob = np.load(path)
    return _as_unit(blob["images"]), blob["labels"].astype(np.int64)


def load_reference(per_class: int | None = None, seed: int = 0) -> tuple[np.ndarray, np.ndarray]:
    images, labels = _load(REFERENCE)
    if per_class is None:
        return images, labels
    return stratified(images, labels, per_class, seed)


def load_test(per_class: int | None = None, seed: int = 0) -> tuple[np.ndarray, np.ndarray]:
    images, labels = _load(TEST)
    if per_class is None:
        return images, labels
    return stratified(images, labels, per_class, seed)


def stratified(
    images: np.ndarray, labels: np.ndarray, per_class: int, seed: int
) -> tuple[np.ndarray, np.ndarray]:
    """Balanced subset: `per_class` examples of every digit, deterministic."""
    rng = np.random.default_rng(seed)
    picked: list[np.ndarray] = []
    for digit in range(10):
        idx = np.flatnonzero(labels == digit)
        if len(idx) < per_class:
            raise ValueError(f"digit {digit} has only {len(idx)} examples")
        picked.append(rng.choice(idx, size=per_class, replace=False))
    chosen = np.concatenate(picked)
    rng.shuffle(chosen)
    return images[chosen], labels[chosen]
