"""Metrics: accuracy, calibration and selective prediction.

Accuracy alone hides the failure that matters for a tool people type into.
The interesting question is *does the recogniser know when it is unsure*, so we
also measure expected calibration error (ECE) and the risk-coverage curve.
"""

from __future__ import annotations

import numpy as np
from sklearn.metrics import f1_score


def accuracy(probs: np.ndarray, y: np.ndarray) -> float:
    return float((probs.argmax(axis=1) == y).mean())


def macro_f1(probs: np.ndarray, y: np.ndarray) -> float:
    return float(f1_score(y, probs.argmax(axis=1), average="macro"))


def ece(probs: np.ndarray, y: np.ndarray, bins: int = 15) -> float:
    """Expected calibration error with equal-width confidence bins."""
    confidence = probs.max(axis=1)
    predicted = probs.argmax(axis=1)
    correct = (predicted == y).astype(np.float64)
    edges = np.linspace(0.0, 1.0, bins + 1)
    total = 0.0
    for lo, hi in zip(edges[:-1], edges[1:]):
        mask = (confidence > lo) & (confidence <= hi)
        if not mask.any():
            continue
        gap = abs(correct[mask].mean() - confidence[mask].mean())
        total += mask.mean() * gap
    return float(total)


def risk_coverage(probs: np.ndarray, y: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Coverage and risk when the most confident fraction is accepted."""
    confidence = probs.max(axis=1)
    predicted = probs.argmax(axis=1)
    errors = (predicted != y).astype(np.float64)
    order = np.argsort(-confidence, kind="stable")
    errors = errors[order]
    steps = np.arange(1, len(errors) + 1)
    return steps / len(errors), np.cumsum(errors) / steps


def aurc(probs: np.ndarray, y: np.ndarray) -> float:
    """Area under the risk-coverage curve. Lower is better."""
    coverage, risk = risk_coverage(probs, y)
    return float(np.trapezoid(risk, coverage))


def coverage_at_risk(probs: np.ndarray, y: np.ndarray, target: float = 0.02) -> float:
    """Largest coverage whose risk stays under `target`."""
    coverage, risk = risk_coverage(probs, y)
    ok = np.flatnonzero(risk <= target)
    return float(coverage[ok[-1]]) if len(ok) else 0.0


def reliability_curve(probs: np.ndarray, y: np.ndarray, bins: int = 15):
    confidence = probs.max(axis=1)
    correct = (probs.argmax(axis=1) == y).astype(np.float64)
    edges = np.linspace(0.0, 1.0, bins + 1)
    xs, ys, sizes = [], [], []
    for lo, hi in zip(edges[:-1], edges[1:]):
        mask = (confidence > lo) & (confidence <= hi)
        if not mask.any():
            continue
        xs.append(float(confidence[mask].mean()))
        ys.append(float(correct[mask].mean()))
        sizes.append(int(mask.sum()))
    return np.array(xs), np.array(ys), np.array(sizes)
