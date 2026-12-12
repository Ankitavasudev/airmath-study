"""Unit tests for the pieces the study depends on.

They are deliberately cheap: everything here runs in a second, so the CI job
catches a broken perturbation or metric before a 15-minute sweep does.
"""

from __future__ import annotations

import numpy as np

from bench import metrics, models, perturb, preprocess


def _glyph(seed: int = 0) -> np.ndarray:
    rng = np.random.default_rng(seed)
    img = np.zeros((28, 28), dtype=np.float32)
    img[6:22, 10:14] = 1.0
    img[10:14, 6:22] = 1.0
    img += rng.random((28, 28)).astype(np.float32) * 0.1
    return np.clip(img, 0.0, 1.0).reshape(-1)


def test_level_zero_is_identity():
    glyph = _glyph()
    out = perturb.perturb(glyph, perturb.LEVELS[0], seed=1)
    assert np.allclose(out, glyph)


def test_perturbation_is_deterministic():
    glyph = _glyph()
    a = perturb.perturb(glyph, perturb.LEVELS[3], seed=42)
    b = perturb.perturb(glyph, perturb.LEVELS[3], seed=42)
    assert np.allclose(a, b)


def test_seed_changes_the_output():
    glyph = _glyph()
    a = perturb.perturb(glyph, perturb.LEVELS[3], seed=1)
    b = perturb.perturb(glyph, perturb.LEVELS[3], seed=2)
    assert not np.allclose(a, b)


def test_perturbation_stays_in_range():
    for level in perturb.LEVELS:
        out = perturb.perturb(_glyph(), level, seed=7)
        assert out.min() >= 0.0 and out.max() <= 1.0 + 1e-6


def test_perturbation_is_amplitude_normalised():
    """The matcher sees saturated camera ink, not a faded resample."""
    out = perturb.perturb(_glyph(), perturb.LEVELS[5], seed=3)
    assert abs(float(out.max()) - 1.0) < 1e-6


def test_preprocessing_returns_four_conditions():
    out = preprocess.pipeline(_glyph())
    assert set(out) == {"P0", "P1", "P2", "P3"}
    for value in out.values():
        assert value.shape == (28, 28)


def test_blank_glyph_survives_preprocessing():
    blank = np.zeros(784, dtype=np.float32)
    out = preprocess.pipeline(blank)
    for value in out.values():
        assert value.sum() == 0


def test_metrics_on_perfect_predictions():
    probs = np.eye(10, dtype=np.float32)
    labels = np.arange(10)
    assert metrics.accuracy(probs, labels) == 1.0
    assert metrics.ece(probs, labels) < 1e-9
    assert metrics.aurc(probs, labels) == 0.0
    assert metrics.coverage_at_risk(probs, labels) == 1.0


def test_metrics_punish_random_predictions():
    rng = np.random.default_rng(0)
    probs = rng.dirichlet(np.ones(10), size=200).astype(np.float32)
    labels = rng.integers(0, 10, size=200)
    assert 0.0 < metrics.accuracy(probs, labels) < 0.25
    assert metrics.ece(probs, labels) > 0.1


def test_component_ablation_switches_one_thing_at_a_time():
    from bench import ablate

    fields = ("angle", "shear", "scale", "shift", "elastic", "thickness", "jitter", "blur")
    base = ablate.BASE
    assert ablate.VARIANTS[0][1] is base
    for name, level in ablate.VARIANTS[1:]:
        changed = [field for field in fields if getattr(level, field) != getattr(base, field)]
        assert changed, f"{name} changes nothing"
        assert level.index == base.index


def test_nearest_neighbour_recovers_separated_clusters():
    rng = np.random.default_rng(0)
    rows, labels = [], []
    for digit in range(10):
        centre = np.zeros(784, dtype=np.float32)
        centre[digit * 20 : digit * 20 + 10] = 1.0
        for _ in range(3):
            rows.append(centre + rng.normal(0, 0.01, 784).astype(np.float32))
            labels.append(digit)
    X = np.array(rows, dtype=np.float32)
    y = np.array(labels)
    nn = models.NearestNeighbour(temperature=1.0).fit(X, y)
    assert (nn.predict(X) == y).mean() == 1.0


def test_temperature_returns_a_finite_value():
    rng = np.random.default_rng(1)
    X = rng.random((40, 784)).astype(np.float32)
    y = np.arange(40) % 10
    nn = models.NearestNeighbour().fit(X, y)
    temperature = nn.calibrate(X, y)
    assert 0.0 < temperature < np.inf
