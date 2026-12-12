"""Recompute the level-5 curves the report plots.

The sweep in `bench.run` stores scalar metrics.  Risk-coverage and reliability
diagrams need the full probability vectors, so they are regenerated here for
the hardest distortion only - it takes a couple of minutes and keeps the CSV
small.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np

from . import data, metrics, models, perturb, preprocess
from .run import build_nn, stratified_split

ROOT = Path(__file__).resolve().parent.parent
LEVEL = perturb.LEVELS[5]


def main() -> int:
    out = ROOT / "results"
    out.mkdir(exist_ok=True)

    ref_images, ref_labels = data.load_reference()
    test_images, test_labels = data.load_test(per_class=200, seed=0)
    (train_img, train_lab), (val_img, val_lab) = stratified_split(
        ref_images, ref_labels, fraction=0.9, seed=7
    )

    print("preprocessing levels ...")
    ref = preprocess.pipeline_batch(train_img)
    val = preprocess.pipeline_batch(val_img)
    distorted = perturb.perturb_batch(test_images, LEVEL, seed=17)
    test = preprocess.pipeline_batch(distorted)

    store: dict[str, np.ndarray] = {}
    for condition in ("P0", "P1", "P2", "P3"):
        nn = build_nn(ref[condition], train_lab, val[condition], val_lab)
        probs = nn.predict_proba(test[condition])
        coverage, risk = metrics.risk_coverage(probs, test_labels)
        xs, ys, sizes = metrics.reliability_curve(probs, test_labels)
        store[f"rc_cov_{condition}"] = coverage
        store[f"rc_risk_{condition}"] = risk
        store[f"rel_x_{condition}"] = xs
        store[f"rel_y_{condition}"] = ys
        store[f"rel_n_{condition}"] = sizes
        print(f"  {condition}: aurc={metrics.aurc(probs, test_labels):.4f}")

    # Best parametric model at this distortion, for comparison.
    logistic = models.Logistic().fit(ref["P1"], train_lab)
    probs = logistic.predict_proba(test["P1"])
    coverage, risk = metrics.risk_coverage(probs, test_labels)
    store["rc_cov_LogReg"] = coverage
    store["rc_risk_LogReg"] = risk
    xs, ys, sizes = metrics.reliability_curve(probs, test_labels)
    store["rel_x_LogReg"] = xs
    store["rel_y_LogReg"] = ys
    store["rel_n_LogReg"] = sizes
    print(f"  LogReg@P1: aurc={metrics.aurc(probs, test_labels):.4f}")

    np.savez_compressed(out / "curves_l5.npz", **store)
    print(f"wrote {out / 'curves_l5.npz'}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
