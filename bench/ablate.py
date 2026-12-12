"""Which distortion component is responsible?

    python -m bench.ablate

Runs the hardest level six times: once as built, then once with a single
component switched off. The difference between the last five and the first is
the cost of that component, measured on the same glyphs with the same model, so
"the input is distorted" becomes "this part of the distortion does the damage".

Writes results/components.json.
"""

from __future__ import annotations

import dataclasses
import json
from pathlib import Path

import numpy as np

from . import data, metrics, models, perturb, preprocess
from .run import stratified_split

ROOT = Path(__file__).resolve().parent.parent
RESULTS = ROOT / "results"

SEED = 17
PER_CLASS = 200
BASE = perturb.LEVELS[5]

VARIANTS: tuple[tuple[str, perturb.Level], ...] = (
    ("full L5", BASE),
    ("no rotation/shear", dataclasses.replace(BASE, angle=0.0, shear=0.0)),
    ("no scale/shift", dataclasses.replace(BASE, scale=1.0, shift=0.0)),
    ("no elastic warp", dataclasses.replace(BASE, elastic=0.0)),
    ("no stroke change", dataclasses.replace(BASE, thickness=0.0)),
    ("no blur/noise", dataclasses.replace(BASE, blur=0.0, jitter=0.0)),
)


def main() -> int:
    ref_images, ref_labels = data.load_reference()
    (train_img, train_lab), (val_img, val_lab) = stratified_split(
        ref_images, ref_labels, fraction=0.9, seed=7
    )
    test_images, test_labels = data.load_test(per_class=PER_CLASS, seed=0)

    ref = preprocess.pipeline_batch(train_img)["P0"]
    val = preprocess.pipeline_batch(val_img)["P0"]

    nn = models.NearestNeighbour().fit(ref, train_lab)
    nn.calibrate(val, val_lab)

    results: dict[str, dict[str, float]] = {}
    for name, level in VARIANTS:
        distorted = perturb.perturb_batch(test_images, level, seed=SEED)
        queries = np.stack([preprocess.base(glyph).reshape(-1) for glyph in distorted])
        probs = nn.predict_proba(queries)
        results[name] = {
            "accuracy": metrics.accuracy(probs, test_labels),
            "ece": metrics.ece(probs, test_labels),
            "coverage_at_2pct": metrics.coverage_at_risk(probs, test_labels, 0.02),
        }
        row = results[name]
        print(f"  {name:18s} acc={row['accuracy']:.4f} ece={row['ece']:.4f}")

    payload = {
        "seed": SEED,
        "per_class": PER_CLASS,
        "n": int(len(test_labels)),
        "variants": results,
    }
    RESULTS.mkdir(parents=True, exist_ok=True)
    (RESULTS / "components.json").write_text(json.dumps(payload, indent=2), encoding="utf-8")
    print(f"wrote {RESULTS / 'components.json'}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
