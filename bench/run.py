"""Run the study.

    python -m bench.run                  # the paper sweep (a few minutes)
    python -m bench.run --full           # add the full 10k x 12k headline number

Writes tidy CSVs to results/ that report/make_figures.py turns into figures.
"""

from __future__ import annotations

import argparse
import csv
import json
import time
from pathlib import Path

import numpy as np
from sklearn.metrics import confusion_matrix

from . import data, metrics, models, perturb, preprocess

ROOT = Path(__file__).resolve().parent.parent


def stratified_split(
    images: np.ndarray, labels: np.ndarray, fraction: float, seed: int
) -> tuple[tuple[np.ndarray, np.ndarray], tuple[np.ndarray, np.ndarray]]:
    rng = np.random.default_rng(seed)
    train_idx, val_idx = [], []
    for digit in range(10):
        idx = np.flatnonzero(labels == digit)
        rng.shuffle(idx)
        cut = int(round(len(idx) * fraction))
        train_idx.append(idx[:cut])
        val_idx.append(idx[cut:])
    train = np.concatenate(train_idx)
    val = np.concatenate(val_idx)
    rng.shuffle(train)
    rng.shuffle(val)
    return (images[train], labels[train]), (images[val], labels[val])


def evaluate(model, X: np.ndarray, y: np.ndarray) -> dict:
    start = time.perf_counter()
    probs = model.predict_proba(X)
    elapsed = time.perf_counter() - start
    return {
        "accuracy": metrics.accuracy(probs, y),
        "macro_f1": metrics.macro_f1(probs, y),
        "ece": metrics.ece(probs, y),
        "aurc": metrics.aurc(probs, y),
        "coverage_at_2pct": metrics.coverage_at_risk(probs, y, 0.02),
        "latency_ms": 1000.0 * elapsed / max(len(y), 1),
        "_probs": probs,
    }


def build_nn(X_ref: np.ndarray, y_ref: np.ndarray, X_val: np.ndarray, y_val: np.ndarray) -> models.NearestNeighbour:
    nn = models.NearestNeighbour().fit(X_ref, y_ref)
    nn.calibrate(X_val, y_val)
    return nn


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--per-class-test", type=int, default=200)
    parser.add_argument("--seeds", type=int, default=2)
    parser.add_argument("--levels", default="0,1,2,3,4,5")
    parser.add_argument("--out", default=str(ROOT / "results"))
    parser.add_argument("--full", action="store_true", help="also run the full 10k x 12k headline")
    args = parser.parse_args()

    out_dir = Path(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)
    levels = [perturb.LEVELS[int(i)] for i in args.levels.split(",")]

    ref_images, ref_labels = data.load_reference()
    test_images, test_labels = data.load_test(per_class=args.per_class_test, seed=0)
    (train_img, train_lab), (val_img, val_lab) = stratified_split(
        ref_images, ref_labels, fraction=0.9, seed=7
    )
    print(f"reference train={len(train_img)} val={len(val_img)}  test={len(test_images)}")

    print("preprocessing reference set once ...")
    ref = preprocess.pipeline_batch(train_img)
    val = preprocess.pipeline_batch(val_img)

    conditions = ["P0", "P1", "P2", "P3"]
    rows: list[dict] = []
    confusion_store: dict[str, np.ndarray] = {}

    for level in levels:
        seeds = 1 if level.index == 0 else args.seeds
        for seed in range(seeds):
            tag = f"L{level.index}s{seed}"
            print(f"[{tag}] perturbing {len(test_images)} test glyphs ...")
            distorted = perturb.perturb_batch(test_images, level, seed=1000 * seed + 17)
            test = preprocess.pipeline_batch(distorted)
            for condition in conditions:
                nn = build_nn(ref[condition], train_lab, val[condition], val_lab)
                result = evaluate(nn, test[condition], test_labels)
                probs = result.pop("_probs")
                rows.append(
                    {
                        "level": level.index,
                        "seed": seed,
                        "condition": condition,
                        "model": "1-NN",
                        **result,
                    }
                )
                print(
                    f"  {condition} acc={result['accuracy']:.4f} "
                    f"ece={result['ece']:.4f} aurc={result['aurc']:.4f}"
                )
                if level.index == 5:
                    confusion_store[f"{condition}_L5"] = confusion_matrix(
                        test_labels, probs.argmax(axis=1), labels=range(10)
                    )

            # Model comparison at the hardest distortion only.
            if level.index == 5 and seed == 0:
                for condition in conditions:
                    base = models.NearestNeighbour().fit(ref[condition], train_lab)
                    base.calibrate(val[condition], val_lab)
                    candidates = {
                        "k-NN(k=5)": models.KNearestNeighbour(k=5).fit(ref[condition], train_lab),
                        "LogReg": models.Logistic().fit(ref[condition], train_lab),
                        "1-NN+TTA": models.TestTimeAugmentation(
                            models.NearestNeighbour(temperature=base.temperature)
                        ).fit(ref[condition], train_lab),
                    }
                    for name, model in candidates.items():
                        result = evaluate(model, test[condition], test_labels)
                        result.pop("_probs")
                        rows.append(
                            {
                                "level": level.index,
                                "seed": seed,
                                "condition": condition,
                                "model": name,
                                **result,
                            }
                        )
                        print(
                            f"  {condition} {name} acc={result['accuracy']:.4f} "
                            f"ece={result['ece']:.4f}"
                        )

    with (out_dir / "sweep.csv").open("w", newline="", encoding="utf-8") as fh:
        writer = csv.DictWriter(fh, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)
    np.savez_compressed(out_dir / "confusion_l5.npz", **confusion_store)
    print(f"wrote {out_dir / 'sweep.csv'} ({len(rows)} rows)")

    if args.full:
        print("headline: full 10k test x 12k reference, clean, P0 / 1-NN ...")
        full_images, full_labels = data.load_test()
        nn = models.NearestNeighbour().fit(ref["P0"], train_lab)
        nn.calibrate(val["P0"], val_lab)
        result = evaluate(nn, preprocess.pipeline_batch(full_images)["P0"], full_labels)
        result.pop("_probs")
        (out_dir / "headline.json").write_text(json.dumps(result, indent=2), encoding="utf-8")
        print(f"  {result}")

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
