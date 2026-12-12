"""Condense results/sweep.csv into the handful of numbers the report quotes.

    python -m bench.summarize

Prints a table and writes results/summary.json, so prose never has to be
hand-copied from a CSV (and cannot drift from it).
"""

from __future__ import annotations

import csv
import json
from collections import defaultdict
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
RESULTS = ROOT / "results"
CONDITIONS = ("P0", "P1", "P2", "P3")


def _mean(values: list[float]) -> float:
    return sum(values) / len(values) if values else float("nan")


def _std(values: list[float]) -> float:
    if len(values) < 2:
        return 0.0
    mean = _mean(values)
    return (sum((v - mean) ** 2 for v in values) / len(values)) ** 0.5


def main() -> int:
    with (RESULTS / "sweep.csv").open(encoding="utf-8") as fh:
        rows = list(csv.DictReader(fh))

    sweep: dict[str, dict[str, dict[str, list[float]]]] = defaultdict(lambda: defaultdict(lambda: defaultdict(list)))
    models_l5: dict[str, dict[str, dict[str, list[float]]]] = defaultdict(lambda: defaultdict(lambda: defaultdict(list)))

    for row in rows:
        level = int(row["level"])
        condition = row["condition"]
        model = row["model"]
        if model == "1-NN":
            for metric in ("accuracy", "ece", "aurc", "coverage_at_2pct"):
                sweep[condition][level][metric].append(float(row[metric]))
        if level == 5:
            for metric in ("accuracy", "ece", "aurc", "coverage_at_2pct"):
                models_l5[condition][model][metric].append(float(row[metric]))

    summary = {
        "by_condition": {},
        "models_at_l5": {
            condition: {
                model: {
                    metric: {"mean": _mean(values), "std": _std(values)}
                    for metric, values in metrics.items()
                }
                for model, metrics in by_model.items()
            }
            for condition, by_model in models_l5.items()
        },
    }
    for condition in CONDITIONS:
        per_level = {}
        for level in sorted(sweep[condition]):
            metrics = sweep[condition][level]
            per_level[level] = {
                metric: {"mean": _mean(values), "std": _std(values)}
                for metric, values in metrics.items()
            }
        summary["by_condition"][condition] = per_level

    headline_path = RESULTS / "headline.json"
    if headline_path.exists():
        summary["headline"] = json.loads(headline_path.read_text(encoding="utf-8"))

    components_path = RESULTS / "components.json"
    if components_path.exists():
        summary["components"] = json.loads(components_path.read_text(encoding="utf-8"))

    confusion_path = RESULTS / "confusion_l5.npz"
    if confusion_path.exists():
        blob = np.load(confusion_path)
        summary["confusions"] = {}
        for key in blob.files:
            matrix = blob[key].astype(float)
            rates = matrix / matrix.sum(axis=1, keepdims=True)
            pairs = sorted(
                ((rates[i, j], i, j) for i in range(10) for j in range(10) if i != j),
                reverse=True,
            )[:3]
            summary["confusions"][key] = [
                {"true": int(i), "pred": int(j), "rate": float(rate)} for rate, i, j in pairs
            ]

    (RESULTS / "summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")

    print("accuracy / ECE / coverage@2% by level (1-NN)")
    header = "cond " + " ".join(f"L{level}".rjust(16) for level in range(6))
    print(header)
    for condition in CONDITIONS:
        cells = []
        for level in range(6):
            stats = summary["by_condition"][condition].get(str(level)) or summary["by_condition"][condition].get(level)
            if not stats:
                cells.append("-".rjust(16))
                continue
            acc = stats["accuracy"]["mean"] * 100
            ece = stats["ece"]["mean"]
            cells.append(f"{acc:5.1f}% {ece:.3f}".rjust(16))
        print(f"{condition:<4} " + " ".join(cells))

    print("\nmodels at L5")
    for condition, models in summary["models_at_l5"].items():
        for name, metrics in models.items():
            print(
                f"  {condition} {name:<10} acc={metrics['accuracy']['mean'] * 100:5.1f}% "
                f"ece={metrics['ece']['mean']:.3f} aurc={metrics['aurc']['mean']:.3f}"
            )

    if "components" in summary:
        comp = summary["components"]["variants"]
        print("\nL5 component ablation (accuracy)")
        for name, row in comp.items():
            print(f"  {name:18s} acc={row['accuracy'] * 100:5.1f}% ece={row['ece']:.3f}")

    if "headline" in summary:
        head = summary["headline"]
        print(f"\nheadline (full 10k x 12k, clean, P0/1-NN): acc={head['accuracy'] * 100:.2f}% ece={head['ece']:.4f}")
    print(f"\nwrote {RESULTS / 'summary.json'}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
