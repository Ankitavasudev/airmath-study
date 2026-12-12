"""Turn results/ into the figures the report embeds.

    python -m bench.plots
"""

from __future__ import annotations

import csv
import json
from collections import defaultdict
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from . import data, perturb

ROOT = Path(__file__).resolve().parent.parent
RESULTS = ROOT / "results"
FIGURES = ROOT / "report" / "figures"

COLORS = {
    "P0": "#4C6EF5",
    "P1": "#12B886",
    "P2": "#F59F00",
    "P3": "#E8590C",
    "LogReg": "#7048E8",
}
LABELS = {
    "P0": "P0 base (today)",
    "P1": "P1 + deskew",
    "P2": "P2 + stroke norm",
    "P3": "P3 + denoise",
}
CONDITIONS = ("P0", "P1", "P2", "P3")


def _style() -> None:
    plt.rcParams.update(
        {
            "figure.dpi": 150,
            "savefig.dpi": 150,
            "font.size": 9,
            "axes.spines.top": False,
            "axes.spines.right": False,
            "axes.grid": True,
            "grid.alpha": 0.25,
            "grid.linewidth": 0.6,
            "axes.titlesize": 10,
            "axes.labelsize": 9,
            "legend.frameon": False,
        }
    )


def load_sweep() -> list[dict]:
    with (RESULTS / "sweep.csv").open(encoding="utf-8") as fh:
        rows = list(csv.DictReader(fh))
    for row in rows:
        for key in ("level", "seed"):
            row[key] = int(row[key])
        for key in ("accuracy", "macro_f1", "ece", "aurc", "coverage_at_2pct", "latency_ms"):
            row[key] = float(row[key])
    return rows


def figure_perturbation() -> None:
    images, labels = data.load_test(per_class=200, seed=0)
    idx = int(np.flatnonzero(labels == 3)[0])
    glyph = images[idx]
    fig, axes = plt.subplots(1, len(perturb.LEVELS), figsize=(7.2, 1.6))
    for ax, level in zip(axes, perturb.LEVELS):
        ax.imshow(perturb.perturb(glyph, level, seed=17).reshape(28, 28), cmap="gray_r", vmin=0, vmax=1)
        ax.set_title(f"L{level.index}", fontsize=9)
        ax.set_xticks([])
        ax.set_yticks([])
        ax.grid(False)
        for spine in ax.spines.values():
            spine.set_visible(False)
    fig.suptitle("The same clean glyph pushed through the six distortion levels", fontsize=10)
    fig.tight_layout()
    fig.savefig(FIGURES / "fig_perturbation.png", bbox_inches="tight")
    plt.close(fig)


def _series(rows: list[dict], condition: str, metric: str) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    per_level = defaultdict(list)
    for row in rows:
        if row["condition"] == condition and row["model"] == "1-NN":
            per_level[row["level"]].append(row[metric])
    levels = np.array(sorted(per_level))
    mean = np.array([np.mean(per_level[level]) for level in levels])
    std = np.array([np.std(per_level[level]) for level in levels])
    return levels, mean, std


def figure_accuracy_ece(rows: list[dict]) -> None:
    fig, (left, right) = plt.subplots(1, 2, figsize=(7.4, 2.9))
    for condition in CONDITIONS:
        levels, mean, std = _series(rows, condition, "accuracy")
        left.plot(levels, mean * 100, marker="o", ms=3.5, color=COLORS[condition], label=LABELS[condition])
        left.fill_between(levels, (mean - std) * 100, (mean + std) * 100, color=COLORS[condition], alpha=0.15)
        levels, mean, std = _series(rows, condition, "ece")
        right.plot(levels, mean, marker="o", ms=3.5, color=COLORS[condition], label=LABELS[condition])
    left.set_xlabel("distortion level")
    left.set_ylabel("accuracy (%)")
    left.set_title("Recognition accuracy")
    left.legend(fontsize=7.5, loc="lower left")
    right.set_xlabel("distortion level")
    right.set_ylabel("expected calibration error")
    right.set_title("Confidence calibration")
    fig.tight_layout()
    fig.savefig(FIGURES / "fig_accuracy_ece.png", bbox_inches="tight")
    plt.close(fig)


def figure_ablation(rows: list[dict]) -> None:
    fig, (left, right) = plt.subplots(1, 2, figsize=(7.4, 2.7))
    width = 0.6
    for ax, metric, title, scale in (
        (left, "accuracy", "Accuracy at L5 (%)", 100.0),
        (right, "ece", "ECE at L5 (lower is better)", 1.0),
    ):
        means, errs = [], []
        for condition in CONDITIONS:
            values = [r[metric] for r in rows if r["level"] == 5 and r["condition"] == condition and r["model"] == "1-NN"]
            means.append(np.mean(values) * scale)
            errs.append(np.std(values) * scale)
        ax.bar(range(4), means, yerr=errs, width=width, color=[COLORS[c] for c in CONDITIONS], capsize=3)
        ax.set_xticks(range(4))
        ax.set_xticklabels(["P0", "P1", "P2", "P3"])
        ax.set_title(title)
    fig.tight_layout()
    fig.savefig(FIGURES / "fig_ablation.png", bbox_inches="tight")
    plt.close(fig)


def figure_components() -> None:
    payload = json.loads((RESULTS / "components.json").read_text(encoding="utf-8"))
    variants = payload["variants"]
    names = list(variants)
    accuracy = [variants[name]["accuracy"] * 100 for name in names]
    ece = [variants[name]["ece"] for name in names]
    y = np.arange(len(names))

    fig, (left, right) = plt.subplots(1, 2, figsize=(7.4, 2.9), sharey=True)
    left.barh(y, accuracy, color=COLORS["P0"], height=0.6)
    left.set_yticks(y, names)
    left.set_xlim(50, 90)
    left.set_title("Accuracy at L5 (%)")
    right.barh(y, ece, color=COLORS["P2"], height=0.6)
    right.set_yticks(y, names)
    right.set_title("ECE at L5")
    left.invert_yaxis()
    fig.suptitle("One component switched off at the hardest level", fontsize=10)
    fig.tight_layout()
    fig.savefig(FIGURES / "fig_components.png", bbox_inches="tight")
    plt.close(fig)


def figure_models(rows: list[dict]) -> None:
    models = ("1-NN", "k-NN(k=5)", "LogReg", "1-NN+TTA")
    fig, (left, right) = plt.subplots(1, 2, figsize=(7.4, 2.7))
    x = np.arange(len(models))
    acc = [np.mean([r["accuracy"] for r in rows if r["level"] == 5 and r["condition"] == "P1" and r["model"] == m]) * 100 for m in models]
    ece = [np.mean([r["ece"] for r in rows if r["level"] == 5 and r["condition"] == "P1" and r["model"] == m]) for m in models]
    colors = ["#4C6EF5", "#12B886", "#7048E8", "#F59F00"]
    left.bar(x, acc, color=colors, width=0.6)
    left.set_xticks(x)
    left.set_xticklabels(models, rotation=15)
    left.set_title("Accuracy at L5, P1 (%)")
    right.bar(x, ece, color=colors, width=0.6)
    right.set_xticks(x)
    right.set_xticklabels(models, rotation=15)
    right.set_title("ECE at L5, P1")
    fig.tight_layout()
    fig.savefig(FIGURES / "fig_models.png", bbox_inches="tight")
    plt.close(fig)


def figure_risk_coverage() -> None:
    curves = np.load(RESULTS / "curves_l5.npz")
    fig, ax = plt.subplots(figsize=(4.4, 3.2))
    for key, color, label in (
        ("P0", COLORS["P0"], "P0 1-NN"),
        ("P1", COLORS["P1"], "P1 1-NN"),
        ("P2", COLORS["P2"], "P2 1-NN"),
        ("P3", COLORS["P3"], "P3 1-NN"),
        ("LogReg", COLORS["LogReg"], "P1 logistic"),
    ):
        ax.plot(curves[f"rc_cov_{key}"], curves[f"rc_risk_{key}"], color=color, label=label)
    ax.set_xlabel("coverage (fraction accepted)")
    ax.set_ylabel("risk (error rate on accepted)")
    ax.set_title("Risk-coverage at L5")
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 0.6)
    ax.legend(fontsize=7.5)
    fig.tight_layout()
    fig.savefig(FIGURES / "fig_risk_coverage.png", bbox_inches="tight")
    plt.close(fig)


def figure_reliability() -> None:
    curves = np.load(RESULTS / "curves_l5.npz")
    fig, ax = plt.subplots(figsize=(4.4, 3.2))
    for key, color, label in (
        ("P0", COLORS["P0"], "P0 1-NN"),
        ("P1", COLORS["P1"], "P1 1-NN"),
        ("LogReg", COLORS["LogReg"], "P1 logistic"),
    ):
        ax.plot(curves[f"rel_x_{key}"], curves[f"rel_y_{key}"], marker="o", ms=3, color=color, label=label)
    ax.plot([0, 1], [0, 1], "k--", lw=0.8, label="perfect")
    ax.set_xlabel("predicted confidence")
    ax.set_ylabel("empirical accuracy")
    ax.set_title("Reliability at L5")
    ax.legend(fontsize=7.5)
    fig.tight_layout()
    fig.savefig(FIGURES / "fig_reliability.png", bbox_inches="tight")
    plt.close(fig)


def figure_confusion() -> None:
    blob = np.load(RESULTS / "confusion_l5.npz")
    fig, axes = plt.subplots(1, 2, figsize=(7.2, 3.2))
    for ax, key, title in ((axes[0], "P0_L5", "P0 base"), (axes[1], "P3_L5", "P3 full")):
        matrix = blob[key].astype(float)
        matrix /= matrix.sum(axis=1, keepdims=True)
        image = ax.imshow(matrix, cmap="magma_r", vmin=0, vmax=1)
        ax.set_xticks(range(10))
        ax.set_yticks(range(10))
        ax.set_xlabel("predicted")
        ax.set_ylabel("true")
        ax.set_title(title)
        ax.grid(False)
    fig.colorbar(image, ax=axes, fraction=0.04)
    fig.suptitle("Confusion at L5 (row-normalised)", fontsize=10)
    fig.savefig(FIGURES / "fig_confusion.png", bbox_inches="tight")
    plt.close(fig)


def main() -> int:
    _style()
    FIGURES.mkdir(parents=True, exist_ok=True)
    rows = load_sweep()
    figure_perturbation()
    figure_accuracy_ece(rows)
    figure_ablation(rows)
    if (RESULTS / "components.json").exists():
        figure_components()
    figure_models(rows)
    if (RESULTS / "curves_l5.npz").exists():
        figure_risk_coverage()
        figure_reliability()
    if (RESULTS / "confusion_l5.npz").exists():
        figure_confusion()
    print(f"figures written to {FIGURES}")
    for path in sorted(FIGURES.glob("*.png")):
        print(f"  {path.name} {path.stat().st_size / 1024:.0f} KiB")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
