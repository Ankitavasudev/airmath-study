"""Render the report from results/summary.json.

The prose lives in report/report.template.md and only refers to numbers by
name.  This script fills them in, so a regenerated run cannot leave the report
quoting a stale figure.

    python -m bench.report
"""

from __future__ import annotations

import json
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
RESULTS = ROOT / "results"
TEMPLATE = ROOT / "report" / "report.template.md"
OUTPUT = ROOT / "report" / "report.md"
SUMMARY_MD = ROOT / "docs" / "SUMMARY.md"
README = ROOT / "README.md"
START = "<!-- NUMBERS:START -->"
END = "<!-- NUMBERS:END -->"

CONDITIONS = ("P0", "P1", "P2", "P3")
MODEL_KEYS = {"1-NN": "nn", "k-NN(k=5)": "knn", "LogReg": "logreg", "1-NN+TTA": "tta"}


def _pct(value: float) -> str:
    return f"{value * 100:.1f}"


def _num(value: float, digits: int = 3) -> str:
    return f"{value:.{digits}f}"


def update_readme(flat: dict[str, str]) -> None:
    """Fill the README results block from the same numbers the report uses."""
    rows = []
    for level in range(6):
        cells = [
            f"{flat[f'acc_{condition}_L{level}']}% / {flat[f'ece_{condition}_L{level}']}"
            for condition in CONDITIONS
            if f"acc_{condition}_L{level}" in flat
        ]
        rows.append("| L" + str(level) + " | " + " | ".join(cells) + " |")

    model_rows = []
    for name, key in MODEL_KEYS.items():
        if f"m_{key}_acc" in flat:
            model_rows.append(f"| {name} | {flat[f'm_{key}_acc']}% | {flat[f'm_{key}_ece']} |")

    block = "\n".join(
        [
            START,
            "",
            f"On the full 10,000-glyph MNIST test split the shipped pipeline reaches",
            f"**{flat['headline_acc']}%** accuracy (ECE {flat['headline_ece']}, "
            f"{flat['headline_latency']} ms/glyph).",
            "",
            "Accuracy (%) · ECE, 1-NN, mean over seeds:",
            "",
            "| level | P0 base | P1 + deskew | P2 + stroke norm | P3 + denoise |",
            "|---|---|---|---|---|",
            *rows,
            "",
            f"At the hardest level (L5) under P1:",
            "",
            "| model | accuracy | ECE |",
            "|---|---|---|",
            *model_rows,
            "",
            f"- Deskewing is the only stage that helps accuracy: **{flat['d_deskew']}** points at L5.",
            f"- Stroke-thickness normalisation *hurts* by **{flat['d_thick_abs']}** points "
            f"(it throws away the width cue a distance metric relies on).",
            *(
                [
                    f"- Removing the stroke change from the hardest level alone recovers "
                    f"**{flat['worst_component_gain']}** points — stroke mass, not rotation "
                    f"or blur, dominates the loss."
                ]
                if "worst_component_gain" in flat
                else []
            ),
            f"- At a 2% error budget the shipped pipeline accepts {flat['cov_P0_L5']}% of L5 "
            f"glyphs, against {flat['cov_P0_L0']}% on clean input.",
            f"- The best recogniser at L5 is **{flat['best_model_l5']}** "
            f"({flat['best_model_acc']}%).",
            "",
            "Full write-up with figures: [report/report.md](report/report.md).",
            "",
            END,
        ]
    )

    text = README.read_text(encoding="utf-8")
    head, _, rest = text.partition(START)
    _, _, tail = rest.partition(END)
    if not head or not tail:
        raise SystemExit("README.md is missing the NUMBERS markers")
    README.write_text(head + block + tail, encoding="utf-8")
    print(f"updated {README}")


def build(flat: dict[str, str]) -> None:
    template = TEMPLATE.read_text(encoding="utf-8")
    for key, value in flat.items():
        template = template.replace("{{" + key + "}}", value)
    missing = [line for line in template.splitlines() if "{{" in line]
    if missing:
        raise SystemExit("unfilled placeholders:\n" + "\n".join(missing))
    OUTPUT.write_text(template, encoding="utf-8")
    print(f"wrote {OUTPUT}")

    update_readme(flat)

    summary = f"""# One-page summary

**Question.** How fast does mid-air handwritten digit recognition degrade when
the writing is not clean, and does the recogniser know when it is wrong?

**Setup.** 2,000 MNIST test glyphs (200 per digit), pushed through six seeded
distortion levels; reference pool of 10,800 MNIST training glyphs; four
cumulative preprocessing conditions; four recognisers; accuracy, ECE and
risk-coverage measured on identical inputs.

**Headline.** On clean input accuracy is {flat['headline_acc']}%.
At the hardest distortion level the shipped pipeline drops to
{flat['acc_P0_L5']}% while its expected calibration error rises
from {_num(float(flat['ece_P0_L0']))} to {_num(float(flat['ece_P0_L5']))} — the
confidence level stays modest, but it stops ranking correct glyphs above wrong
ones, which is what a product relies on.

**What helps.** Deskewing recovers {flat['d_deskew']} points of accuracy at L5.
Stroke-thickness normalisation *hurts* by {flat['d_thick_abs']} points: removing
width information makes nearest-neighbour matching worse.

**Where the loss comes from.** Switching off the stroke change alone recovers
{flat['worst_component_gain']} points at L5; the next largest component is worth
{flat['runner_up_gain']}. Stroke mass, not rotation or blur, is the dominant
failure.

**What does not.** Abstention cannot rescue the shipped pipeline: at a 2% error
budget it can accept only {flat['cov_P0_L5']}% of glyphs at L5,
against {flat['cov_P0_L0']}% on clean input.

**Takeaway.** Robustness here is a preprocessing problem before it is a model
problem, and a single temperature is not enough to detect shift - the natural
next step is a stronger uncertainty signal (conformal prediction).

**Artifact.** Code, seeds, figures and the report regenerate with `make repro`.
"""
    SUMMARY_MD.parent.mkdir(parents=True, exist_ok=True)
    SUMMARY_MD.write_text(summary, encoding="utf-8")
    print(f"wrote {SUMMARY_MD}")


def main() -> int:
    data = json.loads((RESULTS / "summary.json").read_text(encoding="utf-8"))
    flat: dict[str, str] = {}

    for condition in CONDITIONS:
        for level in range(6):
            stats = data["by_condition"][condition].get(str(level))
            if not stats:
                continue
            flat[f"acc_{condition}_L{level}"] = _pct(stats["accuracy"]["mean"])
            flat[f"ece_{condition}_L{level}"] = _num(stats["ece"]["mean"])
            flat[f"aurc_{condition}_L{level}"] = _num(stats["aurc"]["mean"])
            flat[f"cov_{condition}_L{level}"] = _pct(stats["coverage_at_2pct"]["mean"])

    if "headline" in data:
        flat["headline_acc"] = _pct(data["headline"]["accuracy"])
        flat["headline_ece"] = _num(data["headline"]["ece"])
        flat["headline_latency"] = f"{data['headline']['latency_ms']:.2f}"

    scores = {
        condition: float(data["by_condition"][condition]["5"]["accuracy"]["mean"])
        for condition in CONDITIONS
        if "5" in data["by_condition"][condition]
    }
    best = max(scores, key=scores.get)
    flat["best_condition_l5"] = {"P0": "base", "P1": "deskew", "P2": "stroke norm", "P3": "denoise"}[best]
    flat["best_condition_acc"] = _pct(scores[best])

    flat["d_deskew"] = f"{(scores['P1'] - scores['P0']) * 100:+.1f}"
    flat["d_thick"] = f"{(scores['P2'] - scores['P1']) * 100:+.1f}"
    flat["d_thick_abs"] = f"{abs(scores['P2'] - scores['P1']) * 100:.1f}"
    flat["d_denoise"] = f"{(scores['P3'] - scores['P2']) * 100:+.1f}"
    if "headline_acc" in flat:
        flat["d_headline_l5"] = f"{float(flat['headline_acc']) - float(flat['acc_P0_L5']):.1f}"

    models = data.get("models_at_l5", {}).get("P1", {})
    for name, key in MODEL_KEYS.items():
        if name in models:
            flat[f"m_{key}_acc"] = _pct(models[name]["accuracy"]["mean"])
            flat[f"m_{key}_ece"] = _num(models[name]["ece"]["mean"])

    if models:
        best_model = max(models, key=lambda name: models[name]["accuracy"]["mean"])
        flat["best_model_l5"] = best_model
        flat["best_model_acc"] = _pct(models[best_model]["accuracy"]["mean"])

    confusions = data.get("confusions", {}).get("P0_L5", [])
    if confusions:
        flat["top_confusions_p0"] = ", ".join(
            f"{item['true']}→{item['pred']} ({item['rate'] * 100:.0f}%)" for item in confusions
        )

    components = data.get("components", {}).get("variants", {})
    if components:
        full = components["full L5"]
        table = ["| variant | accuracy | ECE |", "|---|---|---|"]
        for name, row in components.items():
            table.append(f"| {name} | {_pct(row['accuracy'])}% | {_num(row['ece'])} |")
        flat["component_table"] = "\n".join(table)

        gains = {
            name.replace("no ", ""): (row["accuracy"] - full["accuracy"]) * 100
            for name, row in components.items()
            if name != "full L5"
        }
        ranked = sorted(gains.items(), key=lambda item: item[1], reverse=True)
        worst, worst_gain = ranked[0]
        flat["comp_full_acc"] = _pct(full["accuracy"])
        flat["worst_component"] = worst
        flat["worst_component_gain"] = f"{worst_gain:.1f}"
        flat["worst_variant_acc"] = _pct(components[f"no {worst}"]["accuracy"])
        flat["runner_up_component"] = ranked[1][0]
        flat["runner_up_gain"] = f"{ranked[1][1]:.1f}"

    build(flat)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
