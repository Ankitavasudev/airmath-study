# airmath-study

**A reproducibility study of mid-air handwritten digit recognition.**

[![CI](https://github.com/Ankitavasudev/airmath-study/actions/workflows/ci.yml/badge.svg)](https://github.com/Ankitavasudev/airmath-study/actions/workflows/ci.yml)

[AirMath](https://github.com/Ankitavasudev/airmath) is a small tool: you write an
equation in the air with your finger and it prints the answer on the webcam
frame. Its README used to quote ~97% on a holdout of the MNIST subset it ships.
That holdout number is real, but it is measured on clean, centred, upright
digits — which is not what a camera sees. On the full 10,000-glyph test split
the same pipeline does worse; the results block below is that measurement.

This repository asks the question the product actually depends on:

> **How fast does recognition fall apart when the writing is not clean, and does
> the recogniser know when it is wrong?**

Everything here is reproducible: seeded perturbations, fixed splits, one command
per figure.

## What the study does

1. **A controlled distortion suite.** Six levels that rotate, shear, rescale,
   translate, thicken/thin, elastically warp and blur a glyph. Each level is a
   fixed table of numbers and each draw uses a seeded RNG, so a figure
   regenerates byte-for-byte.
2. **A preprocessing ablation.** Four cumulative conditions — the pipeline the
   product ships today, then deskew, then stroke-thickness normalisation, then
   denoising — so the result says *which step* helps instead of "preprocessing
   helped".
3. **A distortion-component ablation.** The hardest level is rerun with one
   component switched off at a time (rotation, scale/translation, elastic warp,
   stroke change, blur/noise), so the loss is attributed to a cause rather than
   to "distortion".
4. **Four recognisers.** 1-NN (today's), k-NN, multinomial logistic regression,
   and 1-NN with test-time augmentation.
5. **Calibration and selective prediction.** Accuracy alone hides the failure
   that matters in a tool people type into, so we measure ECE, risk-coverage and
   the coverage you can keep at a 2% error budget.

## Results

<!-- NUMBERS:START -->

On the full 10,000-glyph MNIST test split the shipped pipeline reaches
**95.8%** accuracy (ECE 0.006, 0.49 ms/glyph).

Accuracy (%) · ECE, 1-NN, mean over seeds:

| level | P0 base | P1 + deskew | P2 + stroke norm | P3 + denoise |
|---|---|---|---|---|
| L0 | 95.0% / 0.009 | 96.8% / 0.011 | 96.2% / 0.007 | 96.1% / 0.009 |
| L1 | 90.5% / 0.020 | 92.8% / 0.015 | 90.3% / 0.020 | 89.9% / 0.028 |
| L2 | 85.0% / 0.029 | 87.8% / 0.020 | 83.4% / 0.046 | 81.5% / 0.071 |
| L3 | 78.7% / 0.021 | 82.9% / 0.030 | 74.2% / 0.099 | 71.7% / 0.134 |
| L4 | 69.9% / 0.028 | 74.5% / 0.056 | 63.3% / 0.165 | 60.8% / 0.209 |
| L5 | 64.2% / 0.037 | 69.0% / 0.077 | 55.1% / 0.219 | 52.6% / 0.268 |

At the hardest level (L5) under P1:

| model | accuracy | ECE |
|---|---|---|
| 1-NN | 69.0% | 0.077 |
| k-NN(k=5) | 69.0% | 0.139 |
| LogReg | 69.0% | 0.100 |
| 1-NN+TTA | 69.3% | 0.031 |

- Deskewing is the only stage that helps accuracy: **+4.7** points at L5.
- Stroke-thickness normalisation *hurts* by **13.9** points (it throws away the width cue a distance metric relies on).
- Removing the stroke change from the hardest level alone recovers **17.0** points — stroke mass, not rotation or blur, dominates the loss.
- At a 2% error budget the shipped pipeline accepts 19.4% of L5 glyphs, against 92.5% on clean input.
- The best recogniser at L5 is **1-NN+TTA** (69.3%).

Full write-up with figures: [report/report.md](report/report.md).

<!-- NUMBERS:END -->

## Layout

```
bench/
  data.py         reference (12k MNIST train subset) + test (10k MNIST) loaders
  perturb.py      the six-level distortion suite
  preprocess.py   P0..P3 conditions
  models.py       1-NN, k-NN, logistic, 1-NN+TTA
  metrics.py      accuracy, macro-F1, ECE, risk-coverage, AURC
  run.py          the sweep -> results/sweep.csv
  ablate.py       L5 component ablation -> results/components.json
  curves.py       level-5 risk-coverage / reliability data
  plots.py        figures -> report/figures/
  summarize.py    results/sweep.csv -> results/summary.json
  report.py       results/summary.json -> report/report.md + docs/SUMMARY.md
scripts/
  fetch_mnist.py  one-time MNIST test download
tests/            unit tests for every piece above
```

## Reproduce

```bash
pip install -r requirements.txt
python scripts/fetch_mnist.py      # data/ is committed, so this is only a refresh
python -m bench.run --full         # ~20 min on a laptop, writes results/
python -m bench.ablate             # ~2 min, L5 component ablation
python -m bench.curves             # ~5 min, writes results/curves_l5.npz
python -m bench.plots              # writes report/figures/*.png
python -m bench.summarize          # results/sweep.csv -> results/summary.json
python -m bench.report             # fills report/report.md + docs/SUMMARY.md
```

`make run`, `make ablate`, `make curves`, `make figures` and `make report` do the
same on a machine with `make`; `make repro` runs the whole chain. The report and
this README's results block are generated from `results/summary.json`, so neither
can quote a number the CSV does not contain.

## Honest limitations

- The distortions are a **model of** camera input, not camera input. They are
  chosen to span plausible variation and are reported as such; no claim is made
  that they match a specific device.
- The reference pool is a 12k subset of MNIST, so the study inherits MNIST's
  biases (centred digits, single writer population). A public in-air dataset
  would be the natural external check and is listed as future work.
- Selective prediction is evaluated with a single confidence signal
  (temperature-scaled 1-NN distances / model probabilities). Conformal
  prediction is the obvious next step.
- The component ablation is one seed over 2,000 glyphs. The stroke result is far
  outside seed noise; the small differences between the other components are not,
  and the report does not treat them as real.

## Credit

The reference set and the P0 pipeline come from
[AirMath](https://github.com/Ankitavasudev/airmath). MNIST is LeCun et al.
(1998).

MIT licensed.
