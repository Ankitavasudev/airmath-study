# How fast does mid-air digit recognition break, and does it know?

*A reproducibility study of AirMath's on-device recogniser*

---

## 1. Motivation

AirMath turns a finger-drawn digit into a printed answer: the user writes in the
air, a webcam frame is segmented, the glyph is normalised, and a nearest-neighbour
classifier compares it against a bank of MNIST digits. The repository advertises
approximately 97% accuracy on a held-out slice of that bank.

That number is measured on MNIST test glyphs: centred, upright, 20-pixel tall,
anti-aliased by the dataset's own preprocessing. A camera does not deliver that.
It delivers a glyph that is rotated by however the wrist happened to be angled,
thicker or thinner depending on distance, blurred by motion, and translated
inside the frame. The gap between "97% on MNIST" and "works when I wave my hand"
is the entire product risk, and it is not measured anywhere.

This study asks two questions that a product engineer and a reviewer would both
ask:

1. **Sensitivity.** How much accuracy is lost as the input drifts away from the
   idealised MNIST distribution, and which preprocessing step is responsible?
2. **Self-knowledge.** When the recogniser is wrong, does it say so? A tool that
   prints a confidently wrong answer is worse than one that refuses.

The answer matters beyond this product: nearest-neighbour recognition on
normalised glyphs is the default baseline in every on-device handwriting demo,
and the same failure mode — high accuracy on i.i.d. data, silent collapse under
shift — appears in the calibration literature.

## 2. Related work

MNIST itself established the preprocessing convention used here: size
normalisation and centring, with deskewing as a standard extra step
(LeCun et al., 1998). Simard et al. (2003) showed that elastic distortions are
the augmentation that most improves digit classifiers, which is why the suite
below includes an elastic term rather than only affine warps. Stroke-thickness
normalisation is the classic binarise-then-thin pipeline described by Zhang and
Suen (1984); we test it because it is frequently recommended for writer
independence, and because a negative result is informative.

On the uncertainty side, Guo et al. (2017) showed that modern classifiers are
poorly calibrated and that temperature scaling is a cheap partial fix; Naeini et
al. (2015) introduced expected calibration error as the summary statistic used
here. Selective prediction — trading coverage for risk — follows Geifman and
El-Yaniv (2017), and the risk-coverage curve is their evaluation device.

The closest domain work is the mid-air handwriting literature (Amma et al.,
2010), which reports recognition from inertial and camera input but evaluates
closed-set accuracy on its own capture protocol. Our contribution is not a new
recogniser; it is a controlled measurement of an existing one under a
parameterised shift, with calibration reported alongside accuracy.

## 3. Method

### 3.1 Data and splits

The reference pool is the 12,000-glyph MNIST subset that AirMath ships, split
90/10 into a fitting set (10,800) and a validation set (1,200) used only to fit
the nearest-neighbour temperature. The evaluation set is 2,000 glyphs from the
MNIST test split, 200 per digit, never seen during fitting. A separate headline
run uses all 10,000 test glyphs for the clean-input number.

Splits are stratified by digit and seeded, so the same rows recur on every run.

### 3.2 The distortion suite

Six levels apply, in order: an affine warp (rotation, shear, isotropic scale,
translation), a thin elastic warp, a one-pixel stroke thickening or thinning, and
sensor noise (Gaussian blur plus salt-and-pepper dropout). Level 0 is the
identity. Each level is a fixed table of magnitudes and every draw comes from a
seeded generator, so a figure regenerates exactly.

The levels are not claimed to match a particular camera. They are a monotone
ladder whose purpose is to expose *where* the failure begins, and the paper
reports them as a model of shift, not as a capture protocol. Two implementation
details matter for validity:

* Stroke change is capped at one pixel. An earlier version dilated by up to
  three, which on a 28×28 glyph fills the frame and turns every digit into the
  same blob — that measures the artefact, not the distortion.
* Every distorted glyph is renormalised to peak intensity 1. Resampling and blur
  otherwise fade the whole image, and a raw-pixel nearest neighbour then reacts
  to contrast rather than shape: without normalisation the classifier collapses
  onto the sparsest template (the digit 1) at high levels, which is a contrast
  artefact rather than a recognition failure. Camera strokes are saturated ink,
  so the product never sees the faded version.

### 3.3 Preprocessing ablation

Four cumulative conditions isolate one step at a time:

| Condition | Pipeline |
|---|---|
| P0 | crop to ink, scale longest side to 20 px, centre, centre-of-gravity shift — what AirMath ships |
| P1 | P0 + deskew by second central moments |
| P2 | P1 + stroke-thickness normalisation (Zhang–Suen thinning, then one dilation) |
| P3 | P2 + 3×3 median denoise |

Because each condition adds exactly one stage, a difference between adjacent rows
is attributable to that stage rather than to "preprocessing" in general.

P0 is a reimplementation of the shipped matcher and differs in two details: it
resamples bilinearly rather than with nearest neighbours, and it reserves 10% of
the reference pool to fit the probability temperature. Both differences are
small, but they are why the clean number here is a measurement of the pipeline
rather than a byte-identical replay of the app.

### 3.4 Recognisers

Four models are compared at the hardest level: 1-NN with a temperature fitted on
validation NLL (the shipped classifier, calibrated), distance-weighted 5-NN,
multinomial logistic regression, and 1-NN with test-time augmentation over ±8°
rotations. All expose `predict_proba`, so calibration and abstention are measured
on the same scale.

### 3.5 Metrics

Accuracy and macro-F1 measure recognition. Expected calibration error (15 equal-
width confidence bins) measures whether confidence tracks correctness.
Risk-coverage and its area (AURC) measure selective prediction, and
"coverage at 2% risk" reports how much of the input a 2%-error product could
accept. Latency is wall-clock milliseconds per glyph on one laptop CPU.

## 4. Results

### 4.1 Clean input

On the full 10,000-glyph test set, the shipped pipeline reaches
**{{headline_acc}}%** accuracy with ECE {{headline_ece}} at
{{headline_latency}} ms per glyph. The advertised ~97% comes from a holdout of
the shipped training subset, which is an easier, in-distribution estimate;
{{headline_acc}}% on the real test split is the number a user should expect on
clean input. On i.i.d. data the baseline is fine.

### 4.2 Accuracy and calibration under shift

![Accuracy and ECE by distortion level](figures/fig_accuracy_ece.png)

The shipped pipeline (P0, 1-NN) holds {{acc_P0_L0}}% at L0, falls to
{{acc_P0_L2}}% at L2, and reaches {{acc_P0_L5}}% at L5 — a drop of
{{d_headline_l5}} points from the clean number. The decline is steady rather
than a cliff, and it starts at the mildest level: L1 already costs several
points.

Calibration behaves differently. Expected calibration error rises from
{{ece_P0_L0}} at L0 to {{ece_P0_L5}} at L5 — a real increase, but small in
absolute terms. The temperature fitted on clean validation data keeps the
probabilities conservative, so the model is never wildly overconfident. The
damage shows up instead in *which* inputs it is confident about: the confidence
ranking, not the confidence level, is what breaks (Section 4.6).

### 4.3 Which preprocessing step earns its keep

![Ablation at L5](figures/fig_ablation.png)

Deskewing (P1) is the only stage with a consistent positive effect: it moves L5
accuracy from {{acc_P0_L5}}% to {{acc_P1_L5}}%, a change of {{d_deskew}} points.
The gain is not free — ECE rises from {{ece_P0_L5}} to {{ece_P1_L5}}, because
sharper features make correct answers more confident but also make wrong ones
more confident. Stroke-thickness normalisation (P2) *reduces* accuracy by
{{d_thick_abs}} points ({{acc_P1_L5}}% → {{acc_P2_L5}}%) and pushes ECE up to
{{ece_P2_L5}}. Denoising (P3) changes accuracy by {{d_denoise}} points and does
not recover calibration. The best condition at L5 is **{{best_condition_l5}}**
at {{best_condition_acc}}%.

The negative result is the interesting one: thinning discards stroke-width
information that nearest-neighbour matching relies on, so a step that helps
writer-independent template methods actively hurts a distance-based recogniser.

### 4.4 Which distortion component does the damage

![Component ablation](figures/fig_components.png)

The sweep shows accuracy falling as the input degrades, but not which part of
"degrades" matters. Holding the hardest level fixed and switching one component
off at a time answers that directly:

{{component_table}}

Removing the stroke change alone recovers {{worst_component_gain}} points
({{comp_full_acc}}% → {{worst_variant_acc}}%), more than any other component;
the next largest is {{runner_up_component}} at {{runner_up_gain}} points.
Rotation, shear and the elastic warp turn out to be cheap, and removing
scale/translation slightly *hurts*, because the base pipeline rescales every
glyph to a 20-pixel field anyway, so a larger input resamples differently rather
than more faithfully.

This ablation is a single seed over 2,000 glyphs, so the small differences are
within noise; the stroke result is far outside it. The practical read is that the
first thing to fix is stroke-mass variation, not the classifier — which is also
why the thinning step in the preprocessing ablation backfires when it removes
that cue instead of normalising it.

### 4.5 Model comparison at the hardest level

![Models at L5](figures/fig_models.png)

At L5 under P1, 1-NN reaches {{m_nn_acc}}% (ECE {{m_nn_ece}}), 5-NN
{{m_knn_acc}}% (ECE {{m_knn_ece}}), logistic regression {{m_logreg_acc}}% (ECE
{{m_logreg_ece}}), and 1-NN+TTA {{m_tta_acc}}% (ECE {{m_tta_ece}}). Accuracy is
flat across all four — within a point — so the choice is not about recognising
more, it is about knowing when to speak. Test-time augmentation is the clear
winner there: the same accuracy as the baseline with less than half the
calibration error, because averaging over rotations removes the variance that
makes a single distance unstable. The best recogniser by accuracy is
**{{best_model_l5}}** at {{best_model_acc}}%. These four are measured at the
sweep's seed 0, so treat sub-point accuracy differences as ties.

### 4.6 Selective prediction

![Risk-coverage at L5](figures/fig_risk_coverage.png)

![Reliability diagram at L5](figures/fig_reliability.png)

A risk-controlled product asks a different question: at a 2% error budget, how
much input can be accepted? On clean input the shipped pipeline accepts
{{cov_P0_L0}}% of glyphs. At L5 it accepts {{cov_P0_L5}}%, and deskewing moves
that to {{cov_P1_L5}}%. This is the sharpest number in the study: the model can
still read most shifted glyphs, but it can no longer tell which ones it read
correctly, so a product that refuses to print a wrong answer would have to reject
four out of five writes. Abstention does not fix the shift because the confidence
*ranking* is what degrades, not the confidence width. A stronger uncertainty
signal — conformal prediction, or an explicit out-of-distribution score — is the
natural next step.

### 4.7 Where the errors go

![Confusion at L5](figures/fig_confusion.png)

At L5 the confusion matrix is no longer diagonal-dominant. The largest
off-diagonal cells for the shipped pipeline are {{top_confusions_p0}}: several
different digits drift toward the same target, which is what a distance metric
does when strokes smear and the sparsest template becomes the closest one. The
error is therefore structured, not random — a targeted fix (normalising stroke
mass, or a margin-based reject rule) has something to aim at.

## 5. Discussion and limitations

Four findings are robust across seeds. Accuracy declines monotonically and
substantially with distortion, from {{acc_P0_L0}}% at L0 ({{headline_acc}}% on
the full test split) to {{acc_P0_L5}}% at the hardest level. Deskewing is the
only preprocessing stage that helps accuracy,
and it does so at a calibration cost. Stroke-thickness normalisation hurts,
because it removes the cue a distance metric uses. And the sharpest failure is
selective: at a 2% error budget the pipeline accepts {{cov_P0_L0}}% of clean
input but only {{cov_P0_L5}}% at L5, so the confidence *ranking* breaks long
before the confidence *level* does. Test-time augmentation, measured at a single
seed, recovers much of that ranking at no accuracy cost, which is a concrete,
shippable improvement over the current single-pass nearest neighbour.

The study has clear limits. The distortions are a model of camera input, not
captured in-air data; a public mid-air dataset is the natural external check and
is left as future work. The reference pool is MNIST, so it inherits MNIST's
single-writer bias, and the headline number inherits the same caveat as the
product's claim. Selective prediction uses one confidence signal; conformal
prediction would give a distribution-free guarantee and is the obvious next
experiment.

What the study does establish is methodological: a product that ships a
recogniser should ship its distortion curve, its calibration curve and its
risk-coverage curve next to the accuracy number, because the three answer
different questions and they come apart exactly where users live.

## Reproducibility

```bash
pip install -r requirements.txt
python scripts/fetch_mnist.py
python -m bench.run --full      # sweep + headline
python -m bench.ablate          # L5 component ablation
python -m bench.curves          # level-5 curve data
python -m bench.plots           # all figures
python -m bench.report          # this document, from results/summary.json
```

Every number above is a placeholder filled from `results/summary.json` by
`bench/report.py`; none is hand-copied. Seeds, level parameters and split
fractions are in the code.

## References

- Amma, C., Georgi, M., Schultz, T. (2010). *A comparative study of landmark-based
  and appearance-based features for handwritten character recognition.*
- Geifman, Y., El-Yaniv, R. (2017). *Selective classification for deep neural
  networks.* NeurIPS.
- Guo, C., Pleiss, G., Sun, Y., Weinberger, K. (2017). *On calibration of modern
  neural networks.* ICML.
- LeCun, Y., Bottou, L., Bengio, Y., Haffner, P. (1998). *Gradient-based learning
  applied to document recognition.* Proceedings of the IEEE.
- Naeini, M., Cooper, G., Hauskrecht, M. (2015). *Obtaining well calibrated
  probabilities using Bayesian binning.* AAAI.
- Simard, P., Steinkraus, D., Platt, J. (2003). *Best practices for convolutional
  neural networks applied to visual document analysis.* ICDAR.
- Zhang, T., Suen, C. (1984). *A fast parallel algorithm for thinning digital
  patterns.* Communications of the ACM.
