# One-page summary

**Question.** How fast does mid-air handwritten digit recognition degrade when
the writing is not clean, and does the recogniser know when it is wrong?

**Setup.** 2,000 MNIST test glyphs (200 per digit), pushed through six seeded
distortion levels; reference pool of 10,800 MNIST training glyphs; four
cumulative preprocessing conditions; four recognisers; accuracy, ECE and
risk-coverage measured on identical inputs.

**Headline.** On clean input accuracy is 95.8%.
At the hardest distortion level the shipped pipeline drops to
64.2% while its expected calibration error rises
from 0.009 to 0.037 — the
confidence level stays modest, but it stops ranking correct glyphs above wrong
ones, which is what a product relies on.

**What helps.** Deskewing recovers +4.7 points of accuracy at L5.
Stroke-thickness normalisation *hurts* by 13.9 points: removing
width information makes nearest-neighbour matching worse.

**Where the loss comes from.** Switching off the stroke change alone recovers
17.0 points at L5; the next largest component is worth
7.4. Stroke mass, not rotation or blur, is the dominant
failure.

**What does not.** Abstention cannot rescue the shipped pipeline: at a 2% error
budget it can accept only 19.4% of glyphs at L5,
against 92.5% on clean input.

**Takeaway.** Robustness here is a preprocessing problem before it is a model
problem, and a single temperature is not enough to detect shift - the natural
next step is a stronger uncertainty signal (conformal prediction).

**Artifact.** Code, seeds, figures and the report regenerate with `make repro`.
