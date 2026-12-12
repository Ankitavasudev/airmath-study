# One-page summary

**Question.** How fast does mid-air handwritten digit recognition degrade when
the writing is not clean, and does the recogniser know when it is wrong?

**Setup.** 2,000 MNIST test glyphs (200 per digit), pushed through six seeded
distortion levels; reference pool of 10,800 MNIST training glyphs; four
cumulative preprocessing conditions; four recognisers; accuracy, ECE and
risk-coverage measured on identical inputs.

**Headline.** On clean input accuracy is 9580.0%.
At the hardest distortion level the shipped pipeline drops to
6420.0% while its expected calibration error rises
from 0.009 to 0.037 -
the model becomes confidently wrong.

**What helps.** Deskewing recovers +4.7 points of accuracy at L5.
Stroke-thickness normalisation *hurts* by 13.9 points: removing
width information makes nearest-neighbour matching worse.

**What does not.** Abstention cannot rescue the shipped pipeline: at a 2% error
budget it can accept only 1940.0% of glyphs at L5,
against 9250.0% on clean input.

**Takeaway.** Robustness here is a preprocessing problem before it is a model
problem, and a single temperature is not enough to detect shift - the natural
next step is a stronger uncertainty signal (conformal prediction).

**Artifact.** Code, seeds, figures and the report regenerate with `make run`,
`make curves`, `make figures`, `make report`.
