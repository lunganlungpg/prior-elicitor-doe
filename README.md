![prior-elicitor-doe](assets/banner.svg)

[![tests](https://github.com/lunganlungpg/prior-elicitor-doe/actions/workflows/tests.yml/badge.svg)](https://github.com/lunganlungpg/prior-elicitor-doe/actions/workflows/tests.yml)

Optimal field layouts need correlations and variance ratios before the trial has begun. This package gets them from what people know: simple sentences about the field, or old yield maps. It turns them into a prior distribution, tells you in words what that prior says, and finds layouts that do not depend on one guess.

**[Describe your field in the browser](https://lunganlungpg.github.io/prior-elicitor-doe/)** · [Maths](docs/methods.md)

![Expert statement, uniformity trial and what it teaches](assets/prior.svg)

## Quick start

```bash
git clone https://github.com/lunganlungpg/prior-elicitor-doe
cd prior-elicitor-doe
pip install -e ".[dev]"
pytest
python examples/run.py      # rebuilds results/ and assets/
```

```python
import numpy as np
import priordoe as P

prior = P.elicit(
    "neighbouring plots in a row are 80% alike, between 60% and 90%",
    "in a column the likeness is gone after 4 plots",
    "about 30% of the variation is pure noise, 20% to 45%",
)
print(P.describe(prior))
```

```
Neighbours in a row share 79 % of the smooth variation (80 % range 61 to 90); it is gone after about 13 plots (6 to 29).
Neighbours in a column share 47 % of the smooth variation (80 % range 33 to 61); it is gone after about 4 plots (3 to 6).
Of the variance of one plot, 31 % is noise that neighbours do not share (20 to 45).
```

Read this back to the expert. If "gone after 13 plots" sounds wrong, change the first sentence. Then design:

```python
block = np.kron([[0, 1], [2, 3]], np.ones((3, 4), int))  # four replicates on 6 x 8 plots
theta, weight = prior.grid(3)  # 27 weighted parameter points
best = P.robust_design(6, 8, block, v=12, theta=theta, weight=weight)
print(best["design"], best["regret"].max())
print(P.expected_precision(best["design"], block, 12, prior))  # to choose the replicates
```

From yield maps (missing plots as `nan`): `posterior = P.learn([map1, map2], prior)`.

## What came out

**How much does a wrong guess cost?** Loss of precision in percent, compared with the best layout for the true parameters (12 treatments, 4 replicates, 60 random fields for each column):

| Layout made for | Field as the expert expects: average, worst | Field unlike expected: average, worst |
| --- | ---: | ---: |
| nothing (random blocks) | 6.8, 9.9 | 6.7, 14.3 |
| the expert's best guess | **0.2**, 1.2 | 0.6, 3.4 |
| the textbook guess 0.6, 0.6, 0.2 | 0.9, 2.1 | 0.8, 2.3 |
| rows and columns mixed up | 1.1, 3.1 | 1.0, 6.7 |
| the expert's prior, average | 0.5, 1.2 | 0.9, 3.5 |
| the expert's prior, worst case | 0.4, 1.1 | 0.8, 3.8 |
| a wide prior, average | 0.3, **0.7** | **0.5**, 2.4 |

- **Any optimised layout removes most of the loss.** Even a poor guess leaves about 1 %, against 7 % for a random layout. Not knowing the correlation is no reason to skip optimisation.
- **A wide prior is a safe default.** It had the best or second-best average in both cases.
- **The prior matters more for planning than for the layout.** With the expert's prior the variance of a comparison will lie between 0.19 and 0.34 plot variances (80 % range), with the wide prior between 0.15 and 0.42. That range decides how many replicates are needed.
- **One uniformity trial teaches little.** From one map of 160 plots the correlation in a row was estimated as 0.73 (0.55 to 0.90), from three maps as 0.87 (0.82 to 0.91). The truth was 0.85.

## Sentences it understands

| Pattern | Example |
| --- | --- |
| likeness of neighbours, with or without a range | *in a column neighbours are 50 to 70% alike* |
| words instead of numbers | *neighbours are strongly similar* |
| distance at which it ends | *in a row the likeness is gone after 9 plots* |
| comparison of distances | *plots 4 apart in a column are half as alike as neighbours* |
| share of noise | *noise is a third of the variance* |

This is a small set of patterns, not a language model. A sentence that does not fit raises `NotUnderstood` with examples. The numbers never leave your computer.

```mermaid
flowchart LR
  A[Sentences] --> C[Prior]
  C -->|in words| A
  B[Old yield maps] --> D[Posterior]
  C --> D
  C --> E[Parameter points]
  D --> E
  E --> F[Layout good on average or at worst]
  E --> G[Expected precision]
```

## Limits

- The model is AR(1)×AR(1) with a nugget. Furrows, slopes and machine strips need their own terms. `learn(..., trend=True)` removes a linear slope.
- The three parameters are independent in the prior.
- Experts tend to be too sure. If you are in doubt, widen the ranges.

## References

- Chaloner, K. and Verdinelli, I. (1995). Bayesian experimental design: a review. *Statistical Science* 10, 273–304.
- Garthwaite, P. H., Kadane, J. B. and O'Hagan, A. (2005). Statistical methods for eliciting probability distributions. *JASA* 100, 680–701.
- O'Hagan, A. et al. (2006). *Uncertain Judgements: Eliciting Experts' Probabilities*. Wiley.
- Patterson, H. D. and Thompson, R. (1971). Recovery of inter-block information when block sizes are unequal. *Biometrika* 58, 545–554.
- Smith, H. F. (1938). An empirical law describing heterogeneity in the yields of agricultural crops. *Journal of Agricultural Science* 28, 1–23. [doi:10.1017/S0021859600050516](https://doi.org/10.1017/s0021859600050516)

MIT licence. To cite, see [CITATION.cff](CITATION.cff).
