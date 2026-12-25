# Methods

## Parameters

Plots with row and column distances $\Delta r, \Delta c$ have the covariance

$$\sigma^2\left[(1-\eta)\thinspace \rho_r^{|\Delta c|}\thinspace \rho_c^{|\Delta r|} + \eta\thinspace [\Delta r = \Delta c = 0]\right].$$

| Symbol | Name in the code | Meaning |
| --- | --- | --- |
| $\rho_r \in (0,1)$ | `rho_row` | correlation of the smooth part between neighbours *within a row* (from column to column) |
| $\rho_c \in (0,1)$ | `rho_col` | the same within a column |
| $\eta \in (0,1)$ | `nugget` | share of the plot variance that neighbours do not have in common |

"Alike" in a sentence refers to the smooth part. The correlation of two whole plots is smaller by the factor $1-\eta$.

## From sentences to numbers

Every sentence gives a centre $c$ and an 80 % range $(l, h)$.

| Sentence | Reading |
| --- | --- |
| "80% alike, between 60% and 90%" | $c, l, h$ as stated |
| "80% alike" | a wide range: $l = 0.65c$, $h = c + 0.35(1-c)$ |
| "gone after $m$ plots" | 5 % left: $c = 0.05^{1/m}$; the range uses $m/1.5$ and $1.5m$ |
| "plots $m$ apart are a share $s$ as alike as neighbours" | $\rho^m/\rho = s$, so $c = s^{1/(m-1)}$; the range raises $c$ to the powers 1.6 and 0.6 |
| "noise is a share $s$" | $c = s$ for $\eta$ |

## Prior

On the logit scale each parameter is normal, independently of the others. For quantile levels 10, 50 and 90 % with $z = 1.2816$ the least-squares fit to the three stated values $x_1, x_2, x_3$ is $\mu = (x_1+x_2+x_3)/3$ and $s = (x_3 - x_1)/(2z)$. If the statement is not symmetric on the logit scale, the fitted values differ a little from the stated ones. `describe` shows them.

Without any statement the medians are 0.60, 0.60 and 0.30, with standard deviations 1.2, 1.2 and 0.9 on the logit scale.

`grid(m)` returns the $m^3$ points of the Gauss–Hermite product rule, which integrates polynomials of degree up to $2m-1$ in the logits exactly.

## Old maps

For a map $y$ with fixed effects $X$ (a general mean, optionally a plane) the restricted log-likelihood, with the variance profiled out, is

$$\ell(\theta) = -\tfrac12\log|V_\theta| - \tfrac12\log|X^\top V_\theta^{-1}X| - \tfrac{n-p}{2}\log\left(y^\top P_\theta\thinspace  y\right).$$

Missing plots are left out of $V_\theta$. Several maps add their log-likelihoods, each with its own mean and variance.

The posterior is computed by importance sampling in three stages. A sample from the prior finds the important region, a second one centres on it, and the last sample of `draws` points gives the weights.

## Robust layouts

Let $\nu(d,\theta)$ be the average variance of a pairwise difference of layout $d$ and $\nu^\ast(\theta)$ the best value found for $\theta$ alone. The loss (regret) is $\nu(d,\theta)/\nu^\ast(\theta) - 1$.

$$\text{average: } \min_d \sum_k w_k\thinspace \frac{\nu(d,\theta_k)}{\nu^\ast(\theta_k)}, \qquad \text{worst case: } \min_d \max_k \frac{\nu(d,\theta_k)}{\nu^\ast(\theta_k)} .$$

Both are searched by swap descent inside the replicates from several random starts. This is a pseudo-Bayesian design in the sense of Chaloner and Verdinelli: the prior is used to choose the design, and the data are still analysed without it.

## Simulation of the regrets

60 parameter sets were drawn from the expert's prior and 60 from the wide default prior. For each set the layouts were scored with the true parameters, that is, assuming that the analysis estimates them well. $\nu^\ast$ comes from three swap descents, so small regrets may be slightly too small. Random blocks are averaged over 30 layouts.

## Checks

- The restricted likelihood agrees with the direct matrix formula and changes by $-(n-1)\log a$ when the map is multiplied by $a$.
- Quadrature points reproduce the mean and variance of the prior.
- From three simulated maps the parameters are recovered within 0.13.
- Without correlation the variance is $2/r$.
