"""Prior distributions for the correlation parameters."""

from __future__ import annotations

from dataclasses import dataclass, replace

import numpy as np

from .beliefs import Belief, parse

NAMES = ("rho_row", "rho_col", "nugget")
Z80 = 1.2815515655446004  # 90 % point of the standard normal distribution


def logit(p):
    p = np.asarray(p, float)
    return np.log(p / (1 - p))


def expit(x):
    return 1 / (1 + np.exp(-np.asarray(x, float)))


@dataclass(frozen=True)
class Prior:
    """Independent logit-normal distributions of rho_row, rho_col and nugget."""

    mean: tuple[float, float, float] = (0.4, 0.4, -0.85)  # medians 0.60, 0.60, 0.30
    sd: tuple[float, float, float] = (1.2, 1.2, 0.9)

    def with_belief(self, b: Belief) -> Prior:
        """Replace one parameter by the logit-normal that fits centre, low and high best."""
        k = NAMES.index(b.parameter)
        x = logit([b.low, b.centre, b.high])
        # least squares for the quantiles m - z s, m, m + z s
        m, s = x.mean(), (x[2] - x[0]) / (2 * Z80)
        mean, sd = list(self.mean), list(self.sd)
        mean[k], sd[k] = float(m), float(max(s, 0.02))
        return replace(self, mean=tuple(mean), sd=tuple(sd))

    def quantile(self, name: str, p: float) -> float:
        from statistics import NormalDist

        k = NAMES.index(name)
        return float(expit(self.mean[k] + NormalDist().inv_cdf(p) * self.sd[k]))

    def sample(self, size: int, rng: np.random.Generator) -> np.ndarray:
        return expit(np.array(self.mean) + np.array(self.sd) * rng.normal(size=(size, 3)))

    def logpdf(self, theta: np.ndarray) -> np.ndarray:
        """Log density on the logit scale, up to a constant."""
        return -0.5 * np.sum(((logit(theta) - self.mean) / np.array(self.sd)) ** 2, -1)

    def grid(self, points: int = 3) -> tuple[np.ndarray, np.ndarray]:
        """Gauss-Hermite points and weights: exact for polynomials on the logit scale."""
        x, w = np.polynomial.hermite_e.hermegauss(points)
        w = w / w.sum()
        axes = [expit(m + s * x) for m, s in zip(self.mean, self.sd)]
        theta = np.stack(np.meshgrid(*axes, indexing="ij"), -1).reshape(-1, 3)
        weight = np.einsum("i,j,k->ijk", w, w, w).ravel()
        return theta, weight


def elicit(*sentences: str, start: Prior | None = None) -> Prior:
    """Prior from plain sentences. A later sentence overrides an earlier one."""
    prior = Prior() if start is None else start
    for s in sentences:
        for b in parse(s):
            prior = prior.with_belief(b)
    return prior


def describe(prior: Prior) -> str:
    """What the prior implies, in words that the expert can check."""

    def pct(name, p):
        return f"{100 * prior.quantile(name, p):.0f}"

    lines = []
    for name, where in (("rho_row", "in a row"), ("rho_col", "in a column")):
        far = [np.log(0.05) / np.log(prior.quantile(name, p)) for p in (0.1, 0.5, 0.9)]
        lines.append(
            f"Neighbours {where} share {pct(name, 0.5)} % of the smooth variation "
            f"(80 % range {pct(name, 0.1)} to {pct(name, 0.9)}); "
            f"it is gone after about {far[1]:.0f} plots ({far[0]:.0f} to {far[2]:.0f})."
        )
    lines.append(
        f"Of the variance of one plot, {pct('nugget', 0.5)} % is noise that neighbours do not share "
        f"({pct('nugget', 0.1)} to {pct('nugget', 0.9)})."
    )
    return "\n".join(lines)
