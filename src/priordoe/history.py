"""Learn the parameters from uniformity trials or old yield maps."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from .prior import NAMES, Prior, expit


def covariance(rows: int, cols: int, theta) -> np.ndarray:
    """AR(1) x AR(1) plus nugget for a field in row-major order, plot variance 1."""
    rho_row, rho_col, nugget = theta
    r, c = np.divmod(np.arange(rows * cols), cols)
    dr, dc = np.abs(np.subtract.outer(r, r)), np.abs(np.subtract.outer(c, c))
    return (1 - nugget) * rho_row**dc * rho_col**dr + nugget * np.eye(rows * cols)


def reml(y: np.ndarray, theta, X: np.ndarray | None = None) -> float:
    """Restricted log-likelihood with the variance and the fixed effects X removed.

    y is a map (rows x columns); missing plots are nan. X defaults to a general mean.
    """
    y = np.asarray(y, float)
    keep = np.isfinite(y.ravel())
    z = y.ravel()[keep]
    X = np.ones((y.size, 1)) if X is None else np.asarray(X, float)
    X = X[keep]
    L = np.linalg.cholesky(covariance(*y.shape, theta)[np.ix_(keep, keep)])
    a, B = np.linalg.solve(L, z), np.linalg.solve(L, X)
    Q, R = np.linalg.qr(B)
    rss = a @ a - np.sum((Q.T @ a) ** 2)
    df = len(z) - X.shape[1]
    return float(
        -np.log(np.diag(L)).sum() - np.log(np.abs(np.diag(R))).sum() - df / 2 * np.log(rss)
    )


@dataclass(frozen=True)
class Posterior:
    """A discrete distribution over (rho_row, rho_col, nugget)."""

    theta: np.ndarray
    weight: np.ndarray

    def mean(self) -> np.ndarray:
        return self.weight @ self.theta

    def interval(self, name: str, level: float = 0.8) -> tuple[float, float]:
        x = self.theta[:, NAMES.index(name)]
        order = np.argsort(x)
        c = np.cumsum(self.weight[order]) - self.weight[order] / 2
        return tuple(float(v) for v in np.interp([(1 - level) / 2, (1 + level) / 2], c, x[order]))

    def thin(self, points: int, rng: np.random.Generator) -> tuple[np.ndarray, np.ndarray]:
        """Few equally weighted points for a design search (systematic resampling)."""
        order = np.lexsort(self.theta.T[::-1])
        c = np.cumsum(self.weight[order])
        k = np.searchsorted(c, (np.arange(points) + rng.random()) / points * c[-1])
        return self.theta[order][np.minimum(k, len(order) - 1)], np.full(points, 1 / points)


def learn(
    maps, prior: Prior | None = None, draws: int = 600, rng=None, trend: bool = False
) -> Posterior:
    """Posterior from one or several maps, by importance sampling.

    First a coarse sample from the prior finds the region that matters, then new points
    are drawn around it. trend: remove a linear trend in rows and columns.
    """
    prior = Prior() if prior is None else prior
    rng = np.random.default_rng(0) if rng is None else rng
    maps = [np.asarray(maps, float)] if np.ndim(maps) == 2 else [np.asarray(m, float) for m in maps]

    def loglik(theta):
        total = 0.0
        for y in maps:
            X = None
            if trend:
                r, c = np.divmod(np.arange(y.size), y.shape[1])
                X = np.stack([np.ones(y.size), r, c], 1)
            total += reml(y, theta, X)
        return total

    m, s = np.array(prior.mean), np.array(prior.sd)
    for stage in range(3):
        x = m + s * rng.normal(size=(draws if stage == 2 else draws // 3, 3)) * (
            1.0 if stage == 0 else 1.3
        )
        theta = np.clip(expit(x), 1e-4, 1 - 1e-4)
        q = -0.5 * np.sum(((x - m) / (s * (1.0 if stage == 0 else 1.3))) ** 2, 1)
        log_w = np.array([loglik(t) for t in theta]) + prior.logpdf(theta) - q
        w = np.exp(log_w - log_w.max())
        w /= w.sum()
        if stage < 2:
            centre = w @ x
            m, s = centre, np.sqrt(w @ (x - centre) ** 2) + 0.1
    return Posterior(theta, w)
