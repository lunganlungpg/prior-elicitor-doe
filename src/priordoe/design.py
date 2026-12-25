"""Layouts that are good on average, or at worst, over a prior."""

from __future__ import annotations

import numpy as np

from .history import covariance


def kernel(rows: int, cols: int, theta, block) -> np.ndarray:
    """M with C = X'MX for fixed blocks."""
    block = np.ravel(block)
    W = (block[:, None] == np.unique(block)[None]).astype(float)
    Vi = np.linalg.inv(covariance(rows, cols, theta))
    return Vi - Vi @ W @ np.linalg.solve(W.T @ Vi @ W, W.T @ Vi)


def pair_variance(d, M: np.ndarray, v: int) -> np.ndarray:
    """Average pairwise variance for one kernel or a stack of kernels."""
    M = np.atleast_3d(M.T).T if M.ndim == 2 else M
    X = np.eye(v)[np.ravel(d)]
    C = np.einsum("ia,kij,jb->kab", X, M, X, optimize=True) + 1 / v
    return 2 * (np.trace(np.linalg.inv(C), axis1=1, axis2=2) - 1) / (v - 1)


def random_blocks(block, v: int, rng) -> np.ndarray:
    block = np.ravel(block)
    d = np.empty(len(block), int)
    for b in np.unique(block):
        i = np.flatnonzero(block == b)
        if len(i) != v:
            raise ValueError("every block must hold each treatment once")
        d[i] = rng.permutation(v)
    return d


def search(
    M: np.ndarray, weight, block, v: int, rng, starts: int = 5, worst: bool = False, scale=None
):
    """Swap descent. Minimises the weighted mean, or the maximum, of variance / scale."""
    block, weight = np.ravel(block), np.asarray(weight, float)
    scale = np.ones(len(M)) if scale is None else np.asarray(scale, float)
    pairs = [
        (i, j) for i in range(len(block)) for j in range(i + 1, len(block)) if block[i] == block[j]
    ]

    def value(d):
        f = pair_variance(d, M, v) / scale
        return f.max() if worst else weight @ f

    best, best_value = None, np.inf
    for _ in range(starts):
        d = random_blocks(block, v, rng)
        now, dry = value(d), 0
        while dry < len(pairs):
            for t in rng.permutation(len(pairs)):
                i, j = pairs[t]
                d[i], d[j] = d[j], d[i]
                new = value(d)
                if new < now - 1e-12:
                    now, dry = new, 0
                else:
                    d[i], d[j] = d[j], d[i]
                    dry += 1
                if dry >= len(pairs):
                    break
        if now < best_value:
            best, best_value = d.copy(), now
    return best, float(best_value)


def robust_design(
    rows: int, cols: int, block, v: int, theta, weight=None, worst: bool = False, starts: int = 5, rng=None
) -> dict:  # fmt: skip
    """Pseudo-Bayesian (default) or minimax-regret layout for a set of parameter values.

    Regret compares with the best layout found for each parameter value alone. Result
    keys: design (rows x cols), regret (one value for each parameter point).
    """
    rng = np.random.default_rng(0) if rng is None else rng
    theta = np.atleast_2d(theta)
    weight = np.full(len(theta), 1 / len(theta)) if weight is None else np.asarray(weight, float)
    M = np.stack([kernel(rows, cols, t, block) for t in theta])
    ideal = np.array(
        [search(M[k : k + 1], [1.0], block, v, rng, max(1, starts // 2))[1] for k in range(len(M))]
    )
    d, _ = search(M, weight, block, v, rng, starts, worst, ideal)
    return dict(design=d.reshape(rows, cols), regret=pair_variance(d, M, v) / ideal - 1)


def expected_precision(
    design, block, v: int, prior, draws: int = 400, rng=None
) -> dict[str, float]:
    """10 %, 50 % and 90 % points of the average pairwise variance under the prior.

    In units of the plot variance. Useful to choose the number of replicates.
    """
    rng = np.random.default_rng(0) if rng is None else rng
    design = np.asarray(design)
    f = [
        pair_variance(design, kernel(*design.shape, t, block)[None], v)[0]
        for t in np.clip(prior.sample(draws, rng), 1e-4, 1 - 1e-4)
    ]
    q = np.quantile(f, [0.1, 0.5, 0.9])
    return dict(low=float(q[0]), median=float(q[1]), high=float(q[2]))
