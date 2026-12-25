"""Worked examples. `python examples/run.py` rewrites results/ and assets/.

--quick runs small versions and does not touch the stored files.
"""

import sys

import figstyle as fs
import numpy as np

import priordoe as P

QUICK = "--quick" in sys.argv
if QUICK:
    fs.save = lambda fig, name: fs.plt.close(fig)
    fs.table = lambda name, rows, digits=5: print(name, rows[0])

SENTENCES = (
    "neighbouring plots in a row are 80% alike, between 60% and 90%",
    "in a column the likeness is gone after 4 plots",
    "about 30% of the variation is pure noise, 20% to 45%",
)
BLOCK = np.kron([[0, 1], [2, 3]], np.ones((3, 4), int))
V = 12


def expert():
    prior = P.elicit(*SENTENCES)
    print(P.describe(prior))
    rows = [
        dict(parameter=n, **{f"q{int(100 * q)}": prior.quantile(n, q) for q in (0.1, 0.5, 0.9)})
        for n in P.NAMES
    ]
    fs.table("expert_prior", rows, 3)
    return prior


def uniformity(rng):
    """Learn from old maps of the same field: one map, then three."""
    truth = (0.85, 0.40, 0.25)
    root = np.linalg.cholesky(P.covariance(10, 16, truth))
    maps = [50 + 4 * (root @ rng.normal(size=160)).reshape(10, 16) for _ in range(3)]
    rows, posteriors = [], []
    for k in (1, 3):
        q = P.learn(maps[:k], draws=60 if QUICK else 1500, rng=rng)
        posteriors.append(q)
        for n, t, m in zip(P.NAMES, truth, q.mean()):
            lo, hi = q.interval(n)
            rows.append(dict(maps=k, parameter=n, truth=t, estimate=float(m), low=lo, high=hi))
    fs.table("uniformity", rows, 3)
    return maps[0], posteriors


def regret(prior, rng):
    """What does a wrong guess cost? Truths are drawn from the expert's prior and from a wide one."""
    s = 1 if QUICK else 6
    one = lambda t: P.robust_design(6, 8, BLOCK, V, [t], starts=s, rng=rng)["design"]  # noqa: E731
    theta, w = prior.grid(2 if QUICK else 3)
    wide, ww = P.Prior().grid(2 if QUICK else 3)
    best = np.array([prior.quantile(n, 0.5) for n in P.NAMES])
    designs = {
        "random blocks": [
            P.random_blocks(BLOCK, V, rng).reshape(6, 8) for _ in range(5 if QUICK else 30)
        ],
        "best guess of the expert": [one(best)],
        "textbook guess 0.6, 0.6, 0.2": [one((0.6, 0.6, 0.2))],
        "rows and columns mixed up": [one(best[[1, 0, 2]])],
        "expert prior, average": [
            P.robust_design(6, 8, BLOCK, V, theta, w, starts=s, rng=rng)["design"]
        ],
        "expert prior, worst case": [
            P.robust_design(6, 8, BLOCK, V, theta, w, worst=True, starts=s, rng=rng)["design"]
        ],
        "wide prior, average": [
            P.robust_design(6, 8, BLOCK, V, wide, ww, starts=s, rng=rng)["design"]
        ],
    }
    rows = []
    n = 4 if QUICK else 60
    sets = {"expert_right": prior.sample(n, rng), "field_unlike_expected": P.Prior().sample(n, rng)}
    regrets = {k: {} for k in designs}
    for label, truths in sets.items():
        truths = np.clip(truths, 1e-3, 0.995)
        M = np.stack([P.kernel(6, 8, t, BLOCK) for t in truths])
        ideal = np.array(
            [P.search(M[i : i + 1], [1.0], BLOCK, V, rng, max(1, s // 2))[1] for i in range(n)]
        )
        for k, ds in designs.items():
            regrets[k][label] = np.mean([P.pair_variance(d, M, V) / ideal - 1 for d in ds], 0)
    for k in designs:
        r = regrets[k]
        rows.append(dict(layout=k, **{f"{a}_{b}": float(100 * f(r[a])) for a in sets
                                      for b, f in (("mean", np.mean), ("worst", np.max))}))  # fmt: skip
    fs.table("regret_percent", rows, 3)
    return designs


def replicates(prior, designs):
    e = P.expected_precision(
        designs["expert prior, average"][0], BLOCK, V, prior, 50 if QUICK else 1000
    )
    w = P.expected_precision(
        designs["expert prior, average"][0], BLOCK, V, P.Prior(), 50 if QUICK else 1000
    )
    fs.table("expected_precision", [dict(prior="expert", **e), dict(prior="wide default", **w)], 3)


def main():
    rng = np.random.default_rng(1)
    prior = expert()
    y, (q1, q3) = uniformity(rng)
    designs = regret(prior, rng)
    replicates(prior, designs)

    fig, ax = fs.plt.subplots(1, 3, figsize=(11.5, 3.4), width_ratios=[1, 1.15, 1])
    h = np.linspace(0, 12, 100)
    for name, c, label in (("rho_row", fs.BLUE, "in a row"), ("rho_col", fs.ORANGE, "in a column")):
        lo, mid, hi = (prior.quantile(name, p) ** h for p in (0.1, 0.5, 0.9))
        ax[0].fill_between(h, lo, hi, color=c, alpha=0.18, lw=0)
        ax[0].plot(h, mid, color=c, label=label)
    ax[0].set(
        xlabel="distance in plots", ylabel="shared smooth variation", ylim=(0, 1), xlim=(0, 12)
    )
    ax[0].set_title("What the expert said", fontsize=10)
    ax[0].legend()
    im = ax[1].imshow(y, cmap="Blues", aspect="equal")
    ax[1].set(xticks=[], yticks=[])
    ax[1].grid(visible=False)
    ax[1].set_title("A uniformity trial (simulated yields)", fontsize=10)
    fig.colorbar(im, ax=ax[1], shrink=0.8)
    for q, c, label in ((q1, fs.GREY, "1 map"), (q3, fs.BLUE, "3 maps")):
        pick = np.random.default_rng(0).choice(len(q.weight), 400, p=q.weight)
        ax[2].plot(q.theta[pick, 0], q.theta[pick, 1], ".", color=c, ms=4, alpha=0.5, label=label)
    ax[2].plot(0.85, 0.40, "x", color=fs.ORANGE, ms=9, mew=2.5, label="truth")
    ax[2].set(
        xlabel="correlation in a row", ylabel="correlation in a column", xlim=(0, 1), ylim=(0, 1)
    )
    ax[2].set_title("What the maps teach", fontsize=10)
    ax[2].legend(loc="lower left")
    fs.save(fig, "prior")
    if not QUICK:
        (fs.ROOT / "results" / "uniformity_map.csv").write_text(
            "\n".join(",".join(f"{x:.1f}" for x in r) for r in y) + "\n"
        )


if __name__ == "__main__":
    main()
