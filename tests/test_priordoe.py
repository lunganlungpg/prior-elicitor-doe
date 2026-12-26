import numpy as np
import pytest

import priordoe as P

BLOCK = np.kron([[0, 1], [2, 3]], np.ones((2, 3), int))


@pytest.fixture
def rng():
    return np.random.default_rng(1)


@pytest.mark.parametrize(
    "text,expected",
    [
        (
            "Neighbouring plots in a row are 80% alike, between 60% and 90%",
            [("rho_row", 0.8, 0.6, 0.9)],
        ),
        ("in a column neighbours are 50 to 70% alike", [("rho_col", 0.6, 0.5, 0.7)]),
        ("About 30% of the variation is noise, 20% to 45%", [("nugget", 0.3, 0.2, 0.45)]),
        ("in a row the likeness is gone after 9 plots", [("rho_row", 0.05 ** (1 / 9), None, None)]),
        (
            "plots 4 apart in a column are half as alike as neighbours",
            [("rho_col", 0.5 ** (1 / 3), None, None)],
        ),
        (
            "neighbours are strongly similar",
            [("rho_row", 0.8, None, None), ("rho_col", 0.8, None, None)],
        ),
    ],
)
def test_sentences(text, expected):
    beliefs = P.parse(text)
    assert [b.parameter for b in beliefs] == [e[0] for e in expected]
    for b, (_, c, lo, hi) in zip(beliefs, expected):
        assert b.centre == pytest.approx(c)
        assert 0 < b.low < b.centre < b.high < 1
        if lo:
            assert (b.low, b.high) == pytest.approx((lo, hi))


@pytest.mark.parametrize(
    "text", ["the soil is lovely", "noise", "plots 3 apart in a row", "neighbours are 120% alike"]
)
def test_unclear_sentences_are_refused(text):
    with pytest.raises(P.NotUnderstood):
        P.parse(text)


def test_prior_reproduces_quantiles():
    p = P.elicit("neighbours in a row are 50% alike, between 30% and 70%")
    assert [p.quantile("rho_row", q) for q in (0.1, 0.5, 0.9)] == pytest.approx([0.3, 0.5, 0.7])
    assert p.quantile("rho_col", 0.5) == pytest.approx(P.Prior().quantile("rho_col", 0.5))
    assert "in a row share 50 %" in P.describe(p)


def test_grid_integrates_moments():
    p = P.Prior(mean=(0.3, -0.2, 0.1), sd=(0.5, 0.4, 0.3))
    theta, w = p.grid(4)
    x = np.log(theta / (1 - theta))
    assert w.sum() == pytest.approx(1)
    assert w @ x == pytest.approx(p.mean)
    assert w @ (x - p.mean) ** 2 == pytest.approx(np.array(p.sd) ** 2)


def test_covariance_directions():
    S = P.covariance(2, 3, (0.9, 0.2, 0.0))
    assert S[0, 1] == pytest.approx(0.9)  # next column, same row
    assert S[0, 3] == pytest.approx(0.2)  # next row, same column
    assert P.covariance(2, 2, (0.5, 0.5, 0.4))[0, 1] == pytest.approx(0.3)


def test_reml_matches_direct_formula(rng):
    y = rng.normal(size=(4, 5))
    y[1, 2] = np.nan
    t = (0.7, 0.4, 0.3)
    keep = np.isfinite(y.ravel())
    V = P.covariance(4, 5, t)[np.ix_(keep, keep)]
    z, X, Vi = y.ravel()[keep], np.ones((19, 1)), np.linalg.inv(V)
    A = X.T @ Vi @ X
    Q = Vi - Vi @ X @ np.linalg.inv(A) @ X.T @ Vi
    direct = -0.5 * (np.linalg.slogdet(V)[1] + np.linalg.slogdet(A)[1] + 18 * np.log(z @ Q @ z))
    assert P.reml(y, t) == pytest.approx(direct)
    assert P.reml(3 * y + 7, t) == pytest.approx(P.reml(y, t) - 18 * np.log(3))


def test_learning_finds_the_truth(rng):
    truth = (0.85, 0.3, 0.2)
    root = np.linalg.cholesky(P.covariance(12, 16, truth))
    maps = [(root @ rng.normal(size=192)).reshape(12, 16) for _ in range(3)]
    q = P.learn(maps, draws=300, rng=rng)
    assert np.abs(q.mean() - truth).max() < 0.13
    one = P.learn(maps[0], draws=300, rng=rng)
    width = [np.diff(p.interval("rho_row"))[0] for p in (q, one)]
    assert width[0] < width[1]
    theta, w = q.thin(8, rng)
    assert theta.shape == (8, 3) and w.sum() == pytest.approx(1)


def test_pair_variance_known_value(rng):
    M = P.kernel(4, 6, (1e-6, 1e-6, 1e-6), BLOCK)[None]
    assert P.pair_variance(P.random_blocks(BLOCK, 6, rng), M, 6) == pytest.approx(2 / 4, rel=1e-3)


def test_robust_design_has_small_regret(rng):
    theta = [(0.9, 0.2, 0.1), (0.2, 0.9, 0.1)]
    for worst in (False, True):
        r = P.robust_design(4, 6, BLOCK, 6, theta, worst=worst, starts=3, rng=rng)
        assert all(sorted(r["design"][BLOCK == b]) == list(range(6)) for b in range(4))
        assert r["regret"].max() < 0.1
    random = P.random_blocks(BLOCK, 6, rng)
    M = np.stack([P.kernel(4, 6, t, BLOCK) for t in theta])
    assert P.pair_variance(r["design"], M, 6).mean() < P.pair_variance(random, M, 6).mean()


def test_expected_precision(rng):
    d = P.random_blocks(BLOCK, 6, rng).reshape(4, 6)
    e = P.expected_precision(d, BLOCK, 6, P.Prior(), 100, rng)
    assert e["low"] < e["median"] < e["high"] < 0.6


@pytest.mark.parametrize(
    "text",
    [
        "neighbouring plots in a row are not very alike",  # was read as 85% alike
        "plots in a column are not strongly correlated",
        "in a row the likeness is not gone after 8 plots",
        "neighbours in a row are at least 60% alike",  # was read as 39% to 74%
        "in a column neighbours are less than 40% alike",
    ],
)
def test_sentences_that_would_be_misread_are_refused(text):
    with pytest.raises(P.NotUnderstood, match="without 'not'|a range"):
        P.parse(text)


@pytest.mark.parametrize(
    "text,parameter,values",
    [
        ("neighbours in a row are 80% alike, range 60% to 90%", "rho_row", (0.8, 0.6, 0.9)),
        ("neighbours in a row are 80% alike (60% to 90% range)", "rho_row", (0.8, 0.6, 0.9)),
        ("plots along a row are 80% alike, 60 to 90%", "rho_row", (0.8, 0.6, 0.9)),
        ("neighbours across columns are 70% alike, 50% to 80%", "rho_row", (0.7, 0.5, 0.8)),
        ("across the rows plots are 70% alike, 50% to 80%", "rho_col", (0.7, 0.5, 0.8)),
        ("in a range neighbours are 70% alike, 50% to 80%", "rho_col", (0.7, 0.5, 0.8)),
        ("in a row the correlation is 0.8, 0.6 to 0.9", "rho_row", (0.8, 0.6, 0.9)),
        ("noise that neighbours do not share is 30%, 20% to 45%", "nugget", (0.3, 0.2, 0.45)),
    ],
)
def test_directions_ranges_and_decimals(text, parameter, values):
    (b,) = P.parse(text)
    assert b.parameter == parameter
    assert (b.centre, b.low, b.high) == pytest.approx(values)


def test_numbers_in_words_and_not_at_all():
    a, b = (
        P.parse(f"plots {x} apart in a row are half as alike as neighbours")[0]
        for x in ("3", "three")
    )
    assert (a.centre, a.low, a.high) == (b.centre, b.low, b.high)
    assert P.parse("neighbours in a row are not at all alike")[0].centre < 0.05
