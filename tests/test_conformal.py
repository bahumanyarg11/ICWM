"""Conformal calibration: finite-sample quantile, coverage on synthetic data, selection, LTT."""
import numpy as np

from icwm.conformal.core import (binomial_pvalue, conformal_quantile, coverage, horizon_scale, ltt_select,
                                 selection_adjusted_alpha, tube_scores)


def test_quantile_is_the_finite_sample_one():
    s = np.arange(1, 10, dtype=float)                   # n = 9
    assert conformal_quantile(s, 0.2) == 8.0            # ceil(10 * 0.8) = 8th smallest
    assert conformal_quantile(s, 0.1) == 9.0
    assert conformal_quantile(s, 0.05) == float("inf")  # needs n >= 19
    assert conformal_quantile(np.array([]), 0.1) == float("inf")


def test_weighted_quantile_reduces_to_unweighted_for_equal_weights():
    rng = np.random.default_rng(0)
    s = rng.exponential(size=200)
    assert conformal_quantile(s, 0.1, np.ones(200), 1.0) == conformal_quantile(s, 0.1)
    # shifting weight towards large scores can only increase the quantile
    assert conformal_quantile(s, 0.1, 1 + 5 * (s > np.median(s)), 6.0) >= conformal_quantile(s, 0.1)


def test_marginal_coverage_on_exchangeable_scores():
    """Average coverage over many calibration draws is >= 1 - alpha (and close to it)."""
    rng = np.random.default_rng(1)
    alpha, n, cov = 0.1, 60, []
    for _ in range(400):
        cal, test = rng.lognormal(size=n), rng.lognormal(size=200)
        cov.append(np.mean(test <= conformal_quantile(cal, alpha)))
    assert 1 - alpha - 0.01 <= np.mean(cov) <= 1 - alpha + 0.03


def test_simultaneous_tube_coverage_on_synthetic_rollouts():
    """Random-walk 'model errors' growing with lead time: the tube holds for whole trajectories."""
    rng = np.random.default_rng(2)
    alpha, H, D = 0.1, 25, 3

    def errors(n):
        return np.cumsum(rng.normal(size=(n, H, D)) * np.array([1.0, 0.1, 10.0]), axis=1)
    covs = []
    for _ in range(60):
        fit, cal, test = errors(200), errors(200), errors(500)
        sigma = horizon_scale(fit, alpha)
        q = conformal_quantile(tube_scores(cal, sigma), alpha)
        c = coverage(test, q * sigma)
        covs.append(c["coverage"])
        assert c["pointwise"] >= c["coverage"]
        assert q >= 1.0                                 # simultaneous coverage needs more than the pointwise width
    assert 1 - alpha - 0.015 <= np.mean(covs) <= 1 - alpha + 0.04
    # restricting to a subset of dims can only help
    assert coverage(test, q * sigma, np.array([0]))["coverage"] >= c["coverage"]


def test_selection_breaks_plain_coverage_and_the_union_bound_restores_it():
    """Pick the worst of N exchangeable candidates (an adversarial 'planner'): plain split-CP
    under-covers, the selection-adjusted level does not."""
    rng = np.random.default_rng(3)
    alpha, n_cand, n_cal = 0.1, 16, 2000
    plain, adjusted = [], []
    for _ in range(300):
        cal = rng.exponential(size=n_cal)
        cand = rng.exponential(size=n_cand)
        chosen = cand.max()                             # selection correlated with the error
        plain.append(chosen <= conformal_quantile(cal, alpha))
        adjusted.append(chosen <= conformal_quantile(cal, selection_adjusted_alpha(alpha, n_cand)))
    assert np.mean(plain) < 0.5
    assert np.mean(adjusted) >= 1 - alpha


def test_ltt_fixed_sequence():
    lambdas = np.array([1.0, 2.0, 3.0, 4.0])
    # failures out of n=100 at each lambda; risk target 0.1, delta 0.1
    sel = ltt_select(lambdas, np.array([30, 9, 3, 0]), 100, alpha=0.1, delta=0.1)
    assert sel["lambda"] == 3.0 and sel["certified"] == [4.0, 3.0]      # 9/100 is not significantly below 0.1
    sel = ltt_select(lambdas, np.array([0, 0, 30, 0]), 100, 0.1, 0.1)
    assert sel["lambda"] == 4.0                          # stops at the first failure even if smaller ones look fine
    assert ltt_select(lambdas, np.array([0, 0, 0, 0]), 10, 0.1, 0.1)["lambda"] is None   # n too small to certify
    assert abs(binomial_pvalue(0, 22, 0.1) - 0.9 ** 22) < 1e-12


def test_ltt_controls_risk_under_a_reactive_pipeline():
    """Pipeline whose failure probability depends on lambda: the selected lambda violates the
    risk level in at most ~delta of the calibration draws."""
    rng = np.random.default_rng(4)
    lambdas = np.array([0.5, 1.0, 1.5, 2.0, 3.0])
    risk = np.array([0.5, 0.2, 0.12, 0.06, 0.01])       # true risk at each lambda
    alpha, delta, n, bad = 0.1, 0.1, 150, 0
    for _ in range(400):
        fails = rng.binomial(n, risk)
        sel = ltt_select(lambdas, fails, n, alpha, delta)
        if sel["lambda"] is not None and risk[list(lambdas).index(sel["lambda"])] > alpha:
            bad += 1
    assert bad / 400 <= delta
