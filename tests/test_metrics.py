"""Metrics on cases with known answers."""
import numpy as np

from icwm.eval.metrics import (
    bootstrap,
    cluster_sums,
    effect_metrics,
    growth_rate,
    rank_agreement,
    rank_agreement_bootstrap,
    relative_effect_error,
)


def _case(rng, M=50, H=6, D=4):
    tf = rng.normal(size=(M, H, D))
    tc = tf + rng.normal(size=(M, H, D))
    return tf, tc, np.ones(D)


def test_perfect_model(rng):
    tf, tc, std = _case(rng)
    m = effect_metrics(tf, tc, tf, tc, std)
    assert np.all(m["e_f"] == 0) and np.all(m["e_cf"] == 0) and np.all(m["e_eff"] == 0)
    np.testing.assert_allclose(m["cos"], 1.0)
    np.testing.assert_allclose(m["sign"], 1.0)


def test_model_that_ignores_the_action_has_ree_exactly_one(rng):
    tf, tc, std = _case(rng)
    m = effect_metrics(tf, tf, tf, tc, std)            # perfect forecast, zero predicted effect
    assert np.all(m["e_f"] == 0)
    np.testing.assert_allclose(relative_effect_error(m["e_eff"], m["n_eff"]), 1.0)
    assert np.all(m["n_eff_hat"] == 0)


def test_shared_forecast_error_cancels_in_the_effect(rng):
    tf, tc, std = _case(rng)
    bias = rng.normal(size=tf.shape)
    m = effect_metrics(tf + bias, tc + bias, tf, tc, std)
    assert np.all(m["e_f"] > 0)                         # the forecast is wrong ...
    np.testing.assert_allclose(m["e_eff"], 0, atol=1e-12)   # ... but the response is exactly right


def test_gain_and_direction(rng):
    tf, tc, std = _case(rng)
    d = tc - tf
    double = effect_metrics(tf, tf + 2 * d, tf, tc, std)
    np.testing.assert_allclose(double["n_eff_hat"] / double["n_eff"], 2.0)
    np.testing.assert_allclose(double["cos"], 1.0)
    np.testing.assert_allclose(relative_effect_error(double["e_eff"], double["n_eff"]), 1.0)
    flipped = effect_metrics(tf, tf - d, tf, tc, std)
    np.testing.assert_allclose(flipped["cos"], -1.0)
    np.testing.assert_allclose(flipped["sign"], 0.0)
    np.testing.assert_allclose(relative_effect_error(flipped["e_eff"], flipped["n_eff"]), 2.0)


def test_normalisation_by_training_std(rng):
    tf, tc, _ = _case(rng)
    std = np.array([1.0, 10.0, 100.0, 0.1])
    a = effect_metrics(tf * std, tc * std, tf * std + std, tc * std, std)
    np.testing.assert_allclose(a["e_f"], 1.0)           # an error of one std in every dim is nRMSE 1


def test_growth_rate_recovers_exponent():
    h = np.arange(1, 21)
    assert abs(growth_rate(0.01 * np.exp(0.3 * h)) - 0.3) < 1e-10


def test_bootstrap_interval_covers_known_mean():
    hits = 0
    for rep in range(40):
        r = np.random.default_rng(rep)
        x = r.normal(1.0, 1.0, size=(3, 200))            # 3 seeds x 200 trajectories
        sums = {"x": x, "n": np.ones_like(x)}
        b = bootstrap(lambda x, n: x.sum() / n.sum(), sums, n_boot=300, seed=rep, resample_seeds=False)
        hits += b["lo"] <= 1.0 <= b["hi"]
        assert abs(b["value"] - x.mean()) < 1e-12
    assert hits >= 33                                    # nominal 95%; 33/40 leaves room for chance


def test_cluster_sums():
    x = np.arange(12, dtype=float).reshape(2, 6)
    out = cluster_sums(x, np.array([0, 0, 1, 1, 2, 2]), 3)
    np.testing.assert_allclose(out, [[1, 5, 9], [13, 17, 21]])


def test_rank_agreement_extremes():
    a = np.array([1.0, 2.0, 3.0, 4.0])
    assert rank_agreement(a, 10 * a)["kendall"] == 1.0
    assert rank_agreement(a, -a)["spearman"] == -1.0
    assert np.isnan(rank_agreement(a[:2], a[:2])["kendall"])


def test_rank_agreement_bootstrap_separated_models():
    rng = np.random.default_rng(0)
    J, S, C = 4, 3, 100
    level = np.array([1.0, 2.0, 3.0, 4.0])[:, None, None]
    a = {"x": level + 0.05 * rng.normal(size=(J, S, C)), "n": np.ones((J, S, C))}
    b = {"x": -level + 0.05 * rng.normal(size=(J, S, C)), "n": np.ones((J, S, C))}
    mean = lambda x, n: x / n  # noqa: E731
    same = rank_agreement_bootstrap(a, a, mean, mean, n_boot=50)
    opp = rank_agreement_bootstrap(a, b, mean, mean, n_boot=50)
    assert same["kendall"] == 1.0 and same["kendall_lo"] == 1.0
    assert opp["kendall"] == -1.0 and opp["kendall_hi"] == -1.0


def test_magnitude_bins_groups_clipped_values():
    from icwm.analysis.stats import _magnitude_bins
    rng = np.random.default_rng(0)
    nominal = np.repeat([0.25, 0.5, 1.0, 2.0, 4.0], 200)
    clipped = rng.uniform(0.3, 3.9, 150)
    mags = np.concatenate([nominal, clipped])
    bins = _magnitude_bins(mags)
    assert len(bins) == 5
    assert sum(int(sel.sum()) for _, sel in bins) == len(mags)
    centers = [float(lab) for lab, _ in bins]
    assert centers == sorted(centers)
