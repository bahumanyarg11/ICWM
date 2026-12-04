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


def test_tail_share_flags_a_dominating_branch():
    from icwm.analysis.stats import tail_share
    e = np.ones(1000)
    assert abs(tail_share(e) - 0.01) < 1e-12
    e[3] = 1e9                      # one diverging branch
    assert tail_share(e) > 0.999
    assert tail_share(np.zeros(5)) == 0.0


def test_profile_std_floor_only_touches_pinned_profile_cells():
    from icwm.data.dataset import Normalizer, Split
    rng = np.random.default_rng(0)
    obs = rng.normal(size=(40, 11, 6)) * np.array([2.0, 1.0, 1e-4, 1.0, 1e-4, 3.0])   # cells 0-2 are a profile
    z = np.zeros(0)
    sp = Split("train", np.arange(40), np.zeros(40), obs, np.zeros((40, 10, 1)), z, z, z, z, z, z,
               np.zeros((0, 1, 1)), np.zeros((0, 1, 6)))
    meta = {"sim": {"act_low": [-1.0], "act_high": [1.0], "obs_spec": {"profiles": {"p": [0, 3]}}}}
    plain, floored = Normalizer.fit(sp, meta), Normalizer.fit(sp, meta, 0.05)
    assert np.allclose(plain.obs_std[[0, 1, 3, 4, 5]], floored.obs_std[[0, 1, 3, 4, 5]])   # scalars and live cells untouched
    rms = np.sqrt(np.mean(plain.obs_std[:3] ** 2))
    assert np.isclose(floored.obs_std[2], 0.05 * rms) and floored.obs_std[2] > 100 * plain.obs_std[2]


def test_bonferroni_certification_needs_no_order():
    from icwm.conformal.core import binomial_pvalue, ltt_certify_set
    # risk is not monotone along the grid: the middle candidate is bad, both ends are good
    r = ltt_certify_set(np.array([2, 40, 1, 12]), n=250, alpha=0.1, delta=0.1)
    assert r["certified"].tolist() == [True, False, True, binomial_pvalue(12, 250, 0.1) <= 0.025]
    assert np.isclose(r["level"], 0.025)
    assert not ltt_certify_set(np.array([3]), n=20, alpha=0.1, delta=0.1)["certified"][0]   # too few tasks to certify
