"""Forecast and counterfactual metrics, bootstrap confidence intervals, rank agreement.

Notation (docs/novelty_and_positioning.md, section 3).  From the branch state at step
t0 the factual actions ``a`` give the true future ``s`` and the model's ``s_hat``; the
intervened actions ``a'`` give ``s'`` and ``s_hat'``.  All errors are measured after
dividing each observation dimension by its training standard deviation.

    forecast error            E_F(h)  = || s_hat(h)  - s(h)  ||
    counterfactual error      E_CF(h) = || s_hat'(h) - s'(h) ||
    true / predicted effect   D(h) = s'(h) - s(h),   D_hat(h) = s_hat'(h) - s_hat(h)
    effect error              E_D(h)  = || D_hat(h) - D(h) ||
    relative effect error     REE     = sqrt( sum E_D^2 / sum ||D||^2 )      (ratio of sums)
    direction                 cos(D_hat, D);  sign agreement over dims with |D| > tau
    gain                      ||D_hat|| / ||D||

``||x||`` is the root-mean-square over observation dimensions.  A model that ignores the
action (persistence) has D_hat = 0, hence REE = 1 exactly: REE >= 1 means the model's
predicted response is no better than predicting no response at all.
"""
from __future__ import annotations

from typing import Callable

import numpy as np
from scipy import stats


def rms(x: np.ndarray, axis: int = -1) -> np.ndarray:
    return np.sqrt(np.mean(np.square(x), axis=axis))


def effect_metrics(pred_f: np.ndarray, pred_cf: np.ndarray, true_f: np.ndarray, true_cf: np.ndarray,
                   obs_std: np.ndarray, sign_tau: float = 0.02) -> dict[str, np.ndarray]:
    """Per-sample, per-lead-time metrics.  Inputs ``[M, H, D]`` in physical units; outputs ``[M, H]``."""
    pf, pc, tf, tc = (np.asarray(x, dtype=np.float64) / obs_std for x in (pred_f, pred_cf, true_f, true_cf))
    d_true, d_pred = tc - tf, pc - pf
    n_true, n_pred = rms(d_true), rms(d_pred)
    dot = np.mean(d_true * d_pred, axis=-1)
    with np.errstate(invalid="ignore", divide="ignore"):
        cos = np.where((n_true > 0) & (n_pred > 0), dot / (n_true * n_pred), np.nan)
        big = np.abs(d_true) > sign_tau
        agree = np.sign(d_pred) == np.sign(d_true)
        sign = np.where(big.sum(-1) > 0, (agree & big).sum(-1) / np.maximum(big.sum(-1), 1), np.nan)
    return {"e_f": rms(pf - tf), "e_cf": rms(pc - tc), "e_eff": rms(d_pred - d_true), "n_eff": n_true,
            "n_eff_hat": n_pred, "cos": cos, "sign": sign}


def relative_effect_error(e_eff: np.ndarray, n_eff: np.ndarray, axis=None) -> np.ndarray:
    """Ratio-of-sums REE; robust to samples whose true effect is tiny."""
    return np.sqrt(np.sum(np.square(e_eff), axis=axis) / np.sum(np.square(n_eff), axis=axis))


def growth_rate(err_h: np.ndarray, dt: float = 1.0) -> float:
    """Least-squares slope of log(error) against lead time (per control step by default)."""
    h = np.arange(1, len(err_h) + 1) * dt
    ok = np.isfinite(err_h) & (err_h > 0)
    if ok.sum() < 3:
        return float("nan")
    return float(np.polyfit(h[ok], np.log(err_h[ok]), 1)[0])


# ---------------------------------------------------------------------------------------
# Bootstrap over seeds and trajectories
# ---------------------------------------------------------------------------------------
def cluster_sums(x: np.ndarray, cluster: np.ndarray, n_clusters: int) -> np.ndarray:
    """Sum ``x[..., M, *rest]`` (sample axis = ``x.ndim - rest`` given by cluster length) per cluster.

    ``x`` has the sample axis at position 1 (``[S, M, ...]``); returns ``[S, C, ...]``.
    NaNs are treated as missing (zero contribution).
    """
    x = np.nan_to_num(np.asarray(x, dtype=np.float64), nan=0.0)
    out = np.zeros((x.shape[0], n_clusters) + x.shape[2:])
    np.add.at(out, (slice(None), cluster), x)
    return out


def bootstrap(stat: Callable[..., np.ndarray], sums: dict[str, np.ndarray], n_boot: int = 2000, seed: int = 0,
              level: float = 0.95, resample_seeds: bool = True) -> dict:
    """Two-level bootstrap.  ``sums[name]`` is ``[S, C, ...]`` (seeds x trajectory clusters).

    ``stat(**totals)`` receives each array summed over the resampled seeds and
    clusters and returns a scalar or vector.  Returns the point estimate on the
    full data and percentile confidence limits.
    """
    rng = np.random.default_rng(seed)
    first = next(iter(sums.values()))
    S, C = first.shape[:2]
    point = np.asarray(stat(**{k: v.sum((0, 1)) for k, v in sums.items()}), dtype=np.float64)
    reps = np.empty((n_boot,) + point.shape)
    for b in range(n_boot):
        si = rng.integers(0, S, S) if (resample_seeds and S > 1) else np.arange(S)
        ci = rng.integers(0, C, C)
        reps[b] = stat(**{k: v[si][:, ci].sum((0, 1)) for k, v in sums.items()})
    lo, hi = np.nanquantile(reps, [(1 - level) / 2, 1 - (1 - level) / 2], axis=0)
    return {"value": point, "lo": lo, "hi": hi, "n_seeds": S, "n_clusters": C}


def mean_ci_over_seeds(values: np.ndarray, level: float = 0.95) -> dict:
    """Mean and t-interval over seeds for per-seed scalars (used where trajectories are not paired)."""
    v = np.asarray(values, dtype=np.float64)
    v = v[np.isfinite(v)]
    if len(v) == 0:
        return {"value": float("nan"), "lo": float("nan"), "hi": float("nan"), "n": 0}
    m = float(v.mean())
    if len(v) < 2:
        return {"value": m, "lo": float("nan"), "hi": float("nan"), "n": int(len(v))}
    half = float(stats.t.ppf(0.5 + level / 2, len(v) - 1) * v.std(ddof=1) / np.sqrt(len(v)))
    return {"value": m, "lo": m - half, "hi": m + half, "n": int(len(v))}


# ---------------------------------------------------------------------------------------
# Rank agreement between two ways of scoring models
# ---------------------------------------------------------------------------------------
def rank_agreement(a: np.ndarray, b: np.ndarray) -> dict:
    """Kendall tau-b and Spearman rho between two score vectors (one entry per model)."""
    a, b = np.asarray(a, float), np.asarray(b, float)
    ok = np.isfinite(a) & np.isfinite(b)
    if ok.sum() < 3 or np.ptp(a[ok]) == 0 or np.ptp(b[ok]) == 0:
        return {"kendall": float("nan"), "spearman": float("nan"), "n": int(ok.sum())}
    return {"kendall": float(stats.kendalltau(a[ok], b[ok]).statistic),
            "spearman": float(stats.spearmanr(a[ok], b[ok]).statistic), "n": int(ok.sum())}


def rank_agreement_bootstrap(sums_a: np.ndarray, sums_b: np.ndarray, stat_a: Callable, stat_b: Callable,
                             n_boot: int = 2000, seed: int = 0, level: float = 0.95) -> dict:
    """Bootstrap CI for the rank agreement of J models scored two ways on shared test trajectories.

    ``sums_a``/``sums_b`` are dicts of ``[J, S, C, ...]`` cluster sums; ``stat_*`` map
    totals (summed over seeds and clusters) to one score per model.  Trajectories are
    resampled jointly for all models (they are the same test trajectories); seeds are
    resampled independently per model.
    """
    rng = np.random.default_rng(seed)
    J, S, C = next(iter(sums_a.values())).shape[:3]

    def scores(sums, stat, si, ci):
        out = np.empty(J)
        for j in range(J):
            out[j] = stat(**{k: v[j][si[j]][:, ci].sum((0, 1)) for k, v in sums.items()})
        return out
    full_s, full_c = np.tile(np.arange(S), (J, 1)), np.arange(C)
    a0, b0 = scores(sums_a, stat_a, full_s, full_c), scores(sums_b, stat_b, full_s, full_c)
    point = rank_agreement(a0, b0)
    taus, rhos = [], []
    for _ in range(n_boot):
        si = rng.integers(0, S, (J, S)) if S > 1 else full_s
        ci = rng.integers(0, C, C)
        r = rank_agreement(scores(sums_a, stat_a, si, ci), scores(sums_b, stat_b, si, ci))
        taus.append(r["kendall"])
        rhos.append(r["spearman"])
    q = [(1 - level) / 2, 1 - (1 - level) / 2]
    return {"kendall": point["kendall"], "kendall_lo": float(np.nanquantile(taus, q[0])),
            "kendall_hi": float(np.nanquantile(taus, q[1])), "spearman": point["spearman"],
            "spearman_lo": float(np.nanquantile(rhos, q[0])), "spearman_hi": float(np.nanquantile(rhos, q[1])),
            "scores_a": a0.tolist(), "scores_b": b0.tolist(), "n_models": J}
