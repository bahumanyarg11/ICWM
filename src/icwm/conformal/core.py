"""Conformal calibration of multi-step rollouts.

Tube construction (docs/novelty_and_positioning.md, section 5).  For a rollout with
errors ``e[h, d] = |s_hat[h, d] - s[h, d]|`` and a positive scale ``sigma[h, d]`` the
nonconformity score is the worst scaled error over the horizon and the dimensions of
interest,

    R = max_{h, d} e[h, d] / sigma[h, d].

With ``q`` the ceil((n+1)(1-alpha))/n empirical quantile of n calibration scores, the
tube ``|s[h, d] - s_hat[h, d]| <= q * sigma[h, d]`` holds *simultaneously for all h, d*
with probability >= 1 - alpha for a rollout exchangeable with the calibration rollouts
(Vovk et al.; Lindemann et al. 2023; Cleaveland et al. 2024).  That guarantee does not
cover action sequences chosen by a planner; :func:`ltt_select` gives one that does, by
calibrating the whole plan-then-replay pipeline (Angelopoulos et al., Learn-then-Test).
"""
from __future__ import annotations

import numpy as np
from scipy import stats


def conformal_quantile(scores: np.ndarray, alpha: float, weights: np.ndarray | None = None,
                       test_weight: float | None = None) -> float:
    """Finite-sample (1 - alpha) split-conformal quantile; ``inf`` if n is too small.

    With ``weights`` (likelihood ratios test/calibration) this is the weighted quantile
    of Tibshirani et al. (2019), with ``test_weight`` the weight of the test point.
    """
    s = np.asarray(scores, dtype=np.float64)
    n = len(s)
    if n == 0:
        return float("inf")
    if weights is None:
        k = int(np.ceil((n + 1) * (1 - alpha)))
        return float(np.sort(s)[k - 1]) if k <= n else float("inf")
    w = np.asarray(weights, dtype=np.float64)
    wt = float(np.max(w)) if test_weight is None else float(test_weight)
    order = np.argsort(s)
    p = np.cumsum(w[order]) / (w.sum() + wt)
    idx = np.searchsorted(p, 1 - alpha, side="left")
    return float(s[order][idx]) if idx < n else float("inf")


def tube_scores(err: np.ndarray, sigma: np.ndarray, dims: np.ndarray | None = None) -> np.ndarray:
    """``R_i = max_{h, d in dims} |err[i, h, d]| / sigma[i or 1, h, d]``."""
    r = np.abs(err) / sigma
    if dims is not None:
        r = r[..., dims]
    return r.reshape(len(err), -1).max(1)


def horizon_scale(err: np.ndarray, alpha: float, floor: float = 1e-9) -> np.ndarray:
    """Per-(lead time, dimension) scale: the (1 - alpha) quantile of |error| on a fitting set.

    Normalising by it lets one scalar quantile produce a tube whose width follows the
    growth of the error along the rollout.
    """
    return np.maximum(np.quantile(np.abs(err), 1 - alpha, axis=0), floor)


def coverage(err: np.ndarray, radius: np.ndarray, dims: np.ndarray | None = None) -> dict:
    """Empirical simultaneous coverage of tubes ``|err| <= radius`` and their mean width."""
    inside = np.abs(err) <= radius
    if dims is not None:
        inside, radius = inside[..., dims], np.broadcast_to(radius, err.shape)[..., dims]
    traj = inside.reshape(len(err), -1).all(1)
    return {"coverage": float(traj.mean()), "pointwise": float(inside.mean()),
            "n": int(len(err)), "covered": traj}


def binomial_pvalue(failures: int, n: int, alpha: float) -> float:
    """p-value of H0: risk > alpha given ``failures`` out of ``n`` (exact binomial tail)."""
    return float(stats.binom.cdf(failures, n, alpha))


def ltt_select(lambdas: np.ndarray, failures: np.ndarray, n: int, alpha: float, delta: float) -> dict:
    """Learn-then-Test with fixed-sequence testing over a grid ordered from most to least conservative.

    ``failures[j]`` counts calibration tasks on which the pipeline run with ``lambdas[j]``
    failed (true trajectory left the tube).  Going from the largest lambda downward, a
    lambda is certified while its binomial p-value is <= delta; the search stops at the
    first failure.  With probability >= 1 - delta over the calibration tasks, every
    certified lambda has risk <= alpha on new tasks drawn like the calibration tasks,
    *including the planner's reaction to that lambda*.  Returns the smallest certified
    lambda (``None`` if not even the largest is certified).
    """
    order = np.argsort(-np.asarray(lambdas, dtype=np.float64))
    certified, pvals = [], {}
    for j in order:
        p = binomial_pvalue(int(failures[j]), n, alpha)
        pvals[float(lambdas[j])] = p
        if p <= delta:
            certified.append(float(lambdas[j]))
        else:
            break
    return {"lambda": (min(certified) if certified else None), "certified": certified, "pvalues": pvals,
            "n": int(n), "alpha": alpha, "delta": delta}


def ltt_certify_set(failures: np.ndarray, n: int, alpha: float, delta: float) -> dict:
    """Learn-then-Test with a Bonferroni correction over an arbitrary finite set of pipelines.

    Fixed-sequence testing needs the risk to fall along a known order.  A family of planners
    indexed by several knobs (margin size, action box, ...) has no such order, and too much
    pessimism can raise the risk again (an infeasible tightened problem).  Bonferroni needs no
    structure: candidate j is certified if its binomial p-value is <= delta / m.  With
    probability >= 1 - delta every certified candidate has risk <= alpha simultaneously, so
    *any* rule may pick among them, e.g. the lowest calibration cost.
    """
    f = np.asarray(failures, dtype=int)
    p = np.array([binomial_pvalue(int(k), n, alpha) for k in f])
    return {"pvalues": p, "certified": p <= delta / max(1, len(f)), "n": int(n), "alpha": alpha, "delta": delta,
            "level": delta / max(1, len(f))}


def selection_adjusted_alpha(alpha: float, n_candidates: int) -> float:
    """Level that keeps coverage >= 1 - alpha for the best of ``n_candidates`` i.i.d. draws
    from the calibration action distribution (union bound; valid for random shooting)."""
    return alpha / max(1, int(n_candidates))
