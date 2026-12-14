"""Every number that can appear in the paper is computed here (and only here)."""
from __future__ import annotations

import numpy as np

from icwm.analysis.load import CATEGORIES
from icwm.eval.metrics import bootstrap, cluster_sums, growth_rate, rank_agreement_bootstrap


def _j(x):
    """numpy -> plain python for the manifest."""
    if isinstance(x, dict):
        return {k: _j(v) for k, v in x.items()}
    if isinstance(x, np.ndarray):
        return x.tolist()
    if isinstance(x, np.generic):
        return x.item()
    return x


def _ratio(num, den):
    return np.sqrt(num / np.maximum(den, 1e-300))


def _clusters(traj: np.ndarray):
    ids, idx = np.unique(traj, return_inverse=True)
    return ids, idx, len(ids)


# -----------------------------------------------------------------------------------------------
# Forecast / counterfactual statistics
# -----------------------------------------------------------------------------------------------
def cf_sums(rec: dict) -> dict:
    """Per-seed, per-trajectory sums of squares for one model, by branch category."""
    ids, idx, C = _clusters(rec["traj"])
    out = {"ids": ids, "C": C}
    masks = {name: fn(rec) for name, fn in CATEGORIES.items()}
    out["masks"] = masks
    S, _, H = rec["e_f"].shape
    for name, mk in masks.items():
        if not mk.any():
            continue
        idx_m = idx[mk]
        cos_m = rec["cos"][:, mk]
        sign_m = rec["sign"][:, mk]
        cnt_c = np.bincount(idx_m, minlength=C).astype(np.float64)
        s = {
            "f2": cluster_sums(rec["e_f"][:, mk] ** 2, idx_m, C),
            "cf2": cluster_sums(rec["e_cf"][:, mk] ** 2, idx_m, C),
            "eff2": cluster_sums(rec["e_eff"][:, mk] ** 2, idx_m, C),
            "n2": cluster_sums(rec["n_eff"][:, mk] ** 2, idx_m, C),
            "nh2": cluster_sums(rec["n_eff_hat"][:, mk] ** 2, idx_m, C),
            "cos": cluster_sums(cos_m, idx_m, C),
            "cos_n": cluster_sums(np.isfinite(cos_m).astype(np.float64), idx_m, C),
            "sign": cluster_sums(sign_m, idx_m, C),
            "sign_n": cluster_sums(np.isfinite(sign_m).astype(np.float64), idx_m, C),
            "cnt": np.broadcast_to(cnt_c[None, :, None], (S, C, H)).copy(),
        }
        assert s["f2"].shape[-1] == H
        out[name] = s
    return out


def _magnitude_bins(mags: np.ndarray) -> list[tuple[str, np.ndarray]]:
    """Group applied intervention magnitudes into dose-response levels.

    When actuator clipping creates hundreds of near-duplicate applied sizes, bin
    around the dominant nominal levels (geometric midpoints) and label each bin
    by its mean applied magnitude.
    """
    vals, cnts = np.unique(np.round(mags, 3), return_counts=True)
    if len(vals) <= 12:
        return [(f"{lv:g}", np.abs(mags - lv) < 5e-4) for lv in vals]
    modes = np.sort(vals[(vals > 0) & (cnts >= max(10, 0.05 * len(mags)))])
    if len(modes) >= 2:
        edges = np.sqrt(modes[:-1] * modes[1:])
        bid = np.searchsorted(edges, mags)
        out = []
        for b in range(len(modes)):
            sel = bid == b
            if sel.any():
                out.append((f"{float(mags[sel].mean()):.3g}", sel))
        return out
    edges = np.unique(np.quantile(mags, np.linspace(0.0, 1.0, 6)))
    out = []
    for b in range(len(edges) - 1):
        sel = (mags >= edges[b]) & (mags <= edges[b + 1] if b == len(edges) - 2 else mags < edges[b + 1])
        if sel.any():
            out.append((f"{float(mags[sel].mean()):.3g}", sel))
    return out


def tail_share(energy: np.ndarray, frac: float = 0.01) -> float:
    """Fraction of ``energy.sum()`` held by the largest ``frac`` of the entries (at least one)."""
    e = np.sort(np.asarray(energy, dtype=np.float64))[::-1]
    tot = e.sum()
    return float(e[:max(1, int(np.ceil(frac * len(e))))].sum() / tot) if tot > 0 else 0.0


def cf_stats(cf: dict, n_boot: int, dt: float) -> dict:
    """Headline forecast / counterfactual numbers per model with bootstrap CIs."""
    res = {}
    for m, rec in cf.items():
        sums = cf_sums(rec)
        S, _, H = rec["e_f"].shape
        r: dict = {"n_seeds": len(rec["seeds"]), "n_trajectories": sums["C"],
                   "n_params": rec["info"][0].get("n_params"),
                   "train_seconds": float(np.mean([i.get("train_seconds", np.nan) for i in rec["info"]])),
                   "val_nrmse": float(np.mean([i.get("best_val", np.nan) for i in rec["info"]]))}
        base = sums.get("seq_train") or next(v for k, v in sums.items() if k in CATEGORIES)
        # ordinary held-out forecasting: factual continuations at the branch points
        fs = {"f2": base["f2"], "cnt": base["cnt"]}
        r["forecast"] = bootstrap(lambda f2, cnt: _ratio(f2, cnt), {"f2": base["f2"].sum(-1), "cnt": base["cnt"].sum(-1)}, n_boot)
        r["forecast_h"] = bootstrap(lambda f2, cnt: _ratio(f2, cnt), fs, n_boot)
        r["forecast_h1"] = bootstrap(lambda f2, cnt: _ratio(f2, cnt), {"f2": base["f2"][..., 0], "cnt": base["cnt"][..., 0]}, n_boot)
        r["forecast_growth"] = growth_rate(np.asarray(r["forecast_h"]["value"]), 1.0)
        for name in CATEGORIES:
            if name not in sums:
                continue
            s = sums[name]
            c = {}
            c["cf"] = bootstrap(lambda cf2, cnt: _ratio(cf2, cnt), {"cf2": s["cf2"].sum(-1), "cnt": s["cnt"].sum(-1)}, n_boot)
            c["cf_h"] = bootstrap(lambda cf2, cnt: _ratio(cf2, cnt), {"cf2": s["cf2"], "cnt": s["cnt"]}, n_boot)
            c["ree"] = bootstrap(lambda eff2, n2: _ratio(eff2, n2), {"eff2": s["eff2"].sum(-1), "n2": s["n2"].sum(-1)}, n_boot)
            c["ree_h"] = bootstrap(lambda eff2, n2: _ratio(eff2, n2), {"eff2": s["eff2"], "n2": s["n2"]}, n_boot)
            c["gain"] = bootstrap(lambda nh2, n2: _ratio(nh2, n2), {"nh2": s["nh2"].sum(-1), "n2": s["n2"].sum(-1)}, n_boot)
            c["cos"] = bootstrap(lambda cos, cos_n: cos / max(cos_n, 1.0),
                                 {"cos": s["cos"].sum(-1), "cos_n": s["cos_n"].sum(-1)}, n_boot)
            c["sign"] = bootstrap(lambda sign, sign_n: sign / max(sign_n, 1.0),
                                  {"sign": s["sign"].sum(-1), "sign_n": s["sign_n"].sum(-1)}, n_boot)
            c["effect_size"] = float(_ratio(s["n2"].sum(), s["cnt"].sum()))
            # share of the true-effect energy carried by the largest 1 % of branches (model-independent):
            # near 1 means a handful of branches decide every ratio-of-sums number in this category
            c["effect_top1pct_share"] = tail_share((rec["n_eff"][0][sums["masks"][name]] ** 2).sum(-1))
            c["cf_growth"] = growth_rate(np.asarray(c["cf_h"]["value"]), 1.0)
            c["n_branches"] = int(sums["masks"][name].sum())
            r[name] = c
        # dose-response: by intervention size
        idx, C = np.unique(rec["traj"], return_inverse=True)[1], sums["C"]
        eff2_sum = (rec["e_eff"] ** 2).sum(-1)
        n2_sum = (rec["n_eff"] ** 2).sum(-1)
        nh2_sum = (rec["n_eff_hat"] ** 2).sum(-1)
        cf2_sum = (rec["e_cf"] ** 2).sum(-1)
        for name in ("single", "step"):
            mk = sums["masks"][name]
            if not mk.any():
                continue
            mk_idx = np.flatnonzero(mk)
            mags = np.abs(rec["mag"][mk_idx])
            by = {}
            for label, sel in _magnitude_bins(mags):
                rows = mk_idx[sel]
                idx_r = idx[rows]
                s2 = {"eff2": cluster_sums(eff2_sum[:, rows], idx_r, C),
                      "n2": cluster_sums(n2_sum[:, rows], idx_r, C),
                      "nh2": cluster_sums(nh2_sum[:, rows], idx_r, C)}
                by[label] = {"ree": bootstrap(lambda eff2, n2: _ratio(eff2, n2), {"eff2": s2["eff2"], "n2": s2["n2"]}, n_boot),
                             "gain": bootstrap(lambda nh2, n2: _ratio(nh2, n2), {"nh2": s2["nh2"], "n2": s2["n2"]}, n_boot),
                             "n": int(len(rows))}
            r[name]["by_magnitude"] = by
        # distance from the training data (all branches pooled, quartile bins of the kNN distance)
        knn = rec["knn"].mean(0) if rec["knn"].ndim == 2 else rec["knn"]
        edges = np.quantile(knn, [0, 0.25, 0.5, 0.75, 1.0])
        bins = []
        for b in range(4):
            sel = (knn >= edges[b]) & (knn <= edges[b + 1] if b == 3 else knn < edges[b + 1])
            idx_r = idx[sel]
            cnt_r = np.broadcast_to(np.bincount(idx_r, minlength=C).astype(np.float64)[None, :] * H, (S, C)).copy()
            s2 = {"eff2": cluster_sums(eff2_sum[:, sel], idx_r, C), "n2": cluster_sums(n2_sum[:, sel], idx_r, C),
                  "cf2": cluster_sums(cf2_sum[:, sel], idx_r, C), "cnt": cnt_r}
            bins.append({"knn_lo": float(edges[b]), "knn_hi": float(edges[b + 1]),
                         "ree": bootstrap(lambda eff2, n2: _ratio(eff2, n2), {"eff2": s2["eff2"], "n2": s2["n2"]}, n_boot),
                         "cf": bootstrap(lambda cf2, cnt: _ratio(cf2, cnt), {"cf2": s2["cf2"], "cnt": s2["cnt"]}, n_boot)})
        r["by_distance"] = bins
        if "kv_true" in rec:    # does the model order the alternative actions at a branch point correctly?
            r["ranking"] = action_ranking(rec, idx, C, n_boot)
        if "leak_pre" in rec:   # causality probe: predicted "effect" before the intervention happens
            r["acausal_leak"] = float(np.mean(rec["leak_pre"]))
            post = float(np.mean(rec["leak_post"]))
            r["acausal_ratio"] = float(np.mean(rec["leak_pre"]) / post) if post > 0 else 0.0
        res[m] = r
    return res


def action_ranking(rec: dict, idx: np.ndarray, C: int, n_boot: int) -> dict:
    """Decision-relevant counterfactual accuracy: at each branch point the alternative action
    sequences are ranked by their effect on the first key variable at the end of the horizon.
    Reports the Spearman correlation between predicted and true ranking and how often the
    model picks the alternative with the largest true effect."""
    from scipy.stats import rankdata
    true = rec["kv_true"][0, :, -1, 0] if rec["kv_true"].ndim == 4 else rec["kv_true"][:, -1, 0]
    pred = rec["kv_pred"][:, :, -1, 0]                                   # [S, M]
    key = rec["traj"].astype(np.int64) * 100000 + rec["t0"].astype(np.int64)
    _, group = np.unique(key, return_inverse=True)
    order = np.argsort(group, kind="mergesort")
    _, starts = np.unique(group[order], return_index=True)
    rho, top, cl = [], [], []
    for m in np.split(order, starts[1:]):
        if len(m) < 3 or np.ptp(true[m]) == 0:
            continue
        rt = rankdata(true[m])
        rp = rankdata(pred[:, m], axis=1)
        with np.errstate(invalid="ignore", divide="ignore"):
            c = ((rp - rp.mean(1, keepdims=True)) * (rt - rt.mean())).sum(1) / np.sqrt(
                ((rp - rp.mean(1, keepdims=True)) ** 2).sum(1) * ((rt - rt.mean()) ** 2).sum())
        rho.append(np.nan_to_num(c))                                     # constant prediction: no ranking skill
        top.append((pred[:, m].argmax(1) == true[m].argmax()).astype(float))
        cl.append(idx[m[0]])
    if not rho:
        return {}
    rho, top, cl = np.stack(rho, 1), np.stack(top, 1), np.array(cl)       # [S, G]
    sums = {"rho": cluster_sums(rho, cl, C), "top": cluster_sums(top, cl, C), "n": cluster_sums(np.ones_like(rho), cl, C)}
    return {"spearman": bootstrap(lambda rho, top, n: rho / max(n, 1.0), sums, n_boot),
            "top1": bootstrap(lambda rho, top, n: top / max(n, 1.0), sums, n_boot),
            "n_points": int(rho.shape[1]), "candidates": int(np.bincount(group).max())}


# -----------------------------------------------------------------------------------------------
# Planning statistics
# -----------------------------------------------------------------------------------------------
def plan_arrays(plan: dict, viol_tol: float = 0.1) -> dict:
    """Fill simulator failures, find the best known plan per task, attach regret terms.

    A plan counts as violating a constraint when its worst violation exceeds ``viol_tol`` in the
    constraint's own scale (default: a tenth of the scale, e.g. 0.1 % power for a 1 % scale).
    Constraints are penalties, so planners graze them; counting any positive value would call a
    1e-5 overshoot a violation.  The size of the worst violation is reported alongside.

    A plan on which the simulator fails is scored as the factual programme of its task (normalised regret 1) and
    counted as a violation.  That score does not depend on which planners were run, so means stay comparable between
    an experiment and its sweeps; failures are also reported on their own (``fail``, ``viol_done``)."""
    orc = plan["oracle"]
    stack = [orc["J"][None]]
    for m in plan["models"].values():
        for v in m["variants"].values():
            stack.append(v["J_true"])
    allJ = np.concatenate(stack)                                   # [*, N]
    worst = np.nanmax(np.where(np.isfinite(allJ), allJ, np.nan), axis=0)
    J_star = np.nanmin(np.where(np.isfinite(allJ), allJ, np.nan), axis=0)
    worst = np.where(np.isfinite(orc["J_factual"]), np.maximum(orc["J_factual"], J_star), worst)   # the failure score
    out = {"J_star": J_star, "J_oracle": orc["J"], "J_factual": orc["J_factual"], "worst": worst, "models": {}}
    for mname, m in plan["models"].items():
        mo = {}
        for vname, v in m["variants"].items():
            fail = ~np.isfinite(v["J_true"])
            Jt = np.where(fail, worst[None], v["J_true"])          # a failed simulation scores as the factual programme
            a = {"J_true": Jt, "J_model": v["J_model"], "regret": Jt - J_star[None],
                 "viol": ((v["viol_true"] > viol_tol) | fail).astype(float), "fail": fail.astype(float),
                 "viol_done": ((v["viol_true"] > viol_tol) & ~fail).astype(float),   # completed plans that violate
                 "viol_size": np.where(fail, np.nan, v["viol_true"]),
                 "gap": Jt - v["J_model"],                          # optimism at the model's own plan
                 "bias_oracle": orc["J"][None] - m["at_oracle"]["J_model"],   # model error at a plan it did not choose
                 "opt": v["J_model"] - m["at_oracle"]["J_model"],   # <= 0 if the planner optimised the model well
                 "regret_oracle": Jt - orc["J"][None],
                 "cost_true": np.where(fail, np.nan, v["cost_true"]), "pred_err": v["pred_err"]}
            if "covered" in v:
                a["covered"] = v["covered"]
                a["radius"] = v["radius"]
                a["cert"] = (Jt <= v["J_pess"] + 1e-9).astype(float)
            mo[vname] = a
        out["models"][mname] = mo
    return out


def plan_stats(plan: dict, n_boot: int, viol_tol: float = 0.1) -> dict:
    if not plan or not plan.get("models"):
        return {}
    arr = plan_arrays(plan, viol_tol)
    N = len(arr["J_star"])
    denom_all = np.maximum(arr["J_factual"] - arr["J_star"], 0.0)
    res: dict = {"n_tasks": N, "oracle": {"J": float(np.nanmean(arr["J_oracle"])), "J_star": float(np.nanmean(arr["J_star"])),
                                           "J_factual": float(np.nanmean(arr["J_factual"])),
                                           "oracle_is_best": float(np.mean(arr["J_oracle"] <= arr["J_star"] + 1e-12))},
                 "viol_tol": viol_tol, "models": {}, "pooled": {}}
    res["oracle"]["viol_rate"] = float(np.mean(plan["oracle"]["viol"] > viol_tol))
    res["oracle"]["factual_viol_rate"] = float(np.mean(plan["oracle"]["viol_factual"] > viol_tol))

    def summarise(a: dict, none: dict | None) -> dict:
        S = a["J_true"].shape[0]
        one = np.ones_like(a["J_true"])
        d = np.broadcast_to(denom_all, a["J_true"].shape)
        r = {"n_seeds": S}
        for k in ("J_true", "J_model", "regret", "gap", "bias_oracle", "opt", "regret_oracle", "viol", "viol_done", "fail",
                  "pred_err"):
            r[k] = bootstrap(lambda x, n: x.sum() / n.sum(), {"x": a[k], "n": one}, n_boot)
        r["median_regret_oracle"] = float(np.median(a["regret_oracle"]))
        r["norm_regret"] = bootstrap(lambda x, d: x.sum() / max(d.sum(), 1e-300), {"x": a["regret"], "d": d}, n_boot)
        r["median_regret"] = float(np.median(a["regret"]))
        r["viol_size"] = float(np.nanmean(a["viol_size"])) if "viol_size" in a else float("nan")
        r["median_gap"] = float(np.median(a["gap"]))
        r["frac_optimistic"] = float(np.mean(a["gap"] > 0))
        if "covered" in a:
            r["plan_coverage"] = bootstrap(lambda x, n: x.sum() / n.sum(), {"x": a["covered"], "n": one}, n_boot)
            r["certificate_valid"] = bootstrap(lambda x, n: x.sum() / n.sum(), {"x": a["cert"], "n": one}, n_boot)
            r["radius"] = float(np.mean(a["radius"]))
        if none is not None and none["regret"].shape == a["regret"].shape:
            r["recovered"] = bootstrap(lambda x, y: 1.0 - x.sum() / max(y.sum(), 1e-300),
                                       {"x": a["regret"], "y": none["regret"]}, n_boot)
            r["viol_change"] = bootstrap(lambda x, y, n: (x.sum() - y.sum()) / n.sum(),
                                         {"x": a["viol"], "y": none["viol"], "n": one}, n_boot)
        return r

    for mname, mo in arr["models"].items():
        res["models"][mname] = {v: summarise(a, mo.get("none")) for v, a in mo.items()}
        for v, r in res["models"][mname].items():       # selection variants: on how many seeds was a candidate certified
            flags = [s["variants"].get(v, {}).get("ltt", {}).get("is_certified") for s in plan["models"][mname]["summary"]]
            if any(f is not None for f in flags):
                r["certified_rate"] = float(np.mean([bool(f) for f in flags]))
    # pooled over learned models: (model, seed) pairs play the role of seeds
    variants = sorted({v for mo in arr["models"].values() for v in mo})
    keys = ("J_true", "J_model", "regret", "gap", "bias_oracle", "opt", "regret_oracle", "viol", "viol_done", "fail",
            "pred_err", "covered", "radius", "cert", "viol_size")
    for v in variants:
        have = [m for m, mo in arr["models"].items() if v in mo and "none" in mo]
        if not have:
            continue
        cat = {k: np.concatenate([arr["models"][m][v][k] for m in have]) for k in keys if all(k in arr["models"][m][v] for m in have)}
        none = {k: np.concatenate([arr["models"][m]["none"][k] for m in have]) for k in ("regret", "viol")}
        res["pooled"][v] = {**summarise(cat, none), "models": have, "n_models_total": len(arr["models"])}
        rates = [res["models"][m][v]["certified_rate"] for m in have if "certified_rate" in res["models"][m][v]]
        if rates:
            res["pooled"][v]["certified_rate"] = float(np.mean(rates))
    return res


def mpc_stats(plan: dict, n_boot: int, viol_tol: float = 0.1) -> dict:
    if not plan or not plan.get("models"):
        return {}
    out = {}
    for mname, m in plan["models"].items():
        for v, a in m["mpc"].items():
            fail = ~np.isfinite(a["J_true"])
            fact = np.asarray(plan["oracle"]["J_factual"])[: fail.shape[1]]      # closed loop runs on the first tasks
            fill = np.nanmax(np.where(fail, np.nan, a["J_true"])) if (~fail).any() else np.nan
            J = np.where(fail, np.where(np.isfinite(fact), fact, fill)[None], a["J_true"])   # as in plan_arrays
            one = np.ones_like(J)
            out.setdefault(mname, {})[v] = {
                "J_true": bootstrap(lambda x, n: x.sum() / n.sum(), {"x": J, "n": one}, n_boot),
                "viol": bootstrap(lambda x, n: x.sum() / n.sum(), {"x": ((a["viol_true"] > viol_tol) | fail).astype(float), "n": one}, n_boot),
                "fail": float(fail.mean()), "median_J": float(np.median(J)),
                "n_tasks": int(J.shape[1])}
    return out


def coverage_stats(plan: dict, alpha: float) -> dict:
    """Empirical tube coverage: random programmes (in / out of the training box) vs. the planner's own plans."""
    if not plan or not plan.get("models"):
        return {}
    out = {"target": 1 - alpha, "models": {}}
    for mname, m in plan["models"].items():
        rec: dict = {"open_loop": {}, "plans": {}}
        for kind in m["summary"][0].get("open_loop", {}):
            rec["open_loop"][kind] = {k: float(np.mean([s["open_loop"][kind][k] for s in m["summary"] if k in s["open_loop"][kind]]))
                                      for k in ("coverage_train", "coverage_ood", "width_train", "width_ood", "q")
                                      if any(k in s["open_loop"][kind] for s in m["summary"])}
        for v, a in m["variants"].items():
            if "covered" in a:
                rec["plans"][v] = {"coverage": float(np.mean(a["covered"])), "n": int(a["covered"].size)}
        rec["selected"] = {v: [s["variants"].get(v, {}).get("ltt", {}).get("lambda") for s in m["summary"]]
                           for v in m["summary"][0]["variants"] if "ltt" in m["summary"][0]["variants"][v]}
        rec["status"] = {v: [s["variants"].get(v, {}).get("status") for s in m["summary"]]
                         for v in m["summary"][0]["variants"] if any(s["variants"].get(v, {}).get("status") for s in m["summary"])}
        out["models"][mname] = rec
    return out


# -----------------------------------------------------------------------------------------------
# Does forecast accuracy rank models the way intervention accuracy and control do?
# -----------------------------------------------------------------------------------------------
def rank_stats(cf: dict, plan: dict, n_boot: int, viol_tol: float = 0.1) -> dict:
    models = [m for m in cf]
    if len(models) < 3:
        return {"note": "fewer than three models: rank agreement undefined"}
    S = min(len(cf[m]["seeds"]) for m in models)
    sums = {m: cf_sums({**cf[m], **{k: cf[m][k][:S] for k in ("e_f", "e_cf", "e_eff", "n_eff", "n_eff_hat", "cos", "sign")}})
            for m in models}
    ids = sums[models[0]]["ids"]

    def J(cat, key):
        return np.stack([sums[m][cat][key] for m in models])
    base = "seq_train" if all("seq_train" in sums[m] for m in models) else next(k for k in CATEGORIES if k in sums[models[0]])
    A = {"f2": J(base, "f2").sum(-1), "cnt": J(base, "cnt").sum(-1)}
    fa = lambda f2, cnt: _ratio(f2, cnt)  # noqa: E731
    out = {"models": models, "n_seeds": S, "pairs": {}}
    for cat in CATEGORIES:
        if not all(cat in sums[m] for m in models):
            continue
        B = {"eff2": J(cat, "eff2").sum(-1), "n2": J(cat, "n2").sum(-1)}
        out["pairs"][f"forecast_vs_ree_{cat}"] = rank_agreement_bootstrap(A, B, fa, lambda eff2, n2: _ratio(eff2, n2), n_boot)
        Bc = {"cf2": J(cat, "cf2").sum(-1), "cnt": J(cat, "cnt").sum(-1)}
        out["pairs"][f"forecast_vs_cf_{cat}"] = rank_agreement_bootstrap(A, Bc, fa, lambda cf2, cnt: _ratio(cf2, cnt), n_boot)
    if plan and plan.get("models"):
        arr = plan_arrays(plan, viol_tol)
        pm = [m for m in models if m in arr["models"] and "none" in arr["models"][m]]
        if len(pm) >= 3:
            Sp = min(S, min(arr["models"][m]["none"]["regret"].shape[0] for m in pm))
            task_traj = next(iter(plan["models"].values()))["variants"]["none"]["traj"][0]
            col = np.searchsorted(ids, task_traj)
            C = len(ids)

            def scatter(key):
                out_ = np.zeros((len(pm), Sp, C))
                for j, m in enumerate(pm):
                    out_[j][:, col] = arr["models"][m]["none"][key][:Sp]
                return out_
            cnt = np.zeros((len(pm), Sp, C))
            cnt[:, :, col] = 1.0
            Ap = {"f2": np.stack([sums[m][base]["f2"][:Sp].sum(-1) for m in pm]),
                  "cnt": np.stack([sums[m][base]["cnt"][:Sp].sum(-1) for m in pm])}
            Bree = None
            for cat in ("seq_ood", "step", "single", "seq_train"):
                if all(cat in sums[m] for m in pm):
                    Bree = {"eff2": np.stack([sums[m][cat]["eff2"][:Sp].sum(-1) for m in pm]),
                            "n2": np.stack([sums[m][cat]["n2"][:Sp].sum(-1) for m in pm])}
                    ree_cat = cat
                    break
            mean = lambda x, n: x / max(n, 1.0)  # noqa: E731
            for key in ("regret", "gap", "viol"):
                Bp = {"x": scatter(key), "n": cnt}
                r = rank_agreement_bootstrap(Ap, Bp, fa, mean, n_boot)
                r["models"] = pm
                out["pairs"][f"forecast_vs_plan_{key}"] = r
                if Bree is not None:
                    r2 = rank_agreement_bootstrap(Bree, Bp, lambda eff2, n2: _ratio(eff2, n2), mean, n_boot)
                    r2["models"] = pm
                    out["pairs"][f"ree_{ree_cat}_vs_plan_{key}"] = r2
    return out


def search_stats(search: dict) -> dict:
    out = {}
    for m, s in search.items():
        final = s["curves"][..., -1]                                # [S, n_states, n_methods]
        r = {"budget": int(s["budgets"][-1]), "methods": s["methods"], "n_states": int(final.shape[1]),
             "mean_random_error": float(np.nanmean(s["mean_random"]))}
        for i, name in enumerate(s["methods"]):
            r[name] = {"max_error": float(np.nanmean(final[..., i])),
                       "ratio_vs_random": float(np.nanmean(final[..., i] / final[..., 0])),
                       "frac_beats_random": float(np.nanmean(final[..., i] > final[..., 0])),
                       "curve": np.nanmean(s["curves"][..., i, :], axis=(0, 1)).tolist()}
        r["budgets"] = s["budgets"].tolist()
        out[m] = r
    return out
