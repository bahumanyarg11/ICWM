"""One command from raw results to every table (LaTeX), figure (vector PDF) and the manifest.

    icwm analyze -c configs/reactor/main.yaml configs/torax/main.yaml configs/sweeps/*.yaml

Output layout (default ``<root>/results``)::

    manifest.json                 every number, with CI, provenance and the config hashes
    <experiment>/tables/*.tex     <experiment>/figures/*.pdf
    sweeps/tables/*.tex           sweeps/figures/*.pdf

Nothing is typed by hand: the tables are generated from the same dictionary that is
written to the manifest.  Runs of a config with ``smoke: true`` are stamped as such in
every table caption and figure, and go to ``results_smoke`` unless ``--out`` is given.
"""
from __future__ import annotations

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

from icwm import paths  # noqa: E402
from icwm.analysis import stats as S  # noqa: E402
from icwm.analysis.load import CATEGORIES, load_cf, load_plan, load_search  # noqa: E402
from icwm.utils.config import config_hash, expand_variants, load_raw  # noqa: E402
from icwm.utils.io import atomic_write_text, provenance, read_json, write_json  # noqa: E402

MODEL_LABEL = {"persistence": "Persistence", "linear": "Linear (DMDc)", "mlp_ms": "MLP (multi-step)",
               "koopman": "Deep Koopman", "pe_mlp": "Prob. ensemble MLP", "pe_gru": "Prob. ensemble GRU",
               "rssm": "RSSM (Dreamer)", "transformer": "Transformer", "tno": "Neural operator (time)",
               "fno": "Neural operator (space)"}
VARIANT_LABEL = {"none": "No pessimism", "box": "Training action box", "ens_mean": "Ensemble mean",
                 "mopo": "Disagreement penalty (MOPO)", "morel": "Disagreement cut-off (MOReL)",
                 "cp_const": "Conformal tube, fixed width", "cp_ens": "Conformal tube, disagreement-scaled",
                 "cp_knn": "Conformal tube, distance-scaled", "cp_ens_weighted": "Weighted conformal tube", "cp_ens_horizon": "Conformal trust horizon",
                 "cp_ens_ltt": "Planner-in-the-loop tube (disagreement)", "cp_const_ltt": "Planner-in-the-loop tube (fixed)",
                 "cs_ens": "Constraint margin, open-loop", "cs_sel": "Certified selection (margin $\\times$ box)",
                 "rs_none": "Programme shooting", "rs_cp_select": "Programme shooting + selection-adjusted tube"}
CAT_LABEL = {"single": "single-step", "step": "sustained", "seq_train": "new sequence (in range)",
             "seq_ood": "new sequence (out of range)"}
plt.rcParams.update({"font.size": 8, "axes.spines.top": False, "axes.spines.right": False, "legend.frameon": False,
                     "pdf.fonttype": 42, "figure.dpi": 150, "savefig.bbox": "tight"})
_CMAP = plt.get_cmap("tab10")


def _color(models: list[str]) -> dict:
    order = list(MODEL_LABEL)
    return {m: _CMAP(order.index(m) % 10 if m in order else (len(order) + i) % 10) for i, m in enumerate(models)}


def _lab(m: str) -> str:
    return MODEL_LABEL.get(m, m.replace("_", r"\_"))


def _tex(s: str) -> str:
    return s.replace("_", r"\_")


def fmt(st, digits: int = 3, ci: bool = True) -> str:
    """``value [lo, hi]`` from a bootstrap dict (or a bare number)."""
    if st is None:
        return "--"
    if not isinstance(st, dict):
        return "--" if (st is None or not np.isfinite(st)) else f"{st:.{digits}g}"
    v = np.asarray(st["value"]).item()
    if not np.isfinite(v):
        return "--"
    out = f"{v:.{digits}g}"
    lo, hi = np.asarray(st.get("lo", np.nan)).item(), np.asarray(st.get("hi", np.nan)).item()
    if ci and np.isfinite(lo) and np.isfinite(hi):
        out += rf" {{\scriptsize[{lo:.{digits}g}, {hi:.{digits}g}]}}"
    return out


def table(path: Path, caption: str, label: str, header: list[str], rows: list[list[str]], smoke: bool,
          align: str | None = None) -> None:
    if smoke:
        caption = r"\textbf{SMOKE TEST: plumbing check, not a result.} " + caption
    align = align or ("l" + "r" * (len(header) - 1))
    body = [r"\begin{table}[t]", r"\centering\small", rf"\caption{{{caption}}}", rf"\label{{{label}}}",
            rf"\begin{{tabular}}{{{align}}}", r"\toprule", " & ".join(header) + r" \\", r"\midrule"]
    body += [" & ".join(r) + r" \\" for r in rows]
    body += [r"\bottomrule", r"\end{tabular}", r"\end{table}", ""]
    atomic_write_text(path, "\n".join(body))


def savefig(fig, path: Path, smoke: bool) -> None:
    if smoke:
        fig.text(0.5, 0.5, "SMOKE TEST - NOT A RESULT", ha="center", va="center", fontsize=18, color="red",
                 alpha=0.25, rotation=20)
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path)
    plt.close(fig)


# -----------------------------------------------------------------------------------------------
# Tables
# -----------------------------------------------------------------------------------------------
def write_tables(res: dict, out: Path, name: str, smoke: bool) -> None:
    T = out / "tables"
    cf, pl, rk, sr, cov = res.get("cf", {}), res.get("plan", {}), res.get("rank", {}), res.get("search", {}), res.get("coverage", {})
    tname = _tex(name)
    if cf:
        cats = [c for c in CATEGORIES if any(c in cf[m] for m in cf)]
        rows = [[_lab(m), f"{cf[m]['n_params'] or 0:,}", fmt(cf[m]["forecast"])] +
                [fmt(cf[m].get(c, {}).get("ree")) for c in cats] +
                [fmt(cf[m].get("step", cf[m].get(cats[0], {})).get("sign"), 2)] for m in cf]
        table(T / "tab_models.tex",
              f"Forecast error and relative effect error (REE) by intervention type, {tname}. Forecast: normalised RMSE of "
              "held-out factual rollouts. REE $=1$ is the error of a model that ignores the intervention. "
              "Sign: fraction of responding variables whose direction of change is predicted correctly. "
              "Brackets: 95\\% bootstrap intervals over seeds and test trajectories.",
              f"tab:models:{name}", ["Model", "Params", "Forecast"] + [f"REE {CAT_LABEL[c]}" for c in cats] + ["Sign"], rows, smoke)
        rows = [[_lab(m), fmt(cf[m]["forecast_h1"]), fmt(cf[m]["forecast_growth"]) ] +
                [x for c in cats for x in (fmt(cf[m].get(c, {}).get("cf")), fmt(cf[m].get(c, {}).get("gain"), 2),
                                           fmt(cf[m].get(c, {}).get("cos"), 2))] for m in cf]
        table(T / "tab_models_detail.tex",
              f"Detail for {tname}: one-step forecast error, log-growth rate of forecast error per step, and per "
              "intervention type the counterfactual error (CF), response gain $\\|\\hat\\Delta\\|/\\|\\Delta\\|$ and cosine "
              "between predicted and true effect.", f"tab:models_detail:{name}",
              ["Model", "1-step", "Growth"] + [f"{h} {CAT_LABEL[c]}" for c in cats for h in ("CF", "Gain", "Cos")], rows, smoke)
        rows = [[_lab(m), fmt(cf[m]["train_seconds"], 3), fmt(cf[m]["val_nrmse"]), fmt(cf[m].get("acausal_ratio"), 2),
                 fmt(cf[m].get("ranking", {}).get("spearman"), 2), fmt(cf[m].get("ranking", {}).get("top1"), 2)] for m in cf]
        table(T / "tab_compute.tex", f"Measured training time per seed [s], validation error, the causality probe "
              f"(predicted effect before the intervention relative to after; 0 for causal models) and action ranking "
              f"(agreement between predicted and true ordering of the alternative actions at a branch point by their "
              f"effect on the first key variable: Spearman $\\rho$ and top-1 match), {tname}.",
              f"tab:compute:{name}", ["Model", "Train [s]", "Val nRMSE", "Acausal ratio", r"Rank $\rho$", "Top-1"], rows, smoke)
    if rk.get("pairs"):
        rows = []
        for k, r in rk["pairs"].items():
            rows.append([_tex(k.replace("_vs_", " vs ")), str(r["n_models"]),
                         fmt({"value": r["kendall"], "lo": r["kendall_lo"], "hi": r["kendall_hi"]}, 2),
                         fmt({"value": r["spearman"], "lo": r["spearman_lo"], "hi": r["spearman_hi"]}, 2)])
        table(T / "tab_rank.tex", f"Agreement between model rankings, {tname}: Kendall $\\tau_b$ and Spearman $\\rho$ "
              "between two scores across architectures (1 = identical ranking). 95\\% bootstrap intervals.",
              f"tab:rank:{name}", ["Scores compared", "Models", r"Kendall $\tau$", r"Spearman $\rho$"], rows, smoke)
    if pl.get("models"):
        rows = []
        for m, mv in pl["models"].items():
            if "none" not in mv:
                continue
            a = mv["none"]
            rows.append([_lab(m), fmt(a["J_model"]), fmt(a["J_true"]), fmt(a["gap"]), fmt(a["bias_oracle"]), fmt(a["opt"]),
                         fmt(a["regret_oracle"]), fmt(a.get("median_regret_oracle")), fmt(a["norm_regret"], 2),
                         fmt(a["viol"], 2), fmt(a["fail"], 2)])
        table(T / "tab_planning.tex",
              f"Planning inside each model and replaying in the simulator, {tname} ({pl['n_tasks']} tasks). "
              "$\\hat J$: objective the model predicts for its own plan; $J$: objective in the simulator. "
              "Regret vs. the oracle plan $=$ Gap $-$ Bias $+$ Opt exactly, with Gap $=J-\\hat J$ at the model's plan "
              "(exploitation), Bias the same quantity at the oracle's plan (ordinary model error) and Opt "
              "$=\\hat J(\\text{model plan})-\\hat J(\\text{oracle plan})$. Norm.: regret relative to the factual programme. "
              f"Viol.: fraction of plans whose worst constraint violation exceeds {pl['viol_tol']:g} of the constraint scale "
              f"(oracle: {pl['oracle']['viol_rate']:.2f}). Fail: fraction of plans on which the simulator did not "
              "complete; such a plan is scored as the factual programme of its task and counted in Viol. Median: median "
              "regret over tasks and seeds, which a few failed plans do not move.",
              f"tab:planning:{name}",
              ["Model", r"$\hat J$", "$J$", "Gap", "Bias", "Opt", "Regret", "Median", "Norm.", "Viol.", "Fail"], rows, smoke)
        rows = []
        for v, a in pl["pooled"].items():
            rows.append([VARIANT_LABEL.get(v, _tex(v)), fmt(a["regret"]), fmt(a.get("median_regret")), fmt(a["norm_regret"], 2),
                         fmt(a.get("recovered"), 2), fmt(a["viol"], 2), fmt(a.get("viol_done"), 2), fmt(a["fail"], 2),
                         fmt(a["gap"]), fmt(a.get("plan_coverage"), 2), fmt(a.get("certificate_valid"), 2),
                         "--" if a.get("certified_rate") is None else f"{a['certified_rate']:.2f}",
                         f"{len(a['models'])}/{a.get('n_models_total', len(a['models']))}"])
        table(T / "tab_fix.tex",
              f"Planner variants pooled over learned models, {tname}. Regret here is measured against the best plan known "
              "for each task (the oracle's or any planner's, whichever is lower in the simulator), so it is slightly "
              "larger than the regret against the oracle plan in the planning table. Median: median regret over tasks, "
              "seeds and models. Fail: fraction of plans on which the simulator did not complete; such a plan is scored as "
              "the factual programme of its task. Viol. counts failed plans and completed plans that break a constraint "
              "(the quantity the selection certifies); Constr. counts the completed ones only, so Viol. $=$ Constr. $+$ "
              "Fail. Recovered: fraction of the regret of the "
              "unconstrained planner that the variant removes. Coverage: fraction of plans whose true trajectory stays "
              "inside the conformal tube (for a constraint margin: no constraint under-predicted by more than the margin). "
              "Cert.: fraction of plans whose true objective is below the pessimistic bound. Both are shown only for "
              "planners that target them; certified selection targets the violation rate. "
              "Selected: fraction of (model, seed) runs in which the selection certified a candidate; the other runs use "
              "the candidate with the fewest calibration violations and are included in every column. Models: learned "
              "models pooled in the row (a planner that produced no plan for a model on some seed is not pooled for it).",
              f"tab:fix:{name}", ["Planner", "Regret", "Median", "Norm.", "Recovered", "Viol.", "Constr.", "Fail", "Gap",
                                  "Coverage", "Cert.", "Selected", "Models"],
              rows, smoke)
        rows = []
        for m, mv in pl["models"].items():
            for v, a in mv.items():
                rows.append([_lab(m), VARIANT_LABEL.get(v, _tex(v)), fmt(a["regret"]), fmt(a.get("median_regret")),
                             fmt(a["viol"], 2), fmt(a.get("viol_done"), 2), fmt(a["fail"], 2), fmt(a["gap"]),
                             fmt(a.get("recovered"), 2), fmt(a.get("plan_coverage"), 2)])
        table(T / "tab_fix_per_model.tex", f"Planner variants per model, {tname}. Regret is measured against the "
              "best plan known for each task; Coverage is shown only for planners that target it. Fail: fraction "
              "of plans on which the simulator did not complete (scored as the factual programme); Viol. $=$ Constr. $+$ Fail, "
              "with Constr. the completed plans that break a constraint.", f"tab:fix_per_model:{name}",
              ["Model", "Planner", "Regret", "Median", "Viol.", "Constr.", "Fail", "Gap", "Recovered", "Coverage"], rows, smoke,
              "llrrrrrrrr")
    if cov.get("models"):
        rows = []
        for m, r in cov["models"].items():
            for kind, o in r["open_loop"].items():
                plans = "; ".join(f"{_tex(v)}: {p['coverage']:.2f}" for v, p in r["plans"].items() if kind in v)
                rows.append([_lab(m), kind, fmt(o.get("coverage_train"), 2), fmt(o.get("coverage_ood"), 2),
                             fmt(o.get("width_train"), 2), plans or "--"])
        table(T / "tab_coverage.tex",
              f"Empirical coverage of rollout tubes at target {cov['target']:.2f}, {tname}: on random programmes inside "
              "and outside the training action range, and on the planner's own plans (by variant).",
              f"tab:coverage:{name}", ["Model", "Scale", "Random, in range", "Random, out of range", "Width", "Planner plans"],
              rows, smoke, "llrrrl")
    if res.get("mpc"):
        rows = [[_lab(m), VARIANT_LABEL.get(v, _tex(v)), fmt(a["J_true"]), fmt(a.get("median_J")), fmt(a["viol"], 2),
                 fmt(a.get("fail"), 2), str(a["n_tasks"])] for m, mv in res["mpc"].items() for v, a in mv.items()]
        table(T / "tab_mpc.tex", f"Closed-loop (receding-horizon) control with re-planning from the true state, {tname}. "
              "Median: median $J$ over tasks and seeds. Fail: fraction of runs on which the simulator did not complete; "
              "such a run is scored as the factual programme of its task and counted in Viol.",
              f"tab:mpc:{name}", ["Model", "Planner", "$J$", "Median", "Viol.", "Fail", "Tasks"], rows, smoke, "llrrrrr")
    if sr:
        methods = next(iter(sr.values()))["methods"]
        rows = [[_lab(m), fmt(r["mean_random_error"])] + [fmt(r[k]["max_error"]) for k in methods if k in r] +
                [fmt(r[k]["ratio_vs_random"], 3) for k in methods[1:] if k in r] for m, r in sr.items()]
        table(T / "tab_search.tex",
              f"Worst-case model error found with a budget of {next(iter(sr.values()))['budget']} simulator rollouts per state, "
              f"{tname}: typical error of a random programme, the maximum found by each method (mean over seeds and "
              "start states), and its ratio to the maximum found by random testing. The ratio is taken per seed and "
              "start state and then averaged, so it is not the ratio of the two columns.", f"tab:search:{name}",
              ["Model", "Typical"] + [f"max {_tex(k)}" for k in methods] + [f"{_tex(k)} / random" for k in methods[1:]], rows, smoke)


# -----------------------------------------------------------------------------------------------
# Figures
# -----------------------------------------------------------------------------------------------
def write_figures(res: dict, raw: dict, out: Path, name: str, smoke: bool) -> None:
    Fd = out / "figures"
    cf, pl, sr, cov = res.get("cf", {}), res.get("plan", {}), res.get("search", {}), res.get("coverage", {})
    if cf:
        col = _color(list(cf))
        cats = [c for c in CATEGORIES if any(c in cf[m] for m in cf)]
        # F1: forecast error against relative effect error, one point per (model, seed)
        fig, axes = plt.subplots(1, len(cats), figsize=(2.6 * len(cats), 2.5), squeeze=False)
        for ax, c in zip(axes[0], cats):
            for m, rec in raw["cf"].items():
                mk = CATEGORIES[c](rec)
                base = CATEGORIES["seq_train"](rec) if CATEGORIES["seq_train"](rec).any() else mk
                x = np.sqrt((rec["e_f"][:, base] ** 2).mean((1, 2)))
                y = np.sqrt((rec["e_eff"][:, mk] ** 2).sum((1, 2)) / (rec["n_eff"][:, mk] ** 2).sum((1, 2)))
                ax.scatter(x, y, s=14, color=col[m], label=MODEL_LABEL.get(m, m))
            ax.axhline(1.0, color="0.6", lw=0.6, ls=":")
            ax.set(xscale="log", yscale="log", xlabel="forecast nRMSE", title=CAT_LABEL[c])
        axes[0][0].set_ylabel("relative effect error")
        axes[0][-1].legend(loc="center left", bbox_to_anchor=(1.02, 0.5))
        savefig(fig, Fd / "fig_forecast_vs_effect.pdf", smoke)
        # F2: growth with lead time
        fig, axes = plt.subplots(1, 3, figsize=(8.4, 2.5))
        for m in cf:
            h = np.arange(1, len(cf[m]["forecast_h"]["value"]) + 1)
            axes[0].plot(h, cf[m]["forecast_h"]["value"], color=col[m], label=MODEL_LABEL.get(m, m))
            axes[0].fill_between(h, cf[m]["forecast_h"]["lo"], cf[m]["forecast_h"]["hi"], color=col[m], alpha=0.15, lw=0)
            for ax, c in ((axes[1], "seq_ood"), (axes[2], "step")):
                if c in cf[m]:
                    key = "cf_h" if c == "seq_ood" else "ree_h"
                    ax.plot(h, cf[m][c][key]["value"], color=col[m])
                    ax.fill_between(h, cf[m][c][key]["lo"], cf[m][c][key]["hi"], color=col[m], alpha=0.15, lw=0)
        axes[0].set(yscale="log", xlabel="lead time [steps]", ylabel="nRMSE", title="held-out forecast")
        axes[1].set(yscale="log", xlabel="lead time [steps]", title="untried sequence (out of range)")
        axes[2].set(yscale="log", xlabel="lead time [steps]", ylabel="relative effect error", title="sustained intervention")
        axes[2].axhline(1.0, color="0.6", lw=0.6, ls=":")
        axes[0].legend(fontsize=6)
        savefig(fig, Fd / "fig_error_growth.pdf", smoke)
        # F3: dose-response
        kinds = [k for k in ("single", "step") if any("by_magnitude" in cf[m].get(k, {}) for m in cf)]
        if kinds:
            fig, axes = plt.subplots(2, len(kinds), figsize=(3.0 * len(kinds), 4.2), squeeze=False, sharex="col")
            for j, k in enumerate(kinds):
                for m in cf:
                    by = cf[m].get(k, {}).get("by_magnitude")
                    if not by:
                        continue
                    x = [float(v) for v in by]
                    for i, key in enumerate(("ree", "gain")):
                        y = [by[v][key]["value"] for v in by]
                        lo, hi = [by[v][key]["lo"] for v in by], [by[v][key]["hi"] for v in by]
                        axes[i][j].errorbar(x, y, yerr=[np.subtract(y, lo), np.subtract(hi, y)], color=col[m], marker="o", ms=3,
                                            lw=1, capsize=2, label=MODEL_LABEL.get(m, m))
                axes[0][j].set(title=CAT_LABEL[k], yscale="log", xscale="log")
                axes[1][j].set(xlabel="intervention size [x reference step]", yscale="log")
                for i in (0, 1):
                    axes[i][j].axhline(1.0, color="0.6", lw=0.6, ls=":")
            axes[0][0].set_ylabel("relative effect error")
            axes[1][0].set_ylabel("response gain")
            axes[0][-1].legend(fontsize=6, loc="center left", bbox_to_anchor=(1.02, 0.5))
            savefig(fig, Fd / "fig_dose_response.pdf", smoke)
        # F4: distance from training data
        fig, ax = plt.subplots(figsize=(3.2, 2.5))
        for m in cf:
            b = cf[m]["by_distance"]
            x = [0.5 * (q["knn_lo"] + q["knn_hi"]) for q in b]
            y = [q["cf"]["value"] for q in b]
            ax.errorbar(x, y, yerr=[[q["cf"]["value"] - q["cf"]["lo"] for q in b], [q["cf"]["hi"] - q["cf"]["value"] for q in b]],
                        color=col[m], marker="o", ms=3, lw=1, capsize=2, label=MODEL_LABEL.get(m, m))
        ax.set(xlabel="distance of the intervened (state, action) from training data", ylabel="counterfactual nRMSE", yscale="log")
        ax.legend(fontsize=6, loc="center left", bbox_to_anchor=(1.02, 0.5))
        savefig(fig, Fd / "fig_distance.pdf", smoke)
        # F5: predicted against true effect on the key variables
        some = next(iter(raw["cf"].values()))
        if "kv_true" in some:
            V = some["kv_true"].shape[-1]
            fig, axes = plt.subplots(1, V, figsize=(2.5 * V, 2.4), squeeze=False)
            names = raw["obs_names"]
            for v, ax in enumerate(axes[0]):
                for m, rec in raw["cf"].items():
                    mk = CATEGORIES["step"](rec) if CATEGORIES["step"](rec).any() else np.ones(len(rec["kind"]), bool)
                    t = rec["kv_true"][0][mk][:, -1, v]
                    p = rec["kv_pred"][0][mk][:, -1, v]
                    sel = np.random.default_rng(0).permutation(len(t))[:300]
                    ax.scatter(t[sel], p[sel], s=3, color=col[m], alpha=0.5, label=MODEL_LABEL.get(m, m), rasterized=False)
                lim = np.nanmax(np.abs(some["kv_true"][0][:, -1, v])) or 1.0
                ax.plot([-lim, lim], [-lim, lim], color="0.4", lw=0.6)
                ax.set(xlim=(-lim, lim), ylim=(-2 * lim, 2 * lim), xlabel="true effect", title=names[int(some["kv_index"][v])])
            axes[0][0].set_ylabel("predicted effect")
            axes[0][-1].legend(fontsize=6, loc="center left", bbox_to_anchor=(1.02, 0.5), markerscale=3)
            savefig(fig, Fd / "fig_effect_scatter.pdf", smoke)
    if pl.get("models"):
        arr = raw["plan_arrays"]
        models = [m for m in pl["models"] if "none" in pl["models"][m]]
        col = _color(models)
        # F6: what the model promised against what the simulator delivered
        fig, axes = plt.subplots(1, 2, figsize=(6.6, 2.7))
        for m in models:
            a = arr["models"][m]["none"]
            axes[0].scatter(np.maximum(a["J_model"].ravel(), 1e-6), np.maximum(a["J_true"].ravel(), 1e-6), s=4, color=col[m],
                            alpha=0.5, label=MODEL_LABEL.get(m, m))
        lim = axes[0].get_xlim()
        axes[0].plot(lim, lim, color="0.4", lw=0.6)
        axes[0].set(xscale="log", yscale="log", xlabel=r"objective predicted by the model, $\hat J$",
                    ylabel=r"objective in the simulator, $J$", title="plans found inside the model")
        axes[0].legend(fontsize=6, markerscale=2)
        x = np.arange(len(models))
        for i, (key, lab, c) in enumerate((("gap", "Gap (exploitation)", "C3"), ("bias_oracle", "Bias (model error at oracle plan)", "C0"),
                                           ("opt", "Opt", "C2"), ("regret_oracle", "Regret", "k"))):
            v = [pl["models"][m]["none"][key]["value"] for m in models]
            lo = [pl["models"][m]["none"][key]["lo"] for m in models]
            hi = [pl["models"][m]["none"][key]["hi"] for m in models]
            axes[1].bar(x + (i - 1.5) * 0.2, v, 0.2, yerr=[np.subtract(v, lo), np.subtract(hi, v)], color=c, label=lab, capsize=1.5,
                        error_kw={"lw": 0.6})
        axes[1].set_xticks(x, [MODEL_LABEL.get(m, m) for m in models], rotation=30, ha="right")
        axes[1].set(ylabel="objective units", title="regret = gap - bias + opt", yscale="symlog")
        axes[1].legend(fontsize=6)
        savefig(fig, Fd / "fig_exploitation.pdf", smoke)
        # F7: the fix -- regret against violation rate per variant (pooled)
        fig, axes = plt.subplots(1, 2, figsize=(6.6, 2.7))
        for i, (v, a) in enumerate(pl["pooled"].items()):
            axes[0].errorbar(a["viol"]["value"], a["regret"]["value"],
                             xerr=[[a["viol"]["value"] - a["viol"]["lo"]], [a["viol"]["hi"] - a["viol"]["value"]]],
                             yerr=[[a["regret"]["value"] - a["regret"]["lo"]], [a["regret"]["hi"] - a["regret"]["value"]]],
                             marker="os^Dv<>pP*hX"[i % 12], ms=4, lw=0.7, capsize=2, color=_CMAP(i % 10), label=VARIANT_LABEL.get(v, v))
        axes[0].set(xlabel="constraint-violation rate in the simulator", ylabel="regret", yscale="symlog")
        axes[0].legend(fontsize=5, loc="upper center", bbox_to_anchor=(0.5, -0.28), ncol=2)
        vs = [v for v in pl["pooled"] if "plan_coverage" in pl["pooled"][v]]
        if vs:
            c = [pl["pooled"][v]["plan_coverage"]["value"] for v in vs]
            lo = [pl["pooled"][v]["plan_coverage"]["lo"] for v in vs]
            hi = [pl["pooled"][v]["plan_coverage"]["hi"] for v in vs]
            axes[1].bar(range(len(vs)), c, yerr=[np.subtract(c, lo), np.subtract(hi, c)], color="C0", capsize=2)
            axes[1].axhline(cov.get("target", 0.9), color="k", ls="--", lw=0.7)
            axes[1].set_xticks(range(len(vs)), [v for v in vs], rotation=40, ha="right", fontsize=6)
            axes[1].set(ylabel="tube coverage on the planner's own plans", ylim=(0, 1.02))
        fig.subplots_adjust(wspace=0.35)
        savefig(fig, Fd / "fig_fix.pdf", smoke)
    if cov.get("models"):
        kinds = sorted({k for r in cov["models"].values() for k in r["open_loop"]})
        if kinds:
            fig, axes = plt.subplots(1, len(kinds), figsize=(2.8 * len(kinds), 2.5), squeeze=False, sharey=True)
            ms = list(cov["models"])
            for ax, kind in zip(axes[0], kinds):
                x = np.arange(len(ms))
                for i, (key, lab) in enumerate((("coverage_train", "random, in range"), ("coverage_ood", "random, out of range"))):
                    ax.bar(x + (i - 1) * 0.27, [cov["models"][m]["open_loop"].get(kind, {}).get(key, np.nan) for m in ms], 0.27, label=lab)
                pv = [cov["models"][m]["plans"].get(f"cp_{kind}", {}).get("coverage", np.nan) for m in ms]
                ax.bar(x + 0.27, pv, 0.27, label="planner's plans (open-loop calibration)")
                ax.axhline(cov["target"], color="k", ls="--", lw=0.7)
                ax.set_xticks(x, [MODEL_LABEL.get(m, m) for m in ms], rotation=30, ha="right", fontsize=6)
                ax.set(title=f"tube scale: {kind}", ylim=(0, 1.02))
            axes[0][0].set_ylabel("empirical coverage")
            axes[0][-1].legend(fontsize=6, loc="lower right")
            savefig(fig, Fd / "fig_coverage.pdf", smoke)
    if sr:
        fig, axes = plt.subplots(1, len(sr), figsize=(2.6 * len(sr), 2.4), squeeze=False, sharey=True)
        for ax, (m, r) in zip(axes[0], sr.items()):
            for i, k in enumerate(r["methods"]):
                ax.plot(r["budgets"], r[k]["curve"], label=k, color=_CMAP(i))
            ax.axhline(r["mean_random_error"], color="0.6", ls=":", lw=0.7)
            ax.set(title=MODEL_LABEL.get(m, m), xlabel="simulator rollouts", xscale="log")
        axes[0][0].set_ylabel("largest model error found (nRMSE)")
        axes[0][-1].legend(fontsize=6)
        savefig(fig, Fd / "fig_search.pdf", smoke)


# -----------------------------------------------------------------------------------------------
# Experiments and sweeps
# -----------------------------------------------------------------------------------------------
def _cf_cache_key(cfg: dict, model: str, n_boot: int, allow_partial: bool) -> tuple:
    dirs = tuple(str(paths.eval_dir(cfg, model, s)) for s in cfg["train"]["seeds"])
    return (model, dirs, n_boot, allow_partial)


def _drop_untargeted(res: dict, specs: dict) -> None:
    """Remove tube statistics a planner does not target, so tables and figures do not show them as failures.

    A constraint-space margin adds no pessimism to the objective, so "true objective below the pessimistic bound" is
    not a property it claims. A selection on violation risk may certify a zero margin, so margin coverage is not its
    target either: its guarantee is the violation rate.
    """
    for v, spec in specs.items():
        if spec.get("space") != "constraint":
            continue
        drop = ["certificate_valid"] + (["plan_coverage"] if spec.get("risk") == "violation" else [])
        rows = [res["plan"]["pooled"].get(v)] + [mv.get(v) for mv in res["plan"]["models"].values()]
        for r in rows:
            for k in drop:
                (r or {}).pop(k, None)
        if "plan_coverage" in drop:
            for rec in (res.get("coverage") or {}).get("models", {}).values():
                rec.get("plans", {}).pop(v, None)


def analyze_experiment(cfg: dict, n_boot: int, allow_partial: bool, light: bool = False,
                       cf_cache: dict | None = None):
    meta = read_json(paths.data_dir(cfg) / "meta.json")
    dt = meta["sim"]["dt"]
    if light and cf_cache is not None:
        cf_res, missing = {}, []
        for m in cfg["models"]:
            k = _cf_cache_key(cfg, m, n_boot, allow_partial)
            if k in cf_cache:
                if cf_cache[k] is not None:
                    cf_res[m] = cf_cache[k]
            else:
                missing.append(m)
        if missing:
            sub_cfg = {**cfg, "models": {m: cfg["models"][m] for m in missing}}
            sub_cf = load_cf(sub_cfg, allow_partial)
            sub_stats = S.cf_stats(sub_cf, n_boot, dt) if sub_cf else {}
            for m in missing:
                k = _cf_cache_key(cfg, m, n_boot, allow_partial)
                cf_cache[k] = sub_stats.get(m)
                if m in sub_stats:
                    cf_res[m] = sub_stats[m]
        cf = {}
        cf_out = {m: cf_res[m] for m in cfg["models"] if m in cf_res}
    else:
        cf = load_cf(cfg, allow_partial)
        cf_out = S.cf_stats(cf, n_boot, dt) if cf else {}
        if cf_cache is not None:
            for m in cfg["models"]:
                cf_cache[_cf_cache_key(cfg, m, n_boot, allow_partial)] = cf_out.get(m)
    plan = load_plan(cfg, allow_partial) if "plan" in (cfg.get("stages") or ["plan"]) else {}
    search = {} if light else (load_search(cfg, allow_partial) if "search" in (cfg.get("stages") or ["search"]) else {})
    res = {"config_hash": config_hash(cfg), "data": {"name": cfg["data"]["name"], "n_traj": cfg["data"]["n_traj"]},
           "cf": cf_out}
    tol = float(cfg.get("plan", {}).get("task", {}).get("viol_tol", 0.1))
    if plan and plan.get("models"):
        res["plan"] = S.plan_stats(plan, n_boot, tol)
        res["mpc"] = S.mpc_stats(plan, n_boot, tol)
        res["coverage"] = S.coverage_stats(plan, float(cfg["plan"]["conformal"]["alpha"]))
        _drop_untargeted(res, cfg["plan"].get("variants") or {})
        if not light:
            res["plan_summaries"] = {m: v["summary"] for m, v in plan["models"].items()}
    if not light and len(cf) >= 3:
        res["rank"] = S.rank_stats(cf, plan, n_boot, tol)
    if search:
        res["search"] = S.search_stats(search)
    raw = {"cf": cf, "obs_names": meta["sim"]["obs_spec"]["names"],
           "plan_arrays": S.plan_arrays(plan, tol) if plan and plan.get("models") else None}
    return res, raw


def write_sweep(sweep_name: str, variants: list[tuple[dict, dict]], out: Path, smoke: bool) -> None:
    """One table and one figure per sweep: key metrics of every model across the variants."""
    models = sorted({m for _, r in variants for m in r["cf"]}, key=lambda m: list(MODEL_LABEL).index(m) if m in MODEL_LABEL else 99)
    def ours(r, m):      # the certified method: the selection if it was run, else the earlier tube
        return "cs_sel" if "cs_sel" in r.get("plan", {}).get("models", {}).get(m, {}) else "cp_ens_ltt"

    def rate(x):         # a plain fraction in the shape the table and figure expect
        return None if x is None else {"value": x, "lo": x, "hi": x}

    metrics = [("Forecast", lambda r, m: r["cf"][m]["forecast"]),
               ("REE sustained", lambda r, m: r["cf"][m].get("step", {}).get("ree")),
               ("CF out of range", lambda r, m: r["cf"][m].get("seq_ood", {}).get("cf")),
               ("Regret", lambda r, m: r.get("plan", {}).get("models", {}).get(m, {}).get("none", {}).get("regret")),
               ("Median", lambda r, m: rate(r.get("plan", {}).get("models", {}).get(m, {}).get("none", {}).get("median_regret"))),
               ("Viol.", lambda r, m: r.get("plan", {}).get("models", {}).get(m, {}).get("none", {}).get("viol")),
               ("Fail", lambda r, m: r.get("plan", {}).get("models", {}).get(m, {}).get("none", {}).get("fail")),
               ("Opt.", lambda r, m: r.get("plan", {}).get("models", {}).get(m, {}).get("none", {}).get("opt")),
               ("Regret (box)", lambda r, m: r.get("plan", {}).get("models", {}).get(m, {}).get("box", {}).get("regret")),
               ("Median (box)", lambda r, m: rate(r.get("plan", {}).get("models", {}).get(m, {}).get("box", {}).get("median_regret"))),
               ("Viol. (box)", lambda r, m: r.get("plan", {}).get("models", {}).get(m, {}).get("box", {}).get("viol")),
               ("Regret (cert.)", lambda r, m: r.get("plan", {}).get("models", {}).get(m, {}).get(ours(r, m), {}).get("regret")),
               ("Median (cert.)", lambda r, m: rate(r.get("plan", {}).get("models", {}).get(m, {}).get(ours(r, m), {}).get("median_regret"))),
               ("Viol. (cert.)", lambda r, m: r.get("plan", {}).get("models", {}).get(m, {}).get(ours(r, m), {}).get("viol")),
               ("Constr. (cert.)", lambda r, m: r.get("plan", {}).get("models", {}).get(m, {}).get(ours(r, m), {}).get("viol_done")),
               ("Certified", lambda r, m: rate(r.get("plan", {}).get("models", {}).get(m, {}).get(ours(r, m), {}).get("certified_rate")))]

    def get(fn, r, m):
        try:
            return fn(r, m)
        except KeyError:
            return None
    used = [(lab, fn) for lab, fn in metrics if any(get(fn, r, m) is not None for _, r in variants for m in models)]
    rows = []
    for cfg, r in variants:
        for m in models:
            if m in r["cf"]:
                rows.append([_tex(cfg["sweep"]["variant"]), _lab(m)] + [fmt(get(fn, r, m)) for _, fn in used])
    table(out / "tables" / f"tab_sweep_{sweep_name}.tex", f"Sweep {_tex(sweep_name)}. Regret, Viol., Fail and Opt.: the "
          "unconstrained planner; (box): inside the training action box; (cert.): certified selection. Median: median regret. "
          "Fail: fraction of plans on which the simulator did not complete (scored as the factual programme and counted in "
          "Viol.); Constr.: completed plans that break a constraint.", f"tab:sweep:{sweep_name}",
          ["Variant", "Model"] + [lab for lab, _ in used], rows, smoke, "ll" + "r" * len(used))
    col = _color(models)
    fig, axes = plt.subplots(1, len(used), figsize=(2.3 * len(used), 2.4), squeeze=False)
    labels = [cfg["sweep"]["variant"] for cfg, _ in variants]
    for ax, (lab, fn) in zip(axes[0], used):
        for m in models:
            ys = [get(fn, r, m) if m in r["cf"] else None for _, r in variants]
            y = [np.nan if s is None else np.asarray(s["value"]).item() for s in ys]
            lo = [np.nan if s is None else np.asarray(s["lo"]).item() for s in ys]
            hi = [np.nan if s is None else np.asarray(s["hi"]).item() for s in ys]
            ax.errorbar(range(len(y)), y, yerr=[np.subtract(y, lo), np.subtract(hi, y)], color=col[m], marker="o", ms=3, lw=1,
                        capsize=2, label=MODEL_LABEL.get(m, m))
        ax.set_xticks(range(len(labels)), labels, rotation=40, ha="right", fontsize=6)
        ax.set(title=lab)
        if lab.startswith(("Viol.", "Constr.", "Fail")) or lab == "Certified":     # fractions: linear axis
            ax.set_ylim(-0.03, 1.03)
        elif "Regret" in lab or "Median" in lab or lab == "Opt.":   # signed: a log axis would drop values <= 0
            ax.set_yscale("symlog", linthresh=1e-2)
        else:
            ax.set_yscale("log")
    axes[0][-1].legend(fontsize=6, loc="center left", bbox_to_anchor=(1.02, 0.5))
    savefig(fig, out / "figures" / f"fig_sweep_{sweep_name}.pdf", smoke)


def analyze(config_paths: list[str], out: str | None = None, overrides: list[str] | None = None,
            allow_partial: bool = False, n_boot: int | None = None) -> Path:
    groups = [(p, expand_variants(p, overrides)) for p in config_paths]
    first = groups[0][1][0]
    smoke = any(c.get("smoke") for _, cs in groups for c in cs)
    n_boot = int(n_boot or first.get("analysis", {}).get("n_boot", 200 if smoke else 2000))
    out_dir = Path(out) if out else paths.root(first) / ("results_smoke" if smoke else "results")
    manifest: dict = {"smoke": smoke, "provenance": provenance(), "n_boot": n_boot, "experiments": {}, "sweeps": {}}
    if smoke:
        manifest["WARNING"] = "Smoke-test output: numbers are plumbing checks, not results. Do not cite."
    cf_cache: dict = {}
    for path, cfgs in groups:
        is_sweep = "variants" in load_raw(path)
        if not is_sweep:
            cfg = cfgs[0]
            res, raw = analyze_experiment(cfg, n_boot, allow_partial, cf_cache=cf_cache)
            write_tables(res, out_dir / cfg["name"], cfg["name"], smoke)
            write_figures(res, raw, out_dir / cfg["name"], cfg["name"], smoke)
            manifest["experiments"][cfg["name"]] = S._j(res)
        else:
            done = []
            for cfg in cfgs:
                try:
                    res, _ = analyze_experiment(cfg, n_boot, allow_partial, light=True, cf_cache=cf_cache)
                except Exception as e:  # a missing variant must not hide the others
                    if not allow_partial:
                        raise
                    print(f"[analyze] skipping {cfg['name']}: {e}")
                    continue
                if res["cf"]:
                    done.append((cfg, res))
            if done:
                sname = done[0][0]["sweep"]["name"]
                write_sweep(sname, done, out_dir / "sweeps", smoke)
                manifest["sweeps"][sname] = {c["sweep"]["variant"]: {"set": c["sweep"]["set"], **S._j(r)} for c, r in done}
    write_json(out_dir / "manifest.json", manifest)
    print(f"[analyze] wrote {out_dir}")
    return out_dir
