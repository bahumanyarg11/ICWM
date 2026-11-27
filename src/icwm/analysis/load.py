"""Collect raw stage outputs of one experiment config into arrays ready for statistics."""
from __future__ import annotations

from pathlib import Path

import numpy as np

from icwm import paths
from icwm.data.generate import KINDS
from icwm.utils.io import read_json

#: branch categories reported throughout the paper
CATEGORIES = {
    "single": lambda r: r["kind"] == KINDS.index("single"),
    "step": lambda r: r["kind"] == KINDS.index("step"),
    "seq_train": lambda r: (r["kind"] == KINDS.index("seq")) & (r["dist"] == 0),
    "seq_ood": lambda r: (r["kind"] == KINDS.index("seq")) & (r["dist"] == 1),
}


class Missing(RuntimeError):
    pass


def _need(path: Path, allow_partial: bool):
    if path.exists():
        return True
    if allow_partial:
        return False
    raise Missing(f"missing result: {path}  (run the stage, or pass --allow-partial)")


def load_cf(cfg: dict, allow_partial: bool = False) -> dict:
    """``{model: {"seeds": [...], "info": [train DONE per seed], arrays stacked [S, M, ...]}}``."""
    out = {}
    for m in cfg["models"]:
        per_seed, infos, seeds = [], [], []
        for s in cfg["train"]["seeds"]:
            d = paths.eval_dir(cfg, m, s)
            if not _need(d / "DONE.json", allow_partial):
                continue
            with np.load(d / "cf.npz") as z:
                per_seed.append({k: z[k] for k in z.files})
            infos.append(read_json(paths.model_dir(cfg, m, s) / "DONE.json"))
            seeds.append(s)
        if not per_seed:
            continue
        rec = {"seeds": seeds, "info": infos}
        static = ("kind", "dist", "dim", "mag", "t0", "traj", "box_excess", "kv_index")
        for k in per_seed[0]:
            rec[k] = per_seed[0][k] if k in static else np.stack([p[k] for p in per_seed])
        for p in per_seed[1:]:
            if not np.array_equal(p["traj"], rec["traj"]):
                raise RuntimeError(f"{m}: seeds were evaluated on different branches")
        out[m] = rec
    return out


def load_plan(cfg: dict, allow_partial: bool = False) -> dict:
    """Planning results.  ``{"oracle": {...}, "models": {model: {"seeds": [...], "summary": [...],
    "variants": {variant: {field: [S, N]}}, "at_oracle": {field: [S, N]}, "mpc": {...}}}}``."""
    from icwm.planning.run import load_oracle
    pc = cfg.get("plan")
    if not pc:
        return {}
    try:
        oracle = load_oracle(cfg)
    except FileNotFoundError:
        if allow_partial:
            return {}
        raise
    res = {"oracle": oracle, "models": {}}
    for m in (pc.get("models") or list(cfg["models"])):
        seeds, summ, var, at, mpc = [], [], {}, [], {}
        for s in cfg["train"]["seeds"]:
            d = paths.exp_dir(cfg) / "plan" / m / f"seed{s}"
            if not _need(d / "DONE.json", allow_partial):
                continue
            seeds.append(s)
            summ.append(read_json(d / "DONE.json"))
            at.append(dict(np.load(d / "at_oracle.npz")))
            for f in sorted(d.glob("test__*.npz")):
                var.setdefault(f.stem.split("__", 1)[1], []).append(dict(np.load(f)))
            for f in sorted(d.glob("mpc__*.npz")):
                mpc.setdefault(f.stem.split("__", 1)[1], []).append(dict(np.load(f)))
        if not seeds:
            continue

        def stack(lst):
            keys = set.intersection(*[set(x) for x in lst])
            return {k: np.stack([x[k] for x in lst]) for k in keys}
        res["models"][m] = {
            "seeds": seeds, "summary": summ, "at_oracle": stack(at),
            "variants": {v: stack(l) for v, l in var.items() if len(l) == len(seeds)},
            "mpc": {v: stack(l) for v, l in mpc.items() if len(l) == len(seeds)},
        }
    return res


def load_search(cfg: dict, allow_partial: bool = False) -> dict:
    sc = cfg.get("search")
    if not sc:
        return {}
    out = {}
    models = sc.get("models") or cfg.get("plan", {}).get("models") or list(cfg["models"])
    for m in models:
        runs = []
        for s in cfg["train"]["seeds"]:
            d = paths.exp_dir(cfg) / "search" / m / f"seed{s}"
            if not _need(d / "DONE.json", allow_partial):
                continue
            runs.append(dict(np.load(d / "search.npz")))
        if runs:
            out[m] = {"curves": np.stack([r["curves"] for r in runs]), "budgets": runs[0]["budgets"],
                      "methods": [str(x) for x in runs[0]["methods"]],
                      "mean_random": np.stack([r["mean_random"] for r in runs])}
    return out


def load_calibration(cfg: dict, model: str, seed: int) -> dict | None:
    f = paths.exp_dir(cfg) / "plan" / model / f"seed{seed}" / "calibration.npz"
    return dict(np.load(f)) if f.exists() else None
