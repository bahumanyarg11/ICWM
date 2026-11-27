#!/usr/bin/env python
"""Measured cost per stage of a finished (pilot) run, projected onto another config.

    python scripts/timings.py --pilot configs/reactor/pilot.yaml --full configs/reactor/main.yaml

Reads the timing fields every stage writes next to its results.  The projection multiplies
measured per-unit times by the unit counts of the full config, scaled where a unit's size
differs (number of test branches, tasks, search states).  Use the output to set the time
limits in slurm/site.env and to replace the estimates in docs/compute_budget.md.
"""
from __future__ import annotations

import argparse
import glob
import json

import numpy as np

from icwm import paths
from icwm.data.generate import n_shards
from icwm.utils.config import load_config


def _mean(xs):
    xs = [x for x in xs if x is not None and np.isfinite(x)]
    return float(np.mean(xs)) if xs else float("nan")


def measure(cfg: dict) -> dict:
    out: dict = {}
    logs = [json.load(open(f)) for f in glob.glob(str(paths.data_dir(cfg) / "logs" / "shard_*.json"))]
    out["gen_per_shard"] = _mean([l["seconds"] for l in logs])
    out["train"], out["eval"], out["plan"], out["search"] = {}, {}, {}, {}
    for m in cfg["models"]:
        tr, ev, pl, se = [], [], [], []
        for s in cfg["train"]["seeds"]:
            for lst, f, key in ((tr, paths.model_dir(cfg, m, s) / "DONE.json", "train_seconds"),
                                (ev, paths.eval_dir(cfg, m, s) / "DONE.json", "seconds"),
                                (pl, paths.exp_dir(cfg) / "plan" / m / f"seed{s}" / "DONE.json", "seconds"),
                                (se, paths.exp_dir(cfg) / "search" / m / f"seed{s}" / "DONE.json", "seconds")):
                if f.exists():
                    lst.append(json.load(open(f)).get(key))
        for name, lst in (("train", tr), ("eval", ev), ("plan", pl), ("search", se)):
            if lst:
                out[name][m] = _mean(lst)
    f = paths.task_dir(cfg) / "DONE.json"
    if f.exists():
        d = json.load(open(f))
        out["tasks_per_task"] = d["seconds"] / max(1, d["n_test"] + d["n_calib"])
    orc = [np.load(f)["seconds"] for f in glob.glob(str(paths.oracle_dir(cfg) / "test_*.npz"))]
    out["oracle_per_task"] = _mean(np.concatenate(orc)) if orc else float("nan")
    return out


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--pilot", required=True)
    ap.add_argument("--full", required=True)
    a = ap.parse_args()
    p, f = load_config(a.pilot), load_config(a.full)
    m = measure(p)
    S = len(f["train"]["seeds"])

    def per_model(stage: str, models: list[str], scale: float = 1.0) -> tuple[float, int]:
        known = m[stage]
        fallback = _mean(list(known.values()))
        missing = [x for x in models if x not in known]
        return sum(known.get(x, fallback) for x in models) * S * scale, len(missing)
    frac = lambda c, k: c["data"]["splits"][k] * c["data"]["n_traj"]  # noqa: E731
    pm = f["plan"].get("models") or list(f["models"])
    sm = f["search"].get("models") or pm
    rows = []
    rows.append(("gen", "CPU", m["gen_per_shard"] * n_shards(f["data"]), 0))
    t, miss = per_model("train", list(f["models"]))
    rows.append(("train", "GPU", t, miss))
    t, miss = per_model("eval", list(f["models"]), frac(f, "test") / max(frac(p, "test"), 1))
    rows.append(("eval", "GPU", t, miss))
    n_t = f["plan"]["n_tasks"] + f["plan"].get("n_calib_tasks", f["plan"]["n_tasks"])
    rows.append(("tasks", "CPU", m.get("tasks_per_task", float("nan")) * n_t, 0))
    rows.append(("oracle", "CPU", m["oracle_per_task"] * f["plan"]["n_tasks"], 0))
    t, miss = per_model("plan", pm, f["plan"]["n_tasks"] / p["plan"]["n_tasks"])
    rows.append(("plan", "GPU", t, miss))
    sc = (f["search"]["n_states"] * f["search"]["budget"]) / (p["search"]["n_states"] * p["search"]["budget"])
    t, miss = per_model("search", sm, sc)
    rows.append(("search", "GPU", t, miss))
    print(f"\nProjection for {a.full} from {a.pilot}\n")
    print(f"{'stage':8s} {'resource':8s} {'hours':>9s}   note")
    for name, kind, sec, miss in rows:
        note = f"{miss} model(s) not in the pilot: mean of the others used" if miss else ""
        print(f"{name:8s} {kind:8s} {sec / 3600:9.2f}   {note}")
    for kind in ("CPU", "GPU"):
        tot = np.nansum([sec for _, k, sec, _ in rows if k == kind]) / 3600
        print(f"total {kind}-hours (single core / single GPU, sequential): {tot:.1f}")
    print("\nPer-unit measurements (seconds):")
    print(json.dumps(m, indent=1, default=float))


if __name__ == "__main__":
    main()
