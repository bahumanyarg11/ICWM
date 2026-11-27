"""Work units of each stage.  A unit is the smallest independently runnable, resumable
piece of work; Slurm array task ``i`` runs unit ``i``.  Units of a sweep are the
concatenation of the units of its variants (identical units, e.g. models shared between
variants, are listed once).
"""
from __future__ import annotations

from typing import Callable

from icwm import paths
from icwm.data.generate import generate_shard, n_shards

STAGES = ["gen", "train", "eval", "tasks", "oracle", "plan", "search"]


def units(cfg: dict, stage: str) -> list[tuple[str, Callable[[], object]]]:
    """List of ``(done-marker path, thunk)`` for one concrete config.  The marker path is also the
    unit's unique key: the unit is complete exactly when that file exists."""
    stages = cfg.get("stages")
    if stages is not None and stage not in stages:
        return []
    models = list(cfg["models"])
    seeds = list(cfg["train"]["seeds"])
    if stage == "gen":
        return [(str(paths.data_dir(cfg) / f"shard_{s:05d}.npz"), (lambda s=s: generate_shard(cfg, s)))
                for s in range(n_shards(cfg["data"]))]
    if stage == "train":
        from icwm.models.train import train_model
        return [(str(paths.model_dir(cfg, m, s) / "DONE.json"), (lambda m=m, s=s: train_model(cfg, m, s))) for m in models for s in seeds]
    if stage == "eval":
        from icwm.eval.counterfactual import evaluate_model
        return [(str(paths.eval_dir(cfg, m, s) / "DONE.json"), (lambda m=m, s=s: evaluate_model(cfg, m, s))) for m in models for s in seeds]
    plan_models = cfg.get("plan", {}).get("models") or models
    if stage == "tasks":
        from icwm.planning.run import run_tasks
        return [(str(paths.exp_dir(cfg) / "tasks" / "DONE.json"), (lambda: run_tasks(cfg)))] if cfg.get("plan") else []
    if stage == "oracle":
        from icwm.planning.run import oracle_chunks, run_oracle
        return [(str(paths.exp_dir(cfg) / "oracle" / f"test_{c:04d}.npz"), (lambda c=c: run_oracle(cfg, c))) for c in range(oracle_chunks(cfg))]
    if stage == "plan":
        from icwm.planning.run import run_plan
        return [(str(paths.exp_dir(cfg) / "plan" / m / f"seed{s}" / "DONE.json"), (lambda m=m, s=s: run_plan(cfg, m, s)))
                for m in plan_models for s in seeds]
    if stage == "search":
        from icwm.search.run import run_search
        sm = cfg.get("search", {}).get("models") or plan_models
        return [(str(paths.exp_dir(cfg) / "search" / m / f"seed{s}" / "DONE.json"), (lambda m=m, s=s: run_search(cfg, m, s)))
                for m in sm for s in seeds]
    raise ValueError(f"unknown stage '{stage}' (choose from {STAGES})")


def all_units(cfgs: list[dict], stage: str) -> list[tuple[str, Callable[[], object]]]:
    seen, out = set(), []
    for cfg in cfgs:
        for key, fn in units(cfg, stage):
            if key not in seen:
                seen.add(key)
                out.append((key, fn))
    return out


def stage_status(cfgs: list[dict], stage: str) -> tuple[int, int]:
    """(completed, total) units of a stage."""
    import os
    us = all_units(cfgs, stage)
    return sum(os.path.exists(k) for k, _ in us), len(us)
