"""Shared training loop: one function trains any registered architecture.

Crash safety: ``last.pt`` (network, optimiser, step, best score) is rewritten
atomically every ``ckpt_every`` steps and on SIGUSR1/SIGTERM; a restarted job
resumes from it and, because batches depend only on ``(seed, step)``, continues
exactly where the interrupted run would have gone.  ``DONE.json`` marks
completion and makes the unit a no-op on re-submission.
"""
from __future__ import annotations

import io
import os
import time
from pathlib import Path

import numpy as np
import torch

from icwm import paths
from icwm.data.dataset import Normalizer, Split, WindowSampler, branch_sequences, load_for
from icwm.models.base import WorldModel, build_net
from icwm.utils.io import (
    REQUEUE_EXIT_CODE,
    StopRequested,
    append_jsonl,
    atomic_write_bytes,
    provenance,
    read_json,
    seed_everything,
    write_json,
)


def pick_device(name: str | None = None) -> torch.device:
    if name and name != "auto":
        return torch.device(name)
    return torch.device("cuda" if torch.cuda.is_available() else "cpu")


def set_cpu_threads() -> None:
    n = os.environ.get("SLURM_CPUS_PER_TASK") or os.environ.get("ICWM_NUM_THREADS")
    if n:
        torch.set_num_threads(max(1, int(n)))


def val_windows(split: Split, context: int, horizon: int, n_max: int, seed: int = 0):
    """Fixed validation rollouts: ``(obs_ctx[n, K, D], act_ctx[n, K-1, A], act_fut[n, H, A], target[n, H, D])``."""
    T = split.act.shape[1]
    starts = np.arange(context - 1, T - horizon + 1, max(1, horizon // 2))
    ii, tt = np.meshgrid(np.arange(len(split)), starts, indexing="ij")
    ii, tt = ii.ravel(), tt.ravel()
    if len(ii) > n_max:
        sel = np.random.default_rng(seed).choice(len(ii), n_max, replace=False)
        ii, tt = ii[sel], tt[sel]
    k = np.arange(-(context - 1), 1)
    h = np.arange(horizon)
    return (split.obs[ii[:, None], tt[:, None] + k], split.act[ii[:, None], tt[:, None] + k[:-1]],
            split.act[ii[:, None], tt[:, None] + h], split.obs[ii[:, None], tt[:, None] + 1 + h])


def rollout_nrmse(wm: WorldModel, windows, obs_std: np.ndarray) -> float:
    oc, ac, af, tgt = windows
    pred = wm.predict(oc, ac, af)
    return float(np.sqrt(np.mean(((pred - tgt) / obs_std) ** 2)))


def train_model(cfg: dict, mname: str, seed: int) -> Path:
    mdir = paths.model_dir(cfg, mname, seed)
    if (mdir / "DONE.json").exists():
        return mdir
    mdir.mkdir(parents=True, exist_ok=True)
    tcfg, mcfg = paths.train_cfg(cfg, mname), paths.model_cfg(cfg, mname)
    set_cpu_threads()
    device = pick_device(tcfg.get("device"))
    stop = StopRequested()
    seed_everything(seed)
    write_json(mdir / "run.json", provenance(cfg, model=mname, seed=seed, model_cfg=mcfg, train_cfg=tcfg))

    ds = load_for(cfg, ["train", "val"])
    train = ds.splits["train"]
    if tcfg.get("max_train_traj"):
        train = train.subset(int(tcfg["max_train_traj"]))
    norm = Normalizer.fit(train, ds.meta, float(tcfg.get("profile_std_floor", 0.0)))   # training split only
    K, L = int(tcfg["context"]), int(tcfg["window"])
    pools = [(train.obs, train.act)]
    n_branch_seq, prefix = 0, 0
    if tcfg.get("use_branches"):
        prefix = min(int(cfg["data"]["branch"].get("min_t", 0)), L)
        b_obs, b_act = branch_sequences(train, prefix)
        pools.append((b_obs, b_act))
        n_branch_seq = len(b_obs)
    n_transitions = int(train.act.shape[0] * train.act.shape[1] + n_branch_seq * train.br_act.shape[1])

    obs_spec = ds.meta["sim"]["obs_spec"]
    net = build_net(mcfg, ds.obs_dim, ds.act_dim, norm.delta_std, obs_spec).to(device)
    wm = WorldModel(net, norm, mcfg, K, obs_spec)
    if len(ds.splits["val"]) == 0:
        raise ValueError("the validation split is empty: raise data.n_traj or data.splits.val")
    vw = val_windows(ds.splits["val"], K, int(tcfg["val_horizon"]), int(tcfg["val_windows"]))
    common = {"model": mname, "seed": seed, "n_params": net.n_params(), "n_train_traj": len(train),
              "n_train_transitions": n_transitions, "device": str(device)}

    if net.closed_form:
        t0 = time.time()
        extra = [(torch.as_tensor(norm.n_obs(o), device=device), torch.as_tensor(norm.n_act(a), device=device), prefix)
                 for o, a in pools[1:] if len(o)]          # counterfactual branches, if train.use_branches
        logs = net.fit(torch.as_tensor(norm.n_obs(train.obs), device=device),
                       torch.as_tensor(norm.n_act(train.act), device=device), extra)
        val = rollout_nrmse(wm, vw, norm.obs_std)
        wm.save(mdir / "best.pt", step=0, val=val)
        write_json(mdir / "DONE.json", {**common, **logs, "best_val": val, "steps": 0, "train_seconds": time.time() - t0})
        return mdir

    if getattr(net, "ctx", 0) > L:
        raise ValueError(f"{mname}: train.window ({L}) is shorter than the model's context length ({net.ctx}); "
                         "positions beyond the training window would be used untrained at rollout time")
    if hasattr(net, "set_output_scale"):
        net.set_output_scale(torch.as_tensor(norm.n_obs(train.obs[:, :net.window + 1]), device=device))
    sampler = WindowSampler(pools, norm, L, device, seed)
    steps, warmup, lr = int(tcfg["steps"]), int(tcfg.get("warmup", 0)), float(tcfg["lr"])
    opt = torch.optim.AdamW(net.parameters(), lr=lr, weight_decay=float(tcfg.get("weight_decay", 0.0)))

    def lr_at(k: int) -> float:
        if k < warmup:
            return lr * (k + 1) / warmup
        return lr * (0.02 + 0.98 * 0.5 * (1 + np.cos(np.pi * (k - warmup) / max(1, steps - warmup))))

    amp_cfg = tcfg.get("amp", "auto")
    use_amp = bool(net.amp_ok and device.type == "cuda" and amp_cfg in (True, "auto"))
    amp_dtype = torch.bfloat16 if (use_amp and torch.cuda.is_bf16_supported()) else torch.float16
    scaler = torch.amp.GradScaler("cuda", enabled=use_amp and amp_dtype == torch.float16)
    loss_fn = torch.compile(net.loss) if tcfg.get("compile") else net.loss

    step, best_val, train_seconds = 0, float("inf"), 0.0
    if (mdir / "last.pt").exists():
        ck = torch.load(mdir / "last.pt", map_location=device, weights_only=False)
        net.load_state_dict(ck["net"])
        opt.load_state_dict(ck["opt"])
        scaler.load_state_dict(ck["scaler"])
        step, best_val, train_seconds = ck["step"], ck["best_val"], ck["train_seconds"]
        print(f"[train] resumed {mname} seed {seed} at step {step}", flush=True)

    def save_last() -> None:
        buf = io.BytesIO()
        torch.save({"net": net.state_dict(), "opt": opt.state_dict(), "scaler": scaler.state_dict(), "step": step,
                    "best_val": best_val, "train_seconds": train_seconds}, buf)
        atomic_write_bytes(mdir / "last.pt", buf.getvalue())

    batch, val_every, ckpt_every = int(tcfg["batch"]), int(tcfg["val_every"]), int(tcfg.get("ckpt_every", 1000))
    clip = float(tcfg.get("grad_clip", 0.0))
    t_last, run_loss, n_run = time.time(), 0.0, 0
    while step < steps:
        net.train()
        torch.manual_seed(seed * 1_000_003 + step)               # stochastic layers reproducible across resumes
        obs, act = sampler.sample(step, batch)
        for g in opt.param_groups:
            g["lr"] = lr_at(step)
        with torch.autocast(device.type, dtype=amp_dtype, enabled=use_amp):
            loss, logs = loss_fn(obs, act)
        if not torch.isfinite(loss):
            raise FloatingPointError(f"non-finite loss at step {step} ({mname}, seed {seed})")
        opt.zero_grad(set_to_none=True)
        scaler.scale(loss).backward()
        if clip > 0:
            scaler.unscale_(opt)
            torch.nn.utils.clip_grad_norm_(net.parameters(), clip)
        scaler.step(opt)
        scaler.update()
        step += 1
        run_loss, n_run = run_loss + float(loss.detach()), n_run + 1
        at_end = step == steps
        if step % val_every == 0 or at_end:
            val = rollout_nrmse(wm, vw, norm.obs_std)
            now = time.time()
            train_seconds += now - t_last
            row = {"step": step, "loss": run_loss / n_run, "val_nrmse": val, "lr": lr_at(step - 1),
                   "steps_per_s": n_run / max(now - t_last, 1e-9), **{k: float(v) for k, v in logs.items()}}
            append_jsonl(mdir / "log.jsonl", row)
            print(f"[train] {mname} s{seed} " + " ".join(f"{k}={v:.4g}" for k, v in row.items()), flush=True)
            t_last, run_loss, n_run = now, 0.0, 0
            if np.isfinite(val) and val < best_val:
                best_val = val
                wm.save(mdir / "best.pt", step=step, val=val)
            save_last()
        elif step % ckpt_every == 0:
            train_seconds += time.time() - t_last
            t_last = time.time()
            save_last()
        if stop.flag and step < steps:
            train_seconds += time.time() - t_last
            save_last()
            print(f"[train] stop requested: checkpointed at step {step}", flush=True)
            raise SystemExit(REQUEUE_EXIT_CODE)

    if not (mdir / "best.pt").exists():
        raise RuntimeError(f"{mname} seed {seed}: no finite validation score was ever reached")
    write_json(mdir / "DONE.json", {**common, "best_val": best_val, "steps": steps, "train_seconds": train_seconds,
                                    "amp": use_amp, "best_step": int(torch.load(mdir / "best.pt", weights_only=False)["step"])})
    return mdir


def load_trained(cfg: dict, mname: str, seed: int, device: str | torch.device = "cpu") -> WorldModel:
    mdir = paths.model_dir(cfg, mname, seed)
    if not (mdir / "DONE.json").exists():
        raise FileNotFoundError(f"model {mname} seed {seed} is not trained yet ({mdir})")
    return WorldModel.load(mdir / "best.pt", device)


def train_info(cfg: dict, mname: str, seed: int) -> dict:
    return read_json(paths.model_dir(cfg, mname, seed) / "DONE.json")
