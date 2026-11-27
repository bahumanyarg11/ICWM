"""Stage ``eval``: forecast and counterfactual metrics of one trained model on the test split.

Writes ``cf.npz`` with per-branch, per-lead-time arrays (so the analysis can bootstrap over
trajectories and slice by intervention kind, size and distance from the training data) and
``DONE.json`` with a small summary.  Every branch is paired with the factual continuation
from the same branch point, and the model is rolled out from the same context for both.
"""
from __future__ import annotations

import time
from pathlib import Path

import numpy as np
import torch

from icwm import paths
from icwm.data.dataset import Normalizer, Split, branch_sequences, factual_sequences, load_dataset
from icwm.data.generate import n_shards
from icwm.eval.metrics import effect_metrics, relative_effect_error
from icwm.models.base import WorldModel
from icwm.models.train import load_trained, pick_device, set_cpu_threads
from icwm.utils.io import provenance, save_npz, write_json


def box_excess(act: np.ndarray, lo: np.ndarray, hi: np.ndarray) -> np.ndarray:
    """Mean over the horizon of how far actions lie outside the training box (in box widths)."""
    ex = np.maximum(0.0, np.maximum(act - hi, lo - act)) / (hi - lo)
    return np.sqrt((ex ** 2).sum(-1)).mean(-1)


def knn_distance(query: np.ndarray, ref: np.ndarray, k: int = 5, chunk: int = 4096,
                 exclude_self: bool = False) -> np.ndarray:
    """Mean distance to the k nearest reference points (torch, chunked)."""
    r = torch.as_tensor(ref, dtype=torch.float32)
    out = []
    kk = k + 1 if exclude_self else k
    for s in range(0, len(query), chunk):
        d = torch.cdist(torch.as_tensor(query[s:s + chunk], dtype=torch.float32), r)
        top = d.topk(min(kk, d.shape[1]), largest=False).values
        out.append((top[:, 1:] if exclude_self else top).mean(1))
    return torch.cat(out).numpy().astype(np.float64)


def train_reference(train: Split, norm: Normalizer, n_ref: int, seed: int = 0) -> np.ndarray:
    """Subsample of normalised training (observation, action) pairs used as the density reference."""
    N, T = train.act.shape[:2]
    rng = np.random.default_rng(seed)
    n = min(n_ref, N * T)
    idx = rng.choice(N * T, n, replace=False)
    i, t = idx // T, idx % T
    return np.concatenate([norm.n_obs(train.obs[i, t]), norm.n_act(train.act[i, t])], -1)


def evaluate_model(cfg: dict, mname: str, seed: int) -> Path:
    out = paths.eval_dir(cfg, mname, seed)
    if (out / "DONE.json").exists():
        return out
    ecfg = cfg["eval"]
    t0 = time.time()
    set_cpu_threads()
    device = pick_device(cfg["train"].get("device"))
    wm = load_trained(cfg, mname, seed, device)
    ds = load_dataset(paths.data_dir(cfg), ["train", ecfg.get("split", "test")], expect_shards=n_shards(cfg["data"]))
    res = evaluate_on_split(wm, ds.splits[ecfg.get("split", "test")], ds.splits["train"], ds.meta, ecfg)
    save_npz(out / "cf.npz", **res)
    kinds = res["kind"]
    summary = {"model": mname, "seed": seed, "n_branches": int(len(kinds)), "seconds": time.time() - t0,
               "forecast_nrmse": float(np.sqrt(np.mean(res["e_f"] ** 2))),
               "cf_nrmse": float(np.sqrt(np.mean(res["e_cf"] ** 2))),
               "ree": float(relative_effect_error(res["e_eff"], res["n_eff"]))}
    write_json(out / "DONE.json", {**summary, "provenance": provenance(cfg)})
    return out


def evaluate_on_split(wm: WorldModel, split: Split, train: Split, meta: dict, ecfg: dict) -> dict:
    K = wm.context
    H = int(ecfg["horizon"])
    pre = int(ecfg.get("pre_steps", 0))
    if split.br_act.shape[1] < H:
        raise ValueError("eval.horizon exceeds data.branch.horizon")
    if len(split.br_t0) == 0:
        raise ValueError(f"split '{split.name}' has no counterfactual branches")
    norm = wm.norm
    prefix = K - 1 + pre
    b_obs, b_act = branch_sequences(split, prefix)        # obs [M, prefix+1+Hb, D]; index `prefix` is t0
    f_obs, f_act = factual_sequences(split, prefix)
    # --- rollouts from t0 (the headline numbers) -------------------------------------------------
    ctx_o, ctx_a = b_obs[:, pre:prefix + 1], b_act[:, pre:prefix]          # identical for factual/branch
    assert np.array_equal(ctx_o, f_obs[:, pre:prefix + 1])
    fut_f, fut_b = f_act[:, prefix:prefix + H], b_act[:, prefix:prefix + H]
    true_f, true_b = f_obs[:, prefix + 1:prefix + 1 + H], b_obs[:, prefix + 1:prefix + 1 + H]
    bs = int(ecfg.get("batch", 4096))
    pred_f = wm.predict(ctx_o, ctx_a, fut_f, batch=bs)
    pred_b = wm.predict(ctx_o, ctx_a, fut_b, batch=bs)
    m = effect_metrics(pred_f, pred_b, true_f, true_b, norm.obs_std, float(ecfg.get("sign_tau", 0.02)))
    res = {k: v.astype(np.float32) for k, v in m.items()}
    # --- signed effects of key variables (dose-response plots) -------------------------------------
    names = meta["sim"]["obs_spec"]["names"]
    kv = [names.index(v) for v in ecfg.get("key_vars", []) if v in names]
    if kv:
        res["kv_true"] = (((true_b - true_f) / norm.obs_std)[..., kv]).astype(np.float32)
        res["kv_pred"] = (((pred_b - pred_f) / norm.obs_std)[..., kv]).astype(np.float32)
        res["kv_index"] = np.array(kv)
    # --- causality probe: start the rollout `pre` steps before the intervention ---------------------
    if pre > 0:
        c_o, c_a = b_obs[:, :K], b_act[:, :K - 1]
        Hp = min(H, pre + 4)
        p_f = wm.predict(c_o, c_a, f_act[:, K - 1:K - 1 + Hp], batch=bs)
        p_b = wm.predict(c_o, c_a, b_act[:, K - 1:K - 1 + Hp], batch=bs)
        d = np.sqrt(np.mean(((p_b - p_f) / norm.obs_std) ** 2, -1))     # [M, Hp]
        # predictions at lead < pre precede the intervention: any difference there is acausal
        res["leak_pre"] = d[:, :pre].max(1).astype(np.float32)
        res["leak_post"] = d[:, pre:].max(1).astype(np.float32)
    # --- where the branch sits relative to the training data --------------------------------------
    lo, hi = np.array(meta["sim"]["act_train_low"]), np.array(meta["sim"]["act_train_high"])
    res["box_excess"] = box_excess(split.br_act[:, :H], lo, hi)
    ref = train_reference(train, norm, int(ecfg.get("knn_ref", 20000)))
    base = np.median(knn_distance(ref[:2000], ref, exclude_self=True))
    q = np.concatenate([norm.n_obs(b_obs[:, prefix]), norm.n_act(split.br_act[:, 0])], -1)
    res["knn"] = knn_distance(q, ref) / base
    res.update(kind=split.br_kind, dist=split.br_dist, dim=split.br_dim, mag=split.br_mag, t0=split.br_t0,
               traj=split.traj_id[split.br_row])
    return res
