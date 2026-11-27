"""Stage ``search``: where is each model most wrong, and does random testing find it?

For a model M and a test state x the search maximises, over action sequences in an allowed
box, the true rollout error

    err(a) = RMS_{h, d} ( (M(x, a)[h, d] - sim(x, a)[h, d]) / sigma_d ),

where every evaluation costs one simulator rollout.  All methods get the same simulator
budget B (following Roy et al., arXiv:2610.07529, who compare targeted search with
random sampling at equal budget and report the ratio of the maxima):

    random_prog  B programmes from the training programme generator ("random testing")
    random_box   B uniform piecewise-constant sequences in the box
    cem          cross-entropy search on the true error
    guided       the same search started from the sequence that maximises the *disagreement*
                 between models (found inside the models for free), i.e. a targeted search
                 that uses model information where the simulator has no gradients
"""
from __future__ import annotations

import time
from pathlib import Path

import numpy as np
import torch

from icwm import paths
from icwm.data.dataset import load_dataset
from icwm.data.generate import n_shards
from icwm.models.train import load_trained, pick_device, set_cpu_threads
from icwm.planning.planner import plan
from icwm.planning.run import Predictor, TaskSet, _box, guard_config, uncertainty
from icwm.sims.base import make_sim
from icwm.utils.io import provenance, rng_for, save_npz, write_json


def run_search(cfg: dict, mname: str, seed: int) -> Path:
    out = paths.exp_dir(cfg) / "search" / mname / f"seed{seed}"
    if (out / "DONE.json").exists():
        return out
    scfg = cfg["search"]
    out.mkdir(parents=True, exist_ok=True)
    guard_config(out, [cfg["sim"], cfg["data"], scfg, cfg["plan"]["task"], paths.model_key(cfg, mname), cfg["train"]["seeds"]])
    set_cpu_threads()
    dev = pick_device(cfg["train"].get("device"))
    ds = load_dataset(paths.data_dir(cfg), ["train", "test"], expect_shards=n_shards(cfg["data"]))
    wm = load_trained(cfg, mname, seed, dev)
    others = [load_trained(cfg, mname, s, dev) for s in cfg["train"]["seeds"]
              if s != seed and (paths.model_dir(cfg, mname, s) / "DONE.json").exists()]
    pred = Predictor(wm, others, None)
    sim = make_sim(cfg["sim"])
    ts = TaskSet.load(cfg, ds, "test", dev, n=int(scfg["n_states"]))
    states = ts.states(sim)
    H, B = int(scfg["horizon"]), int(scfg["budget"])
    P = int(scfg.get("population", 32))
    iters = max(1, B // P)
    B = P * iters
    box = scfg.get("box", "train")
    lo, hi = _box(ts, ds.meta, box, dev)
    lo_n = -np.ones(len(ts.act_mid)) if lo is None else lo.cpu().numpy()
    hi_n = np.ones(len(ts.act_mid)) if hi is None else hi.cpu().numpy()
    std = wm.norm.obs_std
    methods = ["random_prog", "random_box", "cem"] + (["guided"] if pred.has_members else [])
    curves = np.full((ts.N, len(methods), iters), np.nan)     # best error after (k+1)*P simulator rollouts
    mean_random = np.full(ts.N, np.nan)
    best_actions = np.zeros((ts.N, len(methods), H, len(ts.act_mid)))
    t_start = time.time()

    for j in range(ts.N):
        ctx_o = torch.as_tensor(ts.ctx_obs[j:j + 1], device=dev)
        ctx_a = torch.as_tensor(ts.ctx_act[j:j + 1], device=dev)

        def true_err(act_n: torch.Tensor) -> np.ndarray:
            """act_n [1, P, H, A] -> error [P]; one simulator rollout per candidate."""
            phys = ts.d_act(act_n[0].cpu().numpy())
            true = sim.rollout_from(states[j], phys)
            mean, _ = pred(ctx_o, ctx_a, torch.as_tensor(phys, device=dev)[None])
            e = np.sqrt(np.mean(((mean[0].cpu().numpy() - true) / std) ** 2, axis=(1, 2)))
            return np.where(np.isfinite(e), e, -np.inf)       # simulator failures are not "errors of the model"

        def record(mi: int, errs: np.ndarray, acts: np.ndarray) -> None:
            run_best = np.maximum.accumulate(errs.reshape(iters, P).max(1))
            curves[j, mi] = run_best
            best_actions[j, mi] = acts[int(np.argmax(errs))]

        rng = rng_for(int(scfg.get("seed", 0)), "search", int(ts.traj[j]), seed)
        # random testing with the training programme generator
        dist = "train" if box == "train" else "ood"
        progs = np.stack([sim.sample_programme(rng, H, dist, state=states[j]) for _ in range(B)])
        e = true_err(torch.as_tensor(ts.n_act(progs))[None])
        record(0, e, progs)
        mean_random[j] = float(np.mean(e[np.isfinite(e)])) if np.isfinite(e).any() else np.nan
        # uniform piecewise-constant sequences in the box
        rep = int(scfg.get("action_repeat", 2))
        knots = rng.uniform(lo_n, hi_n, size=(B, -(-H // rep), len(lo_n)))
        seqs = np.repeat(knots, rep, axis=1)[:, :H]
        record(1, true_err(torch.as_tensor(seqs)[None]), ts.d_act(seqs))

        def searched(mi: int, init: torch.Tensor, init_std: float) -> None:
            log_e, log_a = [], []

            def objective(act_n):
                err = true_err(act_n)
                log_e.append(err)
                log_a.append(ts.d_act(act_n[0].cpu().numpy()))
                return -torch.as_tensor(err, device=act_n.device)[None]
            pcfg = {"method": "cem", "population": P, "iters": iters, "elites": max(2, P // 5), "action_repeat": rep,
                    "init_std": init_std, "min_std": 0.05}
            plan(objective, init, H, pcfg, int(rng.integers(2**31)), lo, hi)
            record(mi, np.concatenate(log_e), np.concatenate(log_a))

        a_prev = torch.as_tensor(ts.n_act(ts.a_prev[j:j + 1]), device=dev)
        searched(2, a_prev, 0.5)
        if "guided" in methods:     # free proxy search inside the models, then the same budget in the simulator
            def proxy(act_n):
                phys = act_n * torch.as_tensor(ts.act_half, device=dev) + torch.as_tensor(ts.act_mid, device=dev)
                _, members = pred(ctx_o, ctx_a, phys, need_members=True)
                return -uncertainty(members, std).mean(-1)
            g = plan(proxy, a_prev, H, {"method": "cem", "population": 256, "iters": 5, "action_repeat": rep}, 0, lo, hi)
            # the planner needs one mean action to start from; use the proxy optimum's time average and
            # make sure the proxy optimum itself is evaluated first by seeding a narrow search around it
            log0 = true_err(g["actions"][None])
            searched(3, g["actions"].mean(1), 0.5)
            curves[j, 3] = np.maximum(curves[j, 3], log0[0])   # the proxy optimum costs one extra rollout (B + 1)
    budgets = P * np.arange(1, iters + 1)
    save_npz(out / "search.npz", curves=curves, budgets=budgets, methods=np.array(methods), traj=ts.traj,
             mean_random=mean_random, best_actions=best_actions)
    final = curves[:, :, -1]
    summary = {"model": mname, "seed": seed, "box": box, "budget": int(B), "horizon": H,
               "seconds": time.time() - t_start,
               "max_error": {m: float(np.nanmean(final[:, i])) for i, m in enumerate(methods)},
               "ratio_vs_random_prog": {m: float(np.nanmean(final[:, i] / final[:, 0])) for i, m in enumerate(methods)}}
    write_json(out / "DONE.json", {**summary, "provenance": provenance(cfg)})
    return out
