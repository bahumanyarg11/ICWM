"""Is the planner's search converged?  Run before trusting any planning number.

    python scripts/planner_convergence.py -c configs/reactor/main.yaml -m mlp_ms [--seed 0] [--tasks 60]

Plans the test tasks inside one trained model with the configured planner at several
iteration counts and prints the objective *the model itself* assigns to the result, next to
the objective it assigns to the oracle's plan.  No simulator is involved, so nothing here is
model error: if the model rates the oracle's plan better than the planner's own plan, or the
model predicts violations for its own plan, the search has not converged and the planning
regret measures the optimiser, not the model (the ``Opt`` term of the regret decomposition).
Needs the gen, train, tasks and oracle stages.
"""
import argparse

import numpy as np
import torch

from icwm.data.dataset import load_for
from icwm.models.train import load_trained, pick_device
from icwm.planning.planner import plan
from icwm.planning.run import Predictor, TaskSet, Variant, _box, _subset, load_oracle
from icwm.utils.config import load_config


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("-c", "--config", required=True)
    ap.add_argument("-m", "--model", required=True)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--tasks", type=int, default=60)
    ap.add_argument("--iters", type=int, nargs="+", default=[5, 12, 20, 30, 40, 60])
    ap.add_argument("overrides", nargs="*")
    a = ap.parse_args()
    cfg = load_config(a.config, a.overrides)
    dev = pick_device(cfg["train"].get("device"))
    ds = load_for(cfg, None)
    wm = load_trained(cfg, a.model, a.seed, dev)
    ts = TaskSet.load(cfg, ds, "test", dev)
    n = min(a.tasks, ts.N)
    ts = _subset(ts, np.arange(n))
    tb = ts.batch()
    co, ca = torch.as_tensor(ts.ctx_obs, device=dev), torch.as_tensor(ts.ctx_act, device=dev)
    var = Variant("none", {"kind": "none"}, Predictor(wm, [], None, int(cfg["plan"].get("rollout_chunk", 16384))), ts.task)
    tol = float(cfg["plan"]["task"].get("viol_tol", 0.1))
    base = cfg["plan"]["planner"]
    print(f"{a.model} seed {a.seed}, {n} test tasks, planner {base}")
    Jo = None
    if base.get("method", "cem") in ("cem", "mppi") and cfg["plan"]["oracle"].get("method") != "reference":
        orc = load_oracle(cfg)
        ev = var.evaluate(ts, co, ca, tb, torch.as_tensor(ts.n_act(orc["actions"][:n]), device=dev)[:, None])
        Jo = ev["J_model"][:, 0].cpu().numpy()
        print(f"model's objective at the oracle's plan: mean {Jo.mean():.4g}, median {np.median(Jo):.4g}")
    print(f"{'box':>6} {'iters':>6} {'J_model mean':>13} {'median':>9} {'model predicts violation':>25}" + ("  worse than oracle's plan" if Jo is not None else ""))
    for box in ("full", "train"):
        lo, hi = _box(ts, ds.meta, box, dev)
        for it in a.iters:
            res = plan(var.objective(ts, co, ca, tb), tb.a_prev, ts.H, {**base, "iters": it}, 0, lo, hi, base.get("chunk"))
            e = var.evaluate(ts, co, ca, tb, res["actions"][:, None])
            J, v = e["J_model"][:, 0].cpu().numpy(), e["viol_model"][:, 0].cpu().numpy()
            line = f"{box:>6} {it:>6} {J.mean():>13.4g} {np.median(J):>9.4g} {np.mean(v > tol):>25.2f}"
            if Jo is not None:
                line += f"  {np.mean(J > Jo + 1e-9):>24.2f}"
            print(line, flush=True)


if __name__ == "__main__":
    main()
