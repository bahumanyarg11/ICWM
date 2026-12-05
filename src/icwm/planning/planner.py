"""Batched sampling-based planners (CEM and MPPI) over piecewise-constant action sequences.

The planner is a black-box minimiser of ``objective(actions[N, P, H, A]) -> [N, P]`` for N
task instances at once, with actions normalised to [-1, 1] over the allowed box.  It
never sees whether the objective comes from a learned model or the simulator, so the
oracle planner is the same code with the simulator plugged in.
"""
from __future__ import annotations

from typing import Callable

import torch


def expand_knots(knots: torch.Tensor, repeat: int, H: int) -> torch.Tensor:
    """[..., n_knots, A] -> [..., H, A] by holding each knot for ``repeat`` steps."""
    return knots.repeat_interleave(repeat, dim=-2)[..., :H, :]


@torch.no_grad()
def plan(objective: Callable[[torch.Tensor], torch.Tensor], init: torch.Tensor, H: int, pcfg: dict, seed: int,
         lo: torch.Tensor | None = None, hi: torch.Tensor | None = None, chunk: int | None = None,
         init_seq: torch.Tensor | None = None) -> dict:
    """Minimise ``objective`` from the initial mean ``init[N, A]`` (held over the horizon).

    ``pcfg``: ``method`` (cem | mppi | random), ``population``, ``iters``, ``elites``,
    ``init_std``, ``min_std``, ``momentum``, ``action_repeat``, ``temperature`` (mppi).
    ``lo``/``hi`` ([A], normalised) restrict the box.  ``init_seq`` [N, H, A] starts the search
    from a given sequence instead of holding ``init`` (warm start in closed loop; the spread
    is then ``warm_std``).  Returns the best sequence ever
    evaluated per instance (``actions[N, H, A]``), its objective and the number of
    objective evaluations per instance.

    ``refine``: a list of ``{action_repeat, iters, std}`` stages run after the main search, each
    started from the best sequence so far with spread ``std`` at a finer ``action_repeat``
    (coarse-to-fine).  The coarse search finds the basin cheaply in few dimensions; the fine
    stages remove the error of holding each action for several steps, which no amount of
    coarse search can (D-32).  Every stage evaluates its starting sequence, so the objective never
    increases.  A warm-started search (``init_seq``) runs once, at the finest resolution.
    """
    refine = list(pcfg.get("refine") or [])
    if refine and pcfg.get("method", "cem") != "random":
        base = {k: v for k, v in pcfg.items() if k != "refine"}
        reps = [int(base.get("action_repeat", 1))] + [int(r["action_repeat"]) for r in refine]
        if any(b >= a or a % b for a, b in zip(reps, reps[1:])):
            raise ValueError(f"planner.refine: each action_repeat must divide the one before it, got {reps}")
        if init_seq is not None:                            # warm start: the given plan is already fine-grained
            return plan(objective, init, H, {**base, "action_repeat": reps[-1]}, seed, lo, hi, chunk, init_seq)
        res = plan(objective, init, H, base, seed, lo, hi, chunk)
        for k, r in enumerate(refine):
            stage = {**base, "action_repeat": int(r["action_repeat"]), "iters": int(r["iters"]),
                     "warm_std": float(r.get("std", 0.1))}
            nxt = plan(objective, init, H, stage, seed + 104729 * (k + 1), lo, hi, chunk, res["actions"])
            res = {"actions": nxt["actions"], "J": nxt["J"], "n_eval": res["n_eval"] + nxt["n_eval"]}
        return res
    N, A = init.shape
    dev, dtype = init.device, init.dtype
    method = pcfg.get("method", "cem")
    P, iters = int(pcfg["population"]), int(pcfg.get("iters", 5))
    if method == "random":
        iters = 1
    rep = int(pcfg.get("action_repeat", 1))
    n_knots = -(-H // rep)
    n_elite = max(2, int(pcfg.get("elites", max(2, P // 10))))
    lo = torch.full((A,), -1.0, device=dev, dtype=dtype) if lo is None else lo.to(dev, dtype)
    hi = torch.full((A,), 1.0, device=dev, dtype=dtype) if hi is None else hi.to(dev, dtype)
    gen = torch.Generator(device="cpu").manual_seed(int(seed))
    if init_seq is None:
        mean = init.clamp(lo, hi)[:, None].expand(N, n_knots, A).clone()
        std0 = float(pcfg.get("init_std", 0.5))
    else:                                                   # one value per knot: the action at the knot's first step
        mean = init_seq.to(dev, dtype)[:, ::rep][:, :n_knots].clamp(lo, hi).clone()
        std0 = float(pcfg.get("warm_std", pcfg.get("init_std", 0.5)))
    std = torch.full((N, n_knots, A), std0, device=dev, dtype=dtype) * (hi - lo) / 2
    min_std, mom = float(pcfg.get("min_std", 0.02)), float(pcfg.get("momentum", 0.1))
    best_J = torch.full((N,), float("inf"), device=dev, dtype=dtype)
    best_k = mean.clone()
    n_eval = 0

    def evaluate(knots: torch.Tensor) -> torch.Tensor:
        acts = expand_knots(knots, rep, H)
        if chunk is None or knots.shape[1] <= chunk:
            return objective(acts)
        return torch.cat([objective(acts[:, s:s + chunk]) for s in range(0, acts.shape[1], chunk)], 1)

    for it in range(iters):
        noise = torch.randn((N, P, n_knots, A), generator=gen, dtype=dtype).to(dev)
        if method == "random":   # uniform over the box: the "random shooting" reference
            cand = lo + (hi - lo) * torch.rand((N, P, n_knots, A), generator=gen, dtype=dtype).to(dev)
        else:
            cand = (mean[:, None] + std[:, None] * noise).clamp(lo, hi)
        cand[:, 0] = mean                                  # always evaluate the current mean
        if it > 0:
            cand[:, 1] = best_k                            # and keep the incumbent
        J = evaluate(cand)
        J = torch.nan_to_num(J, nan=float("inf"), posinf=float("inf"))
        n_eval += P
        jmin, imin = J.min(1)
        better = jmin < best_J
        best_J = torch.where(better, jmin, best_J)
        best_k = torch.where(better[:, None, None], cand[torch.arange(N, device=dev), imin], best_k)
        if method == "cem":
            idx = J.topk(n_elite, dim=1, largest=False).indices
            elite = cand.gather(1, idx[:, :, None, None].expand(-1, -1, n_knots, A))
            mean = mom * mean + (1 - mom) * elite.mean(1)
            std = (mom * std + (1 - mom) * elite.std(1)).clamp_min(min_std)
        elif method == "mppi":
            finite = torch.isfinite(J)
            Jf = torch.where(finite, J, torch.full_like(J, float("inf")))
            base = Jf.min(1, keepdim=True).values
            spread = (torch.where(finite, J, base) - base).std(1, keepdim=True).clamp_min(1e-9)
            w = torch.softmax(-(Jf - base) / (float(pcfg.get("temperature", 0.5)) * spread), 1)
            w = torch.nan_to_num(w, nan=0.0)
            new_mean = (w[:, :, None, None] * cand).sum(1)
            var = (w[:, :, None, None] * (cand - new_mean[:, None]) ** 2).sum(1)
            mean = mom * mean + (1 - mom) * new_mean
            std = (mom * std + (1 - mom) * var.sqrt()).clamp_min(min_std)
    return {"actions": expand_knots(best_k, rep, H), "J": best_J, "n_eval": n_eval}
