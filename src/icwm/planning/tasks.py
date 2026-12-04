"""Config-driven control tasks: track targets under path constraints.

One generic task covers both domains.  Costs and constraints are functions of an
observation trajectory, so the *same* code scores a model's imagined rollout and the
simulator's true replay.

    stage cost   c_h = mean_i ((|o_h[i] - ref_h[i]| + r_h[i]) / scale_i)^2 + w * |a_h - a_{h-1}|^2
    constraints  g_h = (c . o_h - max) / scale   (and ``min`` / ``rate_max`` forms);  g <= 0 is feasible
    objective    J   = mean_h c_h + mu * mean_h sum_c (relu(g) + relu(g)^2)

``r`` is an optional tube radius (zero when planning without bounds): the cost becomes
its worst case inside the tube and every constraint is tightened by the radius of the
quantity it limits, so a plan that is feasible for the tightened problem is feasible
for the true system whenever the tube covers it.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import torch


@dataclass
class TaskBatch:
    """Per-instance data for N task instances (torch, on the planning device)."""
    ref: torch.Tensor       # [N, H, Dt]  reference for the tracked dims
    obs0: torch.Tensor      # [N, D]      observation at the planning step
    a_prev: torch.Tensor    # [N, A]      last applied action, normalised to [-1, 1]

    def slice(self, h0: int) -> "TaskBatch":
        return TaskBatch(self.ref[:, h0:], self.obs0, self.a_prev)


class TrackTask:
    def __init__(self, tcfg: dict, sim_meta: dict):
        self.cfg = tcfg
        self.H = int(tcfg["horizon"])
        spec = sim_meta["obs_spec"]
        names = spec["names"]
        self.D = len(names)
        self.names = names
        dims, scales, self.track_specs = [], [], []
        for tr in tcfg["track"]:
            if "group" in tr:
                a, b = spec["profiles"][tr["group"]]
                idx = list(range(a, b))
            else:
                idx = [names.index(tr["var"])]
            self.track_specs.append((tr, idx))
            dims += idx
            scales += [float(tr["scale"])] * len(idx)
        self.track_dims = np.array(dims)
        self.track_scale = np.array(scales)
        self.smooth = float(tcfg.get("action_smooth", 0.0))
        self.mu = float(tcfg.get("penalty", 100.0))
        self.cons = []
        for c in tcfg.get("constraints", []):
            w = np.zeros(self.D)
            for var, coef in c["expr"].items():
                w[names.index(var)] = float(coef)
            kind = "max" if "max" in c else "min" if "min" in c else "rate_max"
            self.cons.append({"name": c["name"], "w": w, "kind": kind, "bound": float(c[kind]),
                              "scale": float(c.get("scale", 1.0))})
        cdims = np.nonzero(np.sum([np.abs(c["w"]) for c in self.cons], 0) > 0)[0] if self.cons else np.array([], int)
        #: observation dims whose prediction error matters for this task (tracked or constrained)
        self.task_dims = np.unique(np.concatenate([self.track_dims, cdims])).astype(int)

    # -- instances ---------------------------------------------------------------------------
    def make_reference(self, rng: np.random.Generator, obs0: np.ndarray, pool: np.ndarray | None = None,
                       reachable: np.ndarray | None = None) -> np.ndarray:
        """Reference ``[H, Dt]`` for one instance.

        ``target.range``: a random level, approached at ``ramp`` per step.
        ``target.source: dataset``: the values of a random training observation from ``pool[n, D]``.
        ``target.source: reachable``: the trajectory ``reachable[H, D]`` of a hidden reference
        programme simulated from the task state, so zero tracking error is attainable
        (``at: final`` tracks only its end state)."""
        H = self.H
        parts = []
        donor = pool[rng.integers(len(pool))] if pool is not None else None
        for tr, idx in self.track_specs:
            tgt = tr.get("target", {})
            start = obs0[idx]
            if tgt.get("source") == "reachable":
                if reachable is None:
                    raise ValueError("target.source=reachable needs a simulated reference trajectory")
                parts.append(np.broadcast_to(reachable[-1, idx], (H, len(idx))).copy() if tgt.get("at") == "final"
                             else reachable[:, idx].copy())
                continue
            if "range" in tgt:
                goal = np.full(len(idx), rng.uniform(*tgt["range"]))
            elif tgt.get("source") == "dataset":
                if donor is None:
                    raise ValueError("target.source=dataset needs a pool of observations")
                goal = donor[idx]
            else:
                goal = np.full(len(idx), float(tgt["value"]))
            ramp = tr.get("ramp")
            steps = np.arange(1, H + 1)[:, None]
            if ramp is None:
                parts.append(np.broadcast_to(goal, (H, len(idx))).copy())
            else:  # move from the current value toward the goal at `ramp` per step, then hold
                parts.append(start + np.clip(goal - start, -float(ramp) * steps, float(ramp) * steps))
        return np.concatenate(parts, -1)

    # -- cost / constraints (torch; leading dims arbitrary, then [H, D]) --------------------------
    def _t(self, v, ref):
        return torch.as_tensor(v, dtype=ref.dtype, device=ref.device)

    def stage_cost(self, obs: torch.Tensor, act_n: torch.Tensor, tb: TaskBatch, radius: torch.Tensor | None = None):
        """obs [N, P, H, D], act_n [N, P, H, A] (normalised), returns [N, P, H]."""
        dims = torch.as_tensor(self.track_dims, device=obs.device)
        err = (obs[..., dims] - tb.ref[:, None]).abs()
        if radius is not None:
            err = err + radius[..., dims]
        cost = ((err / self._t(self.track_scale, obs)) ** 2).mean(-1)
        if self.smooth > 0:
            prev = torch.cat([tb.a_prev[:, None, None].expand(-1, act_n.shape[1], -1, -1), act_n[:, :, :-1]], 2)
            cost = cost + self.smooth * ((act_n - prev) ** 2).mean(-1)
        return cost

    def constraints(self, obs: torch.Tensor, tb: TaskBatch, radius: torch.Tensor | None = None):
        """Returns g [N, P, H, C] (<= 0 feasible), tightened by ``radius`` if given."""
        if not self.cons:
            return obs.new_zeros(*obs.shape[:-1], 0)
        out = []
        for c in self.cons:
            w = self._t(c["w"], obs)
            v = obs @ w
            r = (radius @ w.abs()) if radius is not None else torch.zeros_like(v)
            if c["kind"] == "max":
                g = v - c["bound"] + r
            elif c["kind"] == "min":
                g = c["bound"] - v + r
            else:
                v0 = (tb.obs0 @ w)[:, None, None].expand(-1, v.shape[1], 1)
                prev = torch.cat([v0, v[..., :-1]], -1)
                r_prev = torch.cat([torch.zeros_like(r[..., :1]), r[..., :-1]], -1)
                g = (v - prev).abs() - c["bound"] + r + r_prev
            out.append(g / c["scale"])
        return torch.stack(out, -1)

    def objective(self, obs, act_n, tb: TaskBatch, radius=None, margin=None) -> dict:
        """Returns per-plan ``J`` = cost + penalty and its parts, each [N, P].

        ``margin`` [N, P, H, C] (in the scaled units of ``g``) tightens every constraint directly,
        ``g + margin <= 0``, and leaves the cost at its nominal value: safety is made robust, the
        objective is not distorted (docs/decisions.md D-30).
        """
        cost = self.stage_cost(obs, act_n, tb, radius).mean(-1)
        g = self.constraints(obs, tb, radius)
        if margin is not None:
            g = g + margin
        viol = torch.relu(g)
        pen = self.mu * (viol + viol ** 2).sum(-1).mean(-1) if g.shape[-1] else torch.zeros_like(cost)
        vmax = viol.flatten(-2).max(-1).values if g.shape[-1] else torch.zeros_like(cost)
        return {"J": cost + pen, "cost": cost, "viol": vmax}
