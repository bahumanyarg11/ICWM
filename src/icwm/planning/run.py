"""Stages ``oracle`` and ``plan``: plan inside a model, replay in the simulator, measure the gap.

For every task instance (a test-trajectory state plus a reference to track) and every
planner variant this records what the model predicted for its own plan and what the
simulator actually did:

    J_model  objective of the plan under the model's mean prediction (no pessimism terms)
    J_true   the same objective evaluated on the simulator replay of the plan
    J_pess   the pessimistic objective the planner minimised (tube / penalty included)
    covered  whether the true trajectory stayed inside the conformal tube (tube variants)

The oracle stage runs the same planner directly in the simulator.  The analysis then
forms regret and its exact decomposition (docs/novelty_and_positioning.md, section 4).
"""
from __future__ import annotations

import time
from pathlib import Path

import numpy as np
import torch

from icwm import paths
from icwm.conformal.core import (
    conformal_quantile,
    coverage,
    horizon_scale,
    ltt_certify_set,
    ltt_select,
    selection_adjusted_alpha,
    tube_scores,
)
from icwm.data.dataset import Dataset, Split, branch_sequences, load_for
from icwm.data.generate import KINDS, replay_to
from icwm.eval.counterfactual import train_reference
from icwm.models.base import WorldModel
from icwm.models.train import load_trained, pick_device, set_cpu_threads
from icwm.planning.planner import plan
from icwm.planning.tasks import TaskBatch, TrackTask
from icwm.sims.base import SimulationError, Simulator, make_sim
from icwm.utils.io import provenance, read_json, rng_for, save_npz, write_json


# ---------------------------------------------------------------------------------------------
# Task instances
# ---------------------------------------------------------------------------------------------
class TaskSet:
    """N task instances drawn deterministically from one split.

    Building a task set needs the simulator (exact states by replaying trajectories, and
    for ``target.source: reachable`` a hidden reference programme that is simulated to
    produce a target known to be attainable).  It is therefore built once by the
    ``tasks`` stage and cached; every later stage loads the cache.
    """

    def __init__(self, cfg: dict, ds: Dataset, split: str, device: torch.device, K: int | None = None):
        self.cfg, self.split_name, self.device = cfg, split, device
        self.task = TrackTask(cfg["plan"]["task"], ds.meta["sim"])
        self.H = self.task.H
        self.K = K or _contexts(cfg)
        lo, hi = np.array(ds.meta["sim"]["act_low"]), np.array(ds.meta["sim"]["act_high"])
        self.act_mid, self.act_half = 0.5 * (lo + hi), 0.5 * (hi - lo)
        self._states = None

    # -- construction / cache ---------------------------------------------------------------------
    @staticmethod
    def cache_path(cfg: dict, split: str) -> Path:
        return paths.task_dir(cfg) / f"{split}.pkl"

    @classmethod
    def build(cls, cfg: dict, ds: Dataset, split: str, n_tasks: int, sim: Simulator) -> "TaskSet":
        self = cls(cfg, ds, split, torch.device("cpu"))
        sp: Split = ds.splits[split]
        H, K, T = self.H, self.K, sp.act.shape[1]
        seed = int(cfg["data"]["seed"])
        pool = ds.splits["train"].obs[:, ::8].reshape(-1, sp.obs.shape[-1])
        reachable = [tr.get("target", {}) for tr in cfg["plan"]["task"]["track"] if tr.get("target", {}).get("source") == "reachable"]
        rows, t0s, refs, ref_acts, states = [], [], [], [], []
        # one task per trajectory, in trajectory order, skipping trajectories that never satisfy the
        # level constraints (a task that starts infeasible measures nothing about the planner)
        for r in range(len(sp)):
            if len(rows) == n_tasks:
                break
            tid = int(sp.traj_id[r])
            t0 = self._pick_t0(rng_for(seed, "task-t0", tid), sp.obs[r], max(K, 1), T - H)
            if t0 is None:
                continue
            obs, _, _ = replay_to(sim, cfg["data"], tid, t0, int(sp.attempt[r]))
            if not np.allclose(obs[-1], sp.obs[r, t0], rtol=1e-9, atol=1e-12):
                raise RuntimeError(f"replay of trajectory {tid} does not reproduce the dataset")
            state = sim.get_state()
            rng = rng_for(seed, "task-ref", tid)
            ref_obs, ref_act = None, None
            if reachable:
                # hidden reference programme: its trajectory is the target, so the optimum is attainable
                dist = reachable[0].get("dist", "train")
                for _ in range(int(reachable[0].get("tries", 20))):
                    d = dist if dist != "mixed" else ("ood" if rng.random() < 0.5 else "train")
                    cand = sim.sample_programme(rng, H, d, state=state)
                    sim.set_state(state)
                    try:
                        traj = sim.rollout(cand)
                    except SimulationError:
                        continue
                    if self._path_feasible(traj, sp.obs[r, t0]):
                        ref_obs, ref_act = traj, cand
                        break
                if ref_obs is None:
                    continue
            rows.append(r)
            t0s.append(t0)
            states.append(sim.export_state(state))
            refs.append(self.task.make_reference(rng, sp.obs[r, t0], pool, ref_obs))
            ref_acts.append(ref_act if ref_act is not None else np.full((H, sp.act.shape[-1]), np.nan))
        if not rows:
            raise RuntimeError(f"no feasible task in split '{split}': relax plan.task.constraints")
        self._fill(sp, np.array(rows), np.array(t0s), np.stack(refs), np.stack(ref_acts))
        self._exported = states
        import pickle

        from icwm.utils.io import atomic_write_bytes
        atomic_write_bytes(self.cache_path(cfg, split), pickle.dumps(
            {"rows": self.rows, "t0": self.t0, "traj": self.traj, "ref": self.ref, "ref_act": self.ref_act,
             "states": states, "K": K, "task": cfg["plan"]["task"]}))
        return self

    @classmethod
    def load(cls, cfg: dict, ds: Dataset, split: str, device: torch.device, n: int | None = None) -> "TaskSet":
        import pickle
        f = cls.cache_path(cfg, split)
        if not f.exists():
            raise FileNotFoundError(f"{f} missing: run the 'tasks' stage first")
        with open(f, "rb") as fh:
            c = pickle.load(fh)
        if c["task"] != cfg["plan"]["task"] or c["K"] != _contexts(cfg):
            raise RuntimeError(f"{f} was built for a different task definition; delete it and rerun the 'tasks' stage")
        self = cls(cfg, ds, split, device)
        sp = ds.splits[split]
        if not np.array_equal(sp.traj_id[c["rows"]], c["traj"]):
            raise RuntimeError("task cache does not match the dataset")
        self._fill(sp, c["rows"], c["t0"], c["ref"], c["ref_act"])
        self._exported = c["states"]
        return self if n is None else _subset(self, np.arange(min(n, self.N)))

    def _fill(self, sp: Split, rows, t0, ref, ref_act) -> None:
        K, H = self.K, self.H
        self.rows, self.t0, self.ref, self.ref_act = rows, t0, ref, ref_act
        self.traj, self.attempt = sp.traj_id[rows], sp.attempt[rows]
        k = np.arange(-(K - 1), 1)
        self.ctx_obs = sp.obs[rows[:, None], t0[:, None] + k]                 # [N, K, D], last = obs at t0
        self.ctx_act = sp.act[rows[:, None], t0[:, None] + k[:-1]]            # [N, K-1, A]
        self.a_prev = sp.act[rows, t0 - 1]                                    # [N, A]
        self.fact_act = sp.act[rows[:, None], t0[:, None] + np.arange(H)]
        self.fact_obs = sp.obs[rows[:, None], t0[:, None] + 1 + np.arange(H)]
        self.N = len(rows)

    def _level_g(self, obs: np.ndarray) -> np.ndarray:
        """Worst scaled level-constraint value per row of ``obs[..., D]`` (<= 0 is feasible)."""
        g = np.full(obs.shape[:-1], -np.inf)
        for c in self.task.cons:
            if c["kind"] == "rate_max":
                continue
            v = obs @ c["w"]
            g = np.maximum(g, ((v - c["bound"]) if c["kind"] == "max" else (c["bound"] - v)) / c["scale"])
        return g

    def _pick_t0(self, rng: np.random.Generator, obs: np.ndarray, lo: int, hi: int) -> int | None:
        """Random start step whose state satisfies the level constraints with a margin (None if the
        trajectory has no such step)."""
        margin = float(self.task.cfg.get("init_margin", 0.5))
        cand = np.arange(lo, hi + 1)
        ok = cand[self._level_g(obs)[cand] <= -margin]
        return int(rng.choice(ok)) if len(ok) else None

    def _path_feasible(self, traj: np.ndarray, obs0: np.ndarray) -> bool:
        t = torch.as_tensor(traj)[None, None]
        tb = TaskBatch(torch.zeros(1, self.H, len(self.task.track_dims), dtype=torch.float64),
                       torch.as_tensor(obs0)[None], torch.zeros(1, len(self.act_mid), dtype=torch.float64))
        g = self.task.constraints(t, tb)
        return bool((g <= 0).all()) if g.numel() else True

    def n_act(self, a):
        return (a - self.act_mid) / self.act_half

    def d_act(self, a):
        return a * self.act_half + self.act_mid

    def batch(self, idx=None) -> TaskBatch:
        idx = slice(None) if idx is None else idx
        t = lambda x: torch.as_tensor(x, dtype=torch.float64, device=self.device)  # noqa: E731
        return TaskBatch(t(self.ref[idx]), t(self.ctx_obs[idx, -1]), t(self.n_act(self.a_prev[idx])))

    def states(self, sim: Simulator) -> list:
        """Simulator states at each task's start, restored from the cached exports."""
        if self._states is None:
            self._states = [sim.import_state(e) for e in self._exported]
        return self._states


def replay(sim: Simulator, states: list, actions: np.ndarray) -> np.ndarray:
    """True observations ``[N, H, D]`` of physical ``actions[N, H, A]`` from each state (NaN on failure)."""
    return sim.rollout_many(states, actions)


_WORKER_SIM: Simulator | None = None


def _replay_init(sim_cfg: dict, counter) -> None:
    global _WORKER_SIM
    from icwm.cli import _pin_worker
    _pin_worker(counter)
    _WORKER_SIM = make_sim(sim_cfg)


def _replay_one(args) -> np.ndarray:
    exported, actions = args
    return _WORKER_SIM.rollout_from(_WORKER_SIM.import_state(exported), actions[None])[0]


class Replayer:
    """Replays plans in the simulator, optionally on a pool of worker processes.

    A slow simulator (TORAX: ~0.1 s per control interval) would otherwise leave the GPU of a
    planning job idle while one core replays hundreds of plans.  Each worker owns a simulator;
    states travel in their exported (picklable) form, so results are identical to serial replay.
    """

    def __init__(self, cfg: dict, sim: Simulator):
        self.sim = sim
        self.workers = int(cfg["plan"].get("replay_workers", 1))
        self.pool = None
        if self.workers > 1:
            import multiprocessing as mp
            ctx = mp.get_context("spawn")
            self.pool = ctx.Pool(self.workers, initializer=_replay_init, initargs=(cfg["sim"], ctx.Value("i", 0)))

    def __call__(self, ts: "TaskSet", actions: np.ndarray) -> np.ndarray:
        if self.pool is None:
            return replay(self.sim, ts.states(self.sim), actions)
        return np.stack(self.pool.map(_replay_one, [(ts._exported[j], actions[j]) for j in range(ts.N)]))

    def close(self) -> None:
        if self.pool is not None:
            self.pool.close()
            self.pool.join()


# ---------------------------------------------------------------------------------------------
# Predictions with uncertainty
# ---------------------------------------------------------------------------------------------
class Predictor:
    """Mean prediction of the model under test plus, if available, member predictions
    (other seeds of the same architecture, or the model's own ensemble members)."""

    def __init__(self, wm: WorldModel, others: list[WorldModel], knn_ref: np.ndarray | None, chunk: int = 16384):
        self.wm, self.others, self.chunk = wm, others, chunk
        self.has_members = bool(others) or wm.net.is_ensemble
        self.knn_ref = None if knn_ref is None else torch.as_tensor(knn_ref, dtype=torch.float32, device=wm.device)
        self.knn_base = None
        if self.knn_ref is not None:
            d = torch.cdist(self.knn_ref[:1000], self.knn_ref)
            self.knn_base = d.topk(2, largest=False).values[:, 1].median().clamp_min(1e-6)

    def __call__(self, ctx_obs, ctx_act, act_phys, need_members: bool = False):
        """ctx_obs [N, K, D], act_phys [N, P, H, A] -> mean [N, P, H, D], members [E, N, P, H, D] | None."""
        N, P, H, A = act_phys.shape
        co = ctx_obs[:, None].expand(-1, P, -1, -1).reshape(N * P, *ctx_obs.shape[1:])
        ca = ctx_act[:, None].expand(-1, P, -1, -1).reshape(N * P, *ctx_act.shape[1:])
        af = act_phys.reshape(N * P, H, A)
        means, membs = [], []
        for s in range(0, N * P, self.chunk):
            sl = slice(s, s + self.chunk)
            if need_members and self.wm.net.is_ensemble:
                m = self.wm.predict_t(co[sl], ca[sl], af[sl], members=True)
                means.append(m.mean(0))
                membs.append(m)
            else:
                means.append(self.wm.predict_t(co[sl], ca[sl], af[sl]))
                if need_members and self.has_members:
                    membs.append(torch.stack([means[-1]] + [o.predict_t(co[sl], ca[sl], af[sl]) for o in self.others]))
        mean = torch.cat(means).reshape(N, P, H, -1)
        members = torch.cat(membs, 1).reshape(-1, N, P, H, mean.shape[-1]) if membs else None
        return mean, members

    def knn(self, mean: torch.Tensor, act_phys: torch.Tensor, obs0: torch.Tensor) -> torch.Tensor:
        """Running mean over the rollout of the nearest-neighbour distance of each visited
        (state, action) pair to the training data, in units of the typical training spacing."""
        norm = self.wm.norm
        prev = torch.cat([obs0[:, None, None].expand(-1, mean.shape[1], -1, -1), mean[:, :, :-1]], 2)
        q = torch.cat([norm.n_obs(prev), norm.n_act(act_phys)], -1).float().reshape(-1, self.knn_ref.shape[1])
        d = torch.cat([torch.cdist(q[s:s + 8192], self.knn_ref).min(1).values for s in range(0, len(q), 8192)])
        d = (d / self.knn_base).reshape(mean.shape[:3]).double()
        return d.cumsum(-1) / torch.arange(1, d.shape[-1] + 1, device=d.device)


class Tube:
    """Calibrated tube ``radius = q * sigma`` with ``sigma`` built from a scale rule.

    const: sigma = base[h, d]                     (width follows the average error growth)
    ens:   sigma = member std + floor * base      (wider where the members disagree)
    knn:   sigma = base * (1 + excess distance of the visited states from the training data)
    """

    def __init__(self, kind: str, base: np.ndarray, q: float, floor: float = 0.1):
        self.kind, self.base, self.q, self.floor = kind, base, float(q), floor

    def sigma(self, pred: Predictor, mean, members, act_phys, obs0):
        H = mean.shape[-2]
        base = torch.as_tensor(self.base[:H], dtype=mean.dtype, device=mean.device)
        if self.kind == "const":
            return base.expand_as(mean)
        if self.kind == "ens":
            return members.std(0) + self.floor * base
        if self.kind == "knn":
            return base * (1.0 + torch.relu(pred.knn(mean, act_phys, obs0) - 1.0))[..., None]
        raise ValueError(self.kind)

    def with_q(self, q: float) -> "Tube":
        return Tube(self.kind, self.base, q, self.floor)


class ConTube:
    """Calibrated margin on the constraint functions themselves: ``g_true <= g_pred + q * sigma``.

    A state tube tightens a constraint by the worst case over a box of states.  For a rate limit
    that is ``r_t + r_{t-1}`` although consecutive errors are almost equal and cancel, and for a
    linear combination it is ``|w| . r``.  Calibrating the error of ``g`` directly is the same
    conformal argument applied to the quantity that decides safety, and it is one-sided: only
    under-predicting a constraint is a failure.

    const: sigma = base[h, c]                          (shape of the constraint error along the horizon)
    ens:   sigma = member std of g + floor * base      (wider where the members disagree about g)
    """

    def __init__(self, kind: str, base: np.ndarray, q: float, floor: float = 0.1):
        self.kind, self.base, self.q, self.floor = kind, base, float(q), floor

    def sigma(self, task: TrackTask, mean, members, tb: TaskBatch):
        H = mean.shape[-2]
        base = torch.as_tensor(self.base[:H], dtype=mean.dtype, device=mean.device)
        if self.kind == "const":
            return base.expand(*mean.shape[:-1], base.shape[-1])
        if self.kind == "ens":
            return torch.stack([task.constraints(m, tb) for m in members]).std(0) + self.floor * base
        raise ValueError(self.kind)

    def with_q(self, q: float) -> "ConTube":
        return ConTube(self.kind, self.base, q, self.floor)


def constraint_scores(g_err: np.ndarray, sigma: np.ndarray) -> np.ndarray:
    """One-sided score ``max_{h, c} (g_true - g_pred)_+ / sigma`` per rollout."""
    return (np.maximum(g_err, 0.0) / sigma).reshape(len(g_err), -1).max(1)


def uncertainty(members: torch.Tensor, obs_std: np.ndarray) -> torch.Tensor:
    """Scalar disagreement per step, [N, P, H]: RMS over dims of the member std in training-std units."""
    s = members.std(0) / torch.as_tensor(obs_std, dtype=members.dtype, device=members.device)
    return (s ** 2).mean(-1).sqrt()


# ---------------------------------------------------------------------------------------------
# Planner objectives for the variants
# ---------------------------------------------------------------------------------------------
class Variant:
    """One way of planning with a model.  ``kind``:

    none       plain objective on the model mean (the exploitable default)
    ens_mean   objective on the member-mean prediction (ensembling without pessimism)
    mopo       + lam * mean disagreement                      (soft penalty, Yu et al. 2020)
    morel      + kappa if disagreement ever exceeds a threshold (hard truncation, Kidambi et al. 2020)
    conformal  worst-case objective inside a calibrated tube (cost inflated, constraints tightened);
               with ``mode: horizon`` the tube is used instead to cut each plan's horizon where its
               width exceeds ``tau`` (state-dependent trust horizon, in the spirit of HALT): cost
               and constraints count only up to that step and the last trusted cost is held.
    """

    def __init__(self, name: str, vcfg: dict, pred: Predictor, task: TrackTask, tube: Tube | None = None,
                 lam: float = 0.0, thr: float = float("inf"), tau: float | None = None):
        self.name, self.v, self.pred, self.task, self.tube, self.lam, self.thr = name, vcfg, pred, task, tube, lam, thr
        self.tau = tau
        self.kind = vcfg["kind"]
        self.need_members = self.kind in ("ens_mean", "mopo", "morel") or (tube is not None and tube.kind == "ens")

    def evaluate(self, ts: TaskSet, ctx_obs, ctx_act, tb: TaskBatch, act_n: torch.Tensor) -> dict:
        """act_n [N, P, H, A] normalised -> dict of [N, P] tensors (+ mean, radius)."""
        act_phys = act_n * torch.as_tensor(ts.act_half, device=act_n.device) + torch.as_tensor(ts.act_mid, device=act_n.device)
        mean, members = self.pred(ctx_obs, ctx_act, act_phys, self.need_members)
        plan_mean = members.mean(0) if self.kind == "ens_mean" else mean
        radius = margin = None
        if isinstance(self.tube, ConTube):
            margin = self.tube.q * self.tube.sigma(self.task, mean, members, tb)
        elif self.tube is not None:
            radius = self.tube.q * self.tube.sigma(self.pred, mean, members, act_phys, tb.obs0)
        if self.tau is not None:
            out = self._trust_horizon_objective(plan_mean, act_n, tb, radius)
        else:
            out = self.task.objective(plan_mean, act_n, tb, radius, margin)
        J = out["J"]
        if self.kind in ("mopo", "morel"):
            u = uncertainty(members, self.pred.wm.norm.obs_std)
            J = J + self.lam * u.mean(-1) if self.kind == "mopo" else J + float(self.v.get("kappa", 100.0)) * (u.amax(-1) > self.thr)
        raw = self.task.objective(plan_mean, act_n, tb, None) if (radius is not None or margin is not None) else out
        return {"J_pess": J, "J_model": raw["J"], "cost_model": raw["cost"], "viol_model": raw["viol"],
                "mean": plan_mean, "radius": radius, "margin": margin}

    def _trust_horizon_objective(self, mean, act_n, tb: TaskBatch, radius) -> dict:
        td = torch.as_tensor(self.task.task_dims, device=mean.device)
        std = torch.as_tensor(self.pred.wm.norm.obs_std, dtype=mean.dtype, device=mean.device)
        width = (radius / std)[..., td].mean(-1)                               # [N, P, H]
        trusted = (width <= self.tau).to(mean.dtype).cumprod(-1)
        c = self.task.stage_cost(mean, act_n, tb)
        last = (trusted.sum(-1, keepdim=True) - 1).clamp(min=0).long()
        held = c.gather(-1, last)                                              # cost at the last trusted step
        cost = (trusted * c + (1 - trusted) * held).mean(-1)
        # beyond its trust horizon a plan is still executed in open loop, so make it hold the last
        # trusted action there instead of leaving those actions unconstrained
        prev = torch.cat([tb.a_prev[:, None, None].expand(-1, act_n.shape[1], -1, -1), act_n[:, :, :-1]], 2)
        cost = cost + float(self.v.get("tail_hold", 10.0)) * ((1 - trusted) * ((act_n - prev) ** 2).mean(-1)).mean(-1)
        g = self.task.constraints(mean, tb)
        viol = torch.relu(g) * trusted[..., None]
        pen = self.task.mu * (viol + viol ** 2).sum(-1).mean(-1) if g.shape[-1] else torch.zeros_like(cost)
        return {"J": cost + pen, "cost": cost, "viol": viol.flatten(-2).amax(-1) if g.shape[-1] else torch.zeros_like(cost)}

    def objective(self, ts: TaskSet, ctx_obs, ctx_act, tb: TaskBatch):
        return lambda act_n: self.evaluate(ts, ctx_obs, ctx_act, tb, act_n)["J_pess"]


def _box(ts: TaskSet, meta: dict, which: str, device):
    if which == "full":
        return None, None
    lo, hi = ts.n_act(np.array(meta["sim"]["act_train_low"])), ts.n_act(np.array(meta["sim"]["act_train_high"]))
    return torch.as_tensor(lo, device=device), torch.as_tensor(hi, device=device)


def programme_candidates(sim: Simulator, ts: TaskSet, states: list, P: int, dist: str, seed: int) -> np.ndarray:
    """P candidate programmes per task drawn from the simulator's programme distribution -- the same
    distribution the calibration branches come from, which is what makes the selection-adjusted
    tube valid for this planner."""
    out = np.empty((ts.N, P, ts.H, len(ts.act_mid)))
    for j, st in enumerate(states):
        rng = rng_for(seed, "prog-cand", int(ts.traj[j]))
        for p in range(P):
            out[j, p] = sim.sample_programme(rng, ts.H, dist, state=st)
    return out


def run_open_loop(var: Variant, ts: TaskSet, sim: Simulator, states: list, pcfg: dict, meta: dict, seed: int,
                  replayer: Replayer | None = None) -> dict:
    """Plan once over the full horizon inside the model, then replay the plan in the simulator."""
    dev = ts.device
    tb = ts.batch()
    ctx_o, ctx_a = torch.as_tensor(ts.ctx_obs, device=dev), torch.as_tensor(ts.ctx_act, device=dev)
    t_start = time.time()
    if pcfg.get("method") == "programme":
        cand = torch.as_tensor(ts.n_act(programme_candidates(sim, ts, states, int(pcfg["population"]),
                                                             pcfg.get("dist", "ood"), seed)), device=dev)
        J = var.evaluate(ts, ctx_o, ctx_a, tb, cand)["J_pess"]
        J = torch.nan_to_num(J, nan=float("inf"))
        best = J.argmin(1)
        act_n, n_eval = cand[torch.arange(ts.N, device=dev), best], cand.shape[1]
    else:
        lo, hi = _box(ts, meta, var.v.get("action_box", pcfg.get("action_box", "full")), dev)
        res = plan(var.objective(ts, ctx_o, ctx_a, tb), tb.a_prev, ts.H, pcfg, seed, lo, hi, pcfg.get("chunk"))
        act_n, n_eval = res["actions"], res["n_eval"]
    plan_seconds = time.time() - t_start
    ev = var.evaluate(ts, ctx_o, ctx_a, tb, act_n[:, None])
    act_phys = ts.d_act(act_n.cpu().numpy())
    true = replayer(ts, act_phys) if replayer is not None else replay(sim, states, act_phys)
    out = score_true(ts, tb, act_n, true)
    out.update({k: ev[k][:, 0].cpu().numpy() for k in ("J_pess", "J_model", "cost_model", "viol_model")})
    out.update(actions=act_phys, n_eval=np.full(ts.N, n_eval), plan_seconds=np.full(ts.N, plan_seconds / ts.N))
    err = np.abs(ev["mean"][:, 0].cpu().numpy() - true)
    td = ts.task.task_dims
    scaled = (err / var.pred.wm.norm.obs_std)[..., td].reshape(ts.N, -1)
    out["pred_err"] = np.where(np.isfinite(scaled).all(1), np.nan_to_num(scaled).max(1), np.nan)
    if ev["radius"] is not None:
        rad = ev["radius"][:, 0].cpu().numpy()
        ok = np.isfinite(true).all((1, 2))
        cov = coverage(np.nan_to_num(err), rad, td)["covered"].astype(float)
        out["covered"] = np.where(ok, cov, 0.0)
        out["radius"] = (rad / var.pred.wm.norm.obs_std)[..., td].mean((1, 2))
    if ev["margin"] is not None:      # constraint-space margin: covered = no constraint under-predicted by more than it
        ok = np.isfinite(true).all((1, 2))
        t = torch.as_tensor(np.nan_to_num(true), dtype=ev["mean"].dtype, device=dev)[:, None]
        g_err = (ts.task.constraints(t, tb) - ts.task.constraints(ev["mean"][:, :1], tb))[:, 0]
        out["covered"] = np.where(ok, (g_err <= ev["margin"][:, 0] + 1e-6).flatten(1).all(1).cpu().numpy().astype(float), 0.0)
        out["radius"] = ev["margin"][:, 0].mean((1, 2)).cpu().numpy()
    return out


def score_true(ts: TaskSet, tb: TaskBatch, act_n: torch.Tensor, true: np.ndarray) -> dict:
    """True objective of plans (NaN where the simulator failed)."""
    fail = ~np.isfinite(true).all((1, 2))
    t = torch.as_tensor(np.nan_to_num(true), device=act_n.device)
    o = ts.task.objective(t[:, None], act_n[:, None], tb)
    res = {"J_true": o["J"][:, 0].cpu().numpy(), "cost_true": o["cost"][:, 0].cpu().numpy(),
           "viol_true": o["viol"][:, 0].cpu().numpy(), "sim_fail": fail.astype(float)}
    for k in ("J_true", "cost_true", "viol_true"):
        res[k] = np.where(fail, np.nan, res[k])
    return res


def run_mpc(var: Variant, ts: TaskSet, sim: Simulator, states: list, pcfg: dict, meta: dict, seed: int,
            replan_every: int = 1) -> dict:
    """Closed loop: re-plan from the true state every ``replan_every`` steps (shrinking horizon).

    With ``warm_start`` in the planner config every re-plan starts from the rest of the previous
    plan (spread ``warm_std``) and runs ``iters`` iterations; the first plan has no predecessor and
    runs ``first_iters``.  Without it each re-plan is a cold start with ``iters`` iterations."""
    dev, H = ts.device, ts.H
    states = list(states)
    hist_o, hist_a = ts.ctx_obs.copy(), ts.ctx_act.copy()
    a_prev = ts.n_act(ts.a_prev.copy())
    true = np.full((ts.N, H, hist_o.shape[-1]), np.nan)
    acts = np.zeros((ts.N, H, len(ts.act_mid)))
    alive = np.ones(ts.N, dtype=bool)
    lo, hi = _box(ts, meta, var.v.get("action_box", pcfg.get("action_box", "full")), dev)
    K = hist_o.shape[1]
    warm, prev = bool(pcfg.get("warm_start", False)), None
    for t in range(0, H, replan_every):
        tb = TaskBatch(torch.as_tensor(ts.ref[:, t:], device=dev), torch.as_tensor(hist_o[:, -1], device=dev),
                       torch.as_tensor(a_prev, device=dev))
        ctx_o, ctx_a = torch.as_tensor(hist_o[:, -K:], device=dev), torch.as_tensor(hist_a[:, hist_a.shape[1] - (K - 1):], device=dev)
        p_t = pcfg if (prev is not None or "first_iters" not in pcfg) else {**pcfg, "iters": int(pcfg["first_iters"])}
        res = plan(var.objective(ts, ctx_o, ctx_a, tb), tb.a_prev, H - t, p_t, seed + 7919 * (t + 1), lo, hi, pcfg.get("chunk"),
                   init_seq=prev)
        if warm:
            prev = res["actions"][:, replan_every:]
            prev = prev if prev.shape[1] > 0 else None
        step_n = res["actions"][:, :replan_every].cpu().numpy()
        for k in range(step_n.shape[1]):
            a_phys = ts.d_act(step_n[:, k])
            new_obs = hist_o[:, -1].copy()
            for j in range(ts.N):
                if not alive[j]:
                    continue
                sim.set_state(states[j])
                try:
                    new_obs[j] = sim.step(a_phys[j])
                    states[j] = sim.get_state()
                except SimulationError:
                    alive[j] = False
            true[alive, t + k] = new_obs[alive]
            acts[:, t + k] = a_phys
            hist_o = np.concatenate([hist_o, new_obs[:, None]], 1)
            hist_a = np.concatenate([hist_a, a_phys[:, None]], 1)
            a_prev = step_n[:, k]
    out = score_true(ts, ts.batch(), torch.as_tensor(ts.n_act(acts), device=dev), true)
    out["actions"] = acts
    return out


# ---------------------------------------------------------------------------------------------
# Open-loop conformal calibration on random programmes
# ---------------------------------------------------------------------------------------------
def calibration_rollouts(pred: Predictor, split: Split, H: int, dists: list[str], need_members: bool,
                         max_traj: int | None = None, exclude_traj: np.ndarray | None = None):
    """Model predictions on the ``seq`` branches of a split.

    ``exclude_traj``: trajectory ids that must not be used (the calibration *tasks*, so that the
    open-loop tube and the planner-in-the-loop test use disjoint trajectories).  ``max_traj``:
    use only the first so many remaining trajectories (calibration-set-size ablation)."""
    K = pred.wm.context
    want = [int(d == "ood") for d in dists]
    allowed = np.ones(len(split), dtype=bool)
    if exclude_traj is not None:
        allowed &= ~np.isin(split.traj_id, exclude_traj)
    if max_traj:
        allowed &= np.cumsum(allowed) <= max_traj
    sel = np.nonzero((split.br_kind == KINDS.index("seq")) & np.isin(split.br_dist, want) & allowed[split.br_row])[0]
    if len(sel) == 0:
        raise ValueError(f"split '{split.name}' has no 'seq' branches with dist in {dists}")
    b_obs, b_act = branch_sequences(split, K - 1)
    b_obs, b_act = b_obs[sel], b_act[sel]
    dev = pred.wm.device
    ctx_o, ctx_a = torch.as_tensor(b_obs[:, :K], device=dev), torch.as_tensor(b_act[:, :K - 1], device=dev)
    fut = torch.as_tensor(b_act[:, K - 1:K - 1 + H], device=dev)
    mean, members = pred(ctx_o, ctx_a, fut[:, None], need_members)
    return {"mean": mean, "members": members, "act": fut[:, None], "obs0": ctx_o[:, -1],
            "true": b_obs[:, K:K + H], "traj": split.traj_id[split.br_row[sel]], "dist": split.br_dist[sel],
            "obs0_np": b_obs[:, K - 1]}


def calibrate_open_loop(cfg: dict, pred: Predictor, ds: Dataset, task: TrackTask, kinds: list[str],
                        exclude_traj: np.ndarray | None = None, ckinds: list[str] | None = None) -> dict:
    """Split-conformal tubes from the calibration split; coverage checked on the test split."""
    ccfg = cfg["plan"]["conformal"]
    alpha, H = float(ccfg["alpha"]), task.H
    dists = ccfg.get("calib_dist", ["train", "ood"])
    ckinds = list(ckinds or [])
    need_members = "ens" in kinds or "ens" in ckinds
    max_traj = ccfg.get("max_calib_traj")
    cal = calibration_rollouts(pred, ds.splits["calib"], H, dists, need_members, max_traj, exclude_traj)
    tst = calibration_rollouts(pred, ds.splits["test"], H, ["train", "ood"], need_members)
    err = np.abs(cal["mean"][:, 0].cpu().numpy() - cal["true"])
    # two halves by trajectory: one fits the shape of the tube, the other its size
    fit = np.array([rng_for(int(cfg["data"]["seed"]), "calib-half", int(i)).random() < 0.5 for i in cal["traj"]])
    if fit.sum() < 2 or (~fit).sum() < 2:
        raise ValueError(f"only {len(fit)} calibration rollouts are left after setting aside the calibration tasks "
                         f"({int(fit.sum())} for the tube shape, {int((~fit).sum())} for its size): raise data.n_traj or "
                         "data.splits.calib, or lower plan.n_calib_tasks")
    base = horizon_scale(err[fit], alpha)
    td = task.task_dims
    out = {"base": base, "alpha": alpha, "n_fit": int(fit.sum()), "n_cal": int((~fit).sum()), "tubes": {}, "ctubes": {}}
    if ckinds:      # the same split-conformal construction on the constraint functions (ConTube)
        def g_parts(r):
            tb = TaskBatch(r["mean"].new_zeros(len(r["true"]), H, len(task.track_dims)), r["obs0"].to(r["mean"].dtype),
                           r["mean"].new_zeros(len(r["true"]), r["act"].shape[-1]))
            t = torch.as_tensor(r["true"], dtype=r["mean"].dtype, device=r["mean"].device)[:, None]
            return tb, (task.constraints(t, tb) - task.constraints(r["mean"], tb))[:, 0].cpu().numpy()
        tb_c, gerr = g_parts(cal)
        tb_t, gerr_t = g_parts(tst)
        out["cbase"] = horizon_scale(gerr[fit], alpha, floor=1e-6)
        for kind in ckinds:
            ct = ConTube(kind, out["cbase"], 1.0, float(ccfg.get("floor", 0.1)))
            sig = ct.sigma(task, cal["mean"], cal["members"], tb_c)[:, 0].cpu().numpy()
            sig_t = ct.sigma(task, tst["mean"], tst["members"], tb_t)[:, 0].cpu().numpy()
            sc, sc_t = constraint_scores(gerr, sig), constraint_scores(gerr_t, sig_t)
            q = conformal_quantile(sc[~fit], alpha)
            rec = {"q": q, "scores_cal": sc[~fit], "scores_test": sc_t, "test_dist": tst["dist"], "cal_dist": cal["dist"][~fit]}
            for dname, dval in (("train", 0), ("ood", 1)):
                m = tst["dist"] == dval
                if m.any():
                    rec[f"coverage_{dname}"] = float(np.mean(sc_t[m] <= q))
                    rec[f"width_{dname}"] = float(np.mean(q * sig_t[m]))
            out["ctubes"][kind] = rec
    err_t = np.abs(tst["mean"][:, 0].cpu().numpy() - tst["true"])
    for kind in kinds:
        tube = Tube(kind, base, 1.0, float(ccfg.get("floor", 0.1)))
        sig = tube.sigma(pred, cal["mean"], cal["members"], cal["act"], cal["obs0"])[:, 0].cpu().numpy()
        scores = tube_scores(err, sig, td)
        q = conformal_quantile(scores[~fit], alpha)
        sig_t = tube.sigma(pred, tst["mean"], tst["members"], tst["act"], tst["obs0"])[:, 0].cpu().numpy()
        scores_t = tube_scores(err_t, sig_t, td)
        # width of the calibrated tube at the end of the horizon, per calibration rollout (trust-horizon threshold)
        width = (q * sig[~fit] / pred.wm.norm.obs_std)[..., td].mean(-1)[:, -1] if np.isfinite(q) else np.zeros(0)
        rec = {"q": q, "scores_cal": scores[~fit], "scores_test": scores_t, "test_dist": tst["dist"], "width_final": width,
               "cal_dist": cal["dist"][~fit], "cal_obs0": cal["obs0_np"][~fit]}
        for dname, dval in (("train", 0), ("ood", 1)):
            m = tst["dist"] == dval
            if m.any():
                rec[f"coverage_{dname}"] = float(np.mean(scores_t[m] <= q))
                rec[f"width_{dname}"] = float(np.mean((q * sig_t[m] / pred.wm.norm.obs_std)[..., td]))
        out["tubes"][kind] = rec
    if need_members or pred.has_members:
        calm = calibration_rollouts(pred, ds.splits["calib"], H, dists, True, max_traj, exclude_traj)
        out["u_max"] = uncertainty(calm["members"], pred.wm.norm.obs_std)[:, 0].amax(-1).cpu().numpy()
    return out


def plan_features(ts_obs0_n: np.ndarray, act_n: np.ndarray) -> np.ndarray:
    """Low-dimensional summary of (state, action sequence) for the density-ratio classifier."""
    d = np.abs(np.diff(act_n, axis=1)).mean(1)
    return np.concatenate([ts_obs0_n, act_n.mean(1), act_n.std(1), act_n.min(1), act_n.max(1), d], -1)


def density_ratio(x_cal: np.ndarray, x_plan: np.ndarray, clip: float = 50.0, l2: float = 1e-2):
    """Likelihood ratio plan/calibration from a logistic-regression domain classifier."""
    X = torch.as_tensor(np.concatenate([x_cal, x_plan]), dtype=torch.float64)
    y = torch.cat([torch.zeros(len(x_cal)), torch.ones(len(x_plan))]).double()
    mu, sd = X.mean(0), X.std(0).clamp_min(1e-6)
    X = (X - mu) / sd
    w = torch.zeros(X.shape[1] + 1, dtype=torch.float64, requires_grad=True)
    opt = torch.optim.LBFGS([w], max_iter=200, line_search_fn="strong_wolfe")

    def closure():
        opt.zero_grad()
        loss = torch.nn.functional.binary_cross_entropy_with_logits(X @ w[:-1] + w[-1], y) + l2 * (w[:-1] ** 2).sum()
        loss.backward()
        return loss
    opt.step(closure)
    with torch.no_grad():
        logit = X @ w[:-1] + w[-1]
        ratio = torch.exp(logit) * (len(x_cal) / len(x_plan))
    r = ratio.clamp(max=clip).numpy()
    return r[:len(x_cal)], r[len(x_cal):]


# ---------------------------------------------------------------------------------------------
# Stage entry points
# ---------------------------------------------------------------------------------------------
def guard_config(out: Path, key) -> None:
    """Refuse to mix partial results of two different configurations in one directory."""
    from icwm.utils.config import config_hash
    f, h = out / "config_hash.txt", config_hash(key)
    if f.exists() and f.read_text().strip() != h:
        raise RuntimeError(f"{out} holds partial results of a different configuration. "
                           "Give the experiment a new `name`, or delete that directory.")
    f.write_text(h)


def ccfg_n_tasks(pc: dict) -> int | None:
    """Number of calibration tasks used for planner-in-the-loop calibration (default: all built)."""
    return pc["conformal"].get("ltt_tasks")


def _contexts(cfg: dict) -> int:
    return max(int(paths.train_cfg(cfg, m)["context"]) for m in cfg["models"])


def run_tasks(cfg: dict) -> Path:
    """Stage ``tasks``: build and cache the test and calibration task sets (states, references)."""
    done = paths.task_dir(cfg) / "DONE.json"
    if done.exists():
        return done
    pc = cfg["plan"]
    ds = load_for(cfg, None)
    sim = make_sim(cfg["sim"])
    t0 = time.time()
    n_test = TaskSet.build(cfg, ds, "test", int(pc["n_tasks"]), sim).N
    n_cal = TaskSet.build(cfg, ds, "calib", int(pc.get("n_calib_tasks", pc["n_tasks"])), sim).N
    write_json(done, {"n_test": n_test, "n_calib": n_cal, "seconds": time.time() - t0, "provenance": provenance(cfg)})
    return done


def n_test_tasks(cfg: dict) -> int:
    f = paths.task_dir(cfg) / "DONE.json"
    return int(read_json(f)["n_test"]) if f.exists() else int(cfg["plan"]["n_tasks"])


def oracle_chunks(cfg: dict) -> int:
    return int(np.ceil(n_test_tasks(cfg) / cfg["plan"]["oracle"].get("chunk", 25)))


def run_oracle(cfg: dict, chunk: int) -> Path:
    """Reference plans for one chunk of test tasks, found with the simulator itself.

    ``oracle.method: reference`` uses the hidden programme that generated a reachable target
    (its tracking error is exactly zero, so no search is needed); otherwise the planner is
    run directly in the simulator.  Either way the analysis uses the best plan known per
    task (oracle or any replayed model plan) as the reference for regret.
    """
    out = paths.oracle_dir(cfg) / f"test_{chunk:04d}.npz"
    if out.exists():
        return out
    set_cpu_threads()
    ocfg = cfg["plan"]["oracle"]
    ds = load_for(cfg, ["train", "test"])
    dev = torch.device("cpu")
    ts = TaskSet.load(cfg, ds, "test", dev)
    sim = make_sim(cfg["sim"])
    size = int(ocfg.get("chunk", 25))
    idx = np.arange(chunk * size, min((chunk + 1) * size, ts.N))
    if len(idx) == 0:       # the array was sized before the task set was built; nothing to do
        print(f"[oracle] chunk {chunk} is beyond the {ts.N} available tasks")
        return out
    sub = _subset(ts, idx)
    states = sub.states(sim)
    t0 = time.time()
    if ocfg.get("method") == "reference":
        if not np.isfinite(sub.ref_act).all():
            raise ValueError("oracle.method=reference needs plan.task.track[*].target.source=reachable")
        acts_n, Js = sub.n_act(sub.ref_act), np.full(len(idx), np.nan)
    else:
        acts, Js = [], []
        for j in range(sub.N):
            tb = sub.batch(slice(j, j + 1))

            def objective(act_n, state=states[j], tb=tb):
                true = sim.rollout_from(state, sub.d_act(act_n[0].numpy()))
                bad = ~np.isfinite(true).all((1, 2))
                J = sub.task.objective(torch.as_tensor(np.nan_to_num(true))[None], act_n, tb)["J"]
                J[0, torch.as_tensor(bad)] = float("inf")
                return J
            lo, hi = _box(sub, ds.meta, ocfg.get("action_box", cfg["plan"]["planner"].get("action_box", "full")), dev)
            res = plan(objective, tb.a_prev, sub.H, ocfg, int(cfg["plan"].get("seed", 0)) + int(sub.traj[j]), lo, hi)
            acts.append(res["actions"][0].numpy())
            Js.append(float(res["J"][0]))
        acts_n, Js = np.stack(acts), np.array(Js)
    sc = score_true(sub, sub.batch(), torch.as_tensor(acts_n), replay(sim, states, sub.d_act(acts_n)))
    fact = score_true(sub, sub.batch(), torch.as_tensor(sub.n_act(sub.fact_act)), sub.fact_obs)
    save_npz(out, idx=idx, traj=sub.traj, actions=sub.d_act(acts_n), J=sc["J_true"], cost=sc["cost_true"],
             viol=sc["viol_true"], J_search=Js, J_factual=fact["J_true"], cost_factual=fact["cost_true"],
             viol_factual=fact["viol_true"], seconds=np.full(len(idx), (time.time() - t0) / max(1, len(idx))))
    return out


def _subset(ts: TaskSet, idx: np.ndarray) -> TaskSet:
    sub = object.__new__(TaskSet)
    sub.__dict__.update(ts.__dict__)
    for k in ("rows", "traj", "attempt", "t0", "ctx_obs", "ctx_act", "a_prev", "fact_act", "fact_obs", "ref", "ref_act"):
        setattr(sub, k, getattr(ts, k)[idx])
    sub._exported = [ts._exported[i] for i in idx]
    sub._states = None if ts._states is None else [ts._states[i] for i in idx]
    sub.N = len(idx)
    return sub


def load_oracle(cfg: dict) -> dict:
    files = sorted(paths.oracle_dir(cfg).glob("test_*.npz"))
    if len(files) != oracle_chunks(cfg):
        raise FileNotFoundError(f"oracle stage incomplete: {len(files)}/{oracle_chunks(cfg)} chunks")
    parts = [dict(np.load(f)) for f in files]
    return {k: np.concatenate([p[k] for p in parts]) for k in parts[0]}


def run_plan(cfg: dict, mname: str, seed: int) -> Path:
    out = paths.exp_dir(cfg) / "plan" / mname / f"seed{seed}"
    if (out / "DONE.json").exists():
        return out
    out.mkdir(parents=True, exist_ok=True)
    pc = cfg["plan"]
    guard_config(out, [cfg["sim"], cfg["data"], {k: v for k, v in pc.items() if k not in ("replay_workers", "rollout_chunk")},
                       paths.model_key(cfg, mname), cfg["train"]["seeds"]])
    set_cpu_threads()
    dev = pick_device(cfg["train"].get("device"))
    ds = load_for(cfg, None)
    wm = load_trained(cfg, mname, seed, dev)
    others = []
    if not wm.net.is_ensemble:
        for s in cfg["train"]["seeds"]:
            if s != seed and (paths.model_dir(cfg, mname, s) / "DONE.json").exists():
                others.append(load_trained(cfg, mname, s, dev))
    ccfg = pc["conformal"]
    variants = pc["variants"]
    tube_kinds = sorted({v["scale"] for v in variants.values() if v["kind"] == "conformal" and v.get("space") != "constraint"})
    ckinds = sorted({v["scale"] for v in variants.values() if v["kind"] == "conformal" and v.get("space") == "constraint"})
    ref = train_reference(ds.splits["train"], wm.norm, int(ccfg.get("knn_ref", 4000))) if "knn" in tube_kinds else None
    pred = Predictor(wm, others, ref, int(pc.get("rollout_chunk", 16384)))
    sim = make_sim(cfg["sim"])
    replayer = Replayer(cfg, sim)
    ts_test = TaskSet.load(cfg, ds, "test", dev)
    ts_cal_all = TaskSet.load(cfg, ds, "calib", dev)
    cal_task_traj = ts_cal_all.traj          # never used for open-loop calibration
    ts_cal = ts_cal_all if ccfg_n_tasks(pc) is None else _subset(ts_cal_all, np.arange(min(ccfg_n_tasks(pc), ts_cal_all.N)))
    task = ts_test.task
    if not pred.has_members:
        skipped = [n for n, v in variants.items() if v["kind"] in ("ens_mean", "mopo", "morel") or v.get("scale") == "ens"]
        variants = {n: v for n, v in variants.items() if n not in skipped}
        tube_kinds = [k for k in tube_kinds if k != "ens"]
        ckinds = [k for k in ckinds if k != "ens"]
        print(f"[plan] no ensemble members available for {mname}: skipping {skipped}", flush=True)
    seed0 = int(pc.get("seed", 0)) * 1000 + seed
    t_start = time.time()
    summary: dict = {"model": mname, "seed": seed, "n_members": (wm.net.E if wm.net.is_ensemble else (len(others) + 1 if others else 1)),
                     "variants": {}}

    # 1. open-loop calibration on random programmes ------------------------------------------------
    cal = (calibrate_open_loop(cfg, pred, ds, task, tube_kinds, cal_task_traj, ckinds)
           if (tube_kinds or ckinds or pred.has_members) else {"tubes": {}, "ctubes": {}})
    save_npz(out / "calibration.npz", base=cal.get("base", np.zeros(0)),
             **{f"{k}__{f}": v[f] for k, v in cal["tubes"].items() for f in ("scores_cal", "scores_test", "test_dist", "cal_dist")})
    summary["open_loop"] = {k: {f: v[f] for f in v if f.startswith(("q", "coverage", "width"))} for k, v in cal["tubes"].items()}
    summary["open_loop_constraint"] = {k: {f: v[f] for f in v if f.startswith(("q", "coverage", "width"))}
                                       for k, v in cal.get("ctubes", {}).items()}
    viol_tol = float(pc["task"].get("viol_tol", 0.1))
    summary["calibration_sizes"] = {k: cal.get(k) for k in ("n_fit", "n_cal", "alpha")}

    def run(name: str, var: Variant, ts: TaskSet, tag: str, pcfg: dict | None = None) -> dict:
        f = out / f"{tag}__{name}.npz"
        if f.exists():
            return dict(np.load(f))
        p = {**pc["planner"], **(var.v.get("planner") or {}), **(pcfg or {})}
        r = run_open_loop(var, ts, sim, ts.states(sim), p, ds.meta, seed0, replayer)
        save_npz(f, traj=ts.traj, **r)
        return r

    def finite_mean(x):
        return float(np.nanmean(x)) if np.isfinite(x).any() else float("nan")

    # 2. variants ------------------------------------------------------------------------------------
    for name, v in variants.items():
        info: dict = {"kind": v["kind"]}
        if v["kind"] in ("none", "ens_mean"):
            var = Variant(name, v, pred, task)
        elif v["kind"] == "mopo":        # penalty weight chosen on calibration tasks by true replayed objective
            best = (float("inf"), None)
            info["grid"] = {}
            for lam in v["lambdas"]:
                r = run(f"{name}@{lam:g}", Variant(name, v, pred, task, lam=float(lam)), ts_cal, "calib")
                score = finite_mean(np.where(r["sim_fail"] > 0, np.nanmax(r["J_true"]), r["J_true"]))
                info["grid"][f"{lam:g}"] = score
                if score < best[0]:
                    best = (score, float(lam))
            info["lam"] = best[1]
            var = Variant(name, v, pred, task, lam=best[1])
        elif v["kind"] == "morel":
            thr = float(np.quantile(cal["u_max"], float(v.get("quantile", 0.95))))
            info["threshold"] = thr
            var = Variant(name, v, pred, task, thr=thr)
        elif v["kind"] == "conformal":
            if v.get("space") == "constraint":
                rec = cal["ctubes"][v["scale"]]
                base_tube = ConTube(v["scale"], cal["cbase"], rec["q"], float(ccfg.get("floor", 0.1)))
            else:
                rec = cal["tubes"][v["scale"]]
                base_tube = Tube(v["scale"], cal["base"], rec["q"], float(ccfg.get("floor", 0.1)))
            mode = v.get("calib", "open")
            alpha, delta = float(ccfg["alpha"]), float(ccfg.get("delta", 0.1))
            if mode == "open":
                tube = base_tube
            elif mode == "selection":   # union bound over the candidates of programme shooting
                pv = {**pc["planner"], **(v.get("planner") or {})}
                n_cand = int(pv["population"])
                # the bound needs calibration rollouts drawn like the candidates: same programme
                # distribution, and start states passing the same feasibility filter as the tasks
                like = (rec["cal_dist"] == int(pv.get("dist", "ood") == "ood")) & \
                       (ts_test._level_g(rec["cal_obs0"]) <= -float(task.cfg.get("init_margin", 0.5)))
                q = conformal_quantile(rec["scores_cal"][like], selection_adjusted_alpha(alpha, n_cand))
                info["alpha_adjusted"] = selection_adjusted_alpha(alpha, n_cand)
                info["n_calibration"] = int(like.sum())
                tube = base_tube.with_q(q)
            elif mode == "weighted":    # weighted CP with a density ratio towards unconstrained plans
                r0 = run("none", Variant("none", {"kind": "none"}, pred, task), ts_cal, "calib")
                calr = calibration_rollouts(pred, ds.splits["calib"], task.H, ccfg.get("calib_dist", ["train", "ood"]), False,
                                            ccfg.get("max_calib_traj"), cal_task_traj)
                keep = np.array([rng_for(int(cfg["data"]["seed"]), "calib-half", int(i)).random() >= 0.5 for i in calr["traj"]])
                x_cal = plan_features(wm.norm.n_obs(calr["obs0"].cpu().numpy())[keep],
                                      ts_cal.n_act(calr["act"][:, 0].cpu().numpy())[keep])
                x_plan = plan_features(wm.norm.n_obs(ts_cal.ctx_obs[:, -1]), ts_cal.n_act(r0["actions"]))
                w_cal, w_plan = density_ratio(x_cal, x_plan)
                q = conformal_quantile(rec["scores_cal"], alpha, w_cal, float(np.quantile(w_plan, 0.95)))
                info["ess"] = float(w_cal.sum() ** 2 / (w_cal ** 2).sum())
                tube = base_tube.with_q(q)
            elif mode == "ltt":         # planner-in-the-loop calibration (covers the planner's reaction)
                lambdas = np.array(v["lambdas"], dtype=float)
                alpha = float(v.get("alpha", alpha))        # a variant may target its own risk level
                # candidates: every margin size, optionally crossed with action boxes (``boxes: [full, train]``)
                cands = [(float(lam), b) for b in (v.get("boxes") or [None]) for lam in lambdas]
                fails, costs = [], []
                for lam, b in cands:
                    vv = v if b is None else {**v, "action_box": b}
                    r = run(f"{name}@{lam:g}" + ("" if b is None else f"@{b}"),
                            Variant(name, vv, pred, task, base_tube.with_q(rec["q"] * lam)), ts_cal, "calib")
                    if v.get("risk", "coverage") == "violation":   # certify the outcome itself: a true constraint violation
                        fails.append(int(np.sum((r["viol_true"] > viol_tol) | (r["sim_fail"] > 0))))
                    else:
                        fails.append(int(np.sum(r["covered"] < 0.5)))
                    costs.append(finite_mean(np.where(r["sim_fail"] > 0, np.nanmax(r["J_true"]), r["J_true"])))
                labels = [f"{lam:g}" + ("" if b is None else f"@{b}") for lam, b in cands]
                if v.get("select") == "bonferroni":      # any order, any knobs: pick the cheapest certified candidate
                    cs = ltt_certify_set(np.array(fails), ts_cal.N, alpha, delta)
                    ok = np.nonzero(cs["certified"])[0]
                    # Nothing certified: the method still has to act, and dropping the run would leave only the
                    # easy models in the tables.  Use the candidate with the fewest calibration violations (then
                    # the cheapest) and record that it carries no guarantee (``is_certified``).
                    best = int(ok[np.argmin(np.array(costs)[ok])]) if len(ok) else int(np.lexsort((costs, fails))[0])
                    sel = {"lambda": cands[best][0], "box": cands[best][1], "is_certified": bool(len(ok)),
                           "certified": [labels[i] for i in ok], "pvalues": dict(zip(labels, cs["pvalues"].tolist())),
                           "n": ts_cal.N, "alpha": alpha, "delta": delta, "level": cs["level"]}
                else:
                    if v.get("boxes"):
                        raise ValueError("a grid over action boxes has no order: use select: bonferroni")
                    sel = {**ltt_select(lambdas, np.array(fails), ts_cal.N, alpha, delta), "box": None}
                info["ltt"] = {**sel, "risk": v.get("risk", "coverage"), "failures": dict(zip(labels, fails)),
                               "calib_cost": dict(zip(labels, costs))}
                if sel["lambda"] is None:
                    info["status"] = "not certifiable on this grid / calibration size"
                    summary["variants"][name] = info
                    continue
                if sel["box"] is not None:
                    v = {**v, "action_box": sel["box"]}
                tube = base_tube.with_q(rec["q"] * sel["lambda"])
            else:
                raise ValueError(mode)
            info["q"] = tube.q
            if not np.isfinite(tube.q):
                info["status"] = "quantile is infinite: calibration set too small for this level"
                summary["variants"][name] = info
                continue
            tau = None
            if v.get("mode") == "horizon":
                tau = float(np.quantile(rec["width_final"], float(v.get("tau_quantile", 0.5))) * tube.q / rec["q"])
                info["tau"] = tau
            var = Variant(name, v, pred, task, tube, tau=tau)
        else:
            raise ValueError(v["kind"])
        if v.get("mpc_only"):
            # e.g. trust horizons: a plan cut at its trust horizon is meant to be re-planned there,
            # so replaying it open loop to the end would measure nothing meaningful
            info["status"] = "closed-loop only"
        else:
            r = run(name, var, ts_test, "test")
            info.update(J_true=finite_mean(r["J_true"]), J_model=finite_mean(r["J_model"]),
                        viol_size=finite_mean(r["viol_true"]), sim_fail=float(np.mean(r["sim_fail"])))
            if "covered" in r:
                info["plan_coverage"] = float(np.mean(r["covered"]))
        summary["variants"][name] = info
        if name in (pc.get("mpc") or {}).get("variants", []):
            f = out / f"mpc__{name}.npz"
            if not f.exists():
                n_mpc = min(int(pc["mpc"].get("n_tasks", ts_test.N)), ts_test.N)
                sub = _subset(ts_test, np.arange(n_mpc))
                p = {**pc["planner"], **(v.get("planner") or {}), **(pc["mpc"].get("planner") or {})}
                rm = run_mpc(var, sub, sim, sub.states(sim), p, ds.meta, seed0, int(pc["mpc"].get("replan_every", 1)))
                save_npz(f, traj=sub.traj, **rm)

    # 3. the model's opinion of the oracle's plans (for the regret decomposition) -------------------------
    orc = load_oracle(cfg)
    var0 = Variant("none", {"kind": "none"}, pred, task)
    ev = var0.evaluate(ts_test, torch.as_tensor(ts_test.ctx_obs, device=dev), torch.as_tensor(ts_test.ctx_act, device=dev),
                       ts_test.batch(), torch.as_tensor(ts_test.n_act(orc["actions"]), device=dev)[:, None])
    save_npz(out / "at_oracle.npz", traj=ts_test.traj, J_model=ev["J_model"][:, 0].cpu().numpy(),
             cost_model=ev["cost_model"][:, 0].cpu().numpy())
    replayer.close()
    write_json(out / "DONE.json", {**summary, "seconds": time.time() - t_start, "n_test_tasks": ts_test.N,
                                   "n_calib_tasks": ts_cal.N, "provenance": provenance(cfg)})
    return out
