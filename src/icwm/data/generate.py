"""Dataset generation: random action programmes plus exact counterfactual branches.

Every trajectory is a pure function of ``(data.seed, traj_id)``: its split,
initial condition, programme, branch points and branch actions all come from
RNG streams keyed by that pair.  Sharding, worker count and Slurm array layout
therefore cannot change the data, a crashed shard can simply be regenerated,
and any state along a trajectory can be reconstructed later by replaying it
(:func:`replay_to`), which is how planning and search get exact simulator
states without storing simulator snapshots.

Shard file ``shard_XXXXX.npz``::

    traj_id  [n]            split [n]  (index into SPLITS)
    obs      [n, T+1, D]    act   [n, T, A]
    br_traj  [m]  trajectory id of each branch       br_t0   [m]  branch step
    br_kind  [m]  index into KINDS                   br_dist [m]  0 = train box, 1 = ood
    br_dim   [m]  intervened actuator (-1 = all)     br_mag  [m]  signed size in units of ``unit`` x train range
    br_act   [m, H, A]  branch actions               br_obs  [m, H, D]  true counterfactual observations

A branch from step ``t0`` shares the history ``obs[:t0+1]``, ``act[:t0]`` with
its base trajectory; ``br_obs[h]`` is the true observation at step ``t0+1+h``
under ``br_act[:h+1]``.  The factual continuation is ``obs[t0+1:t0+1+H]``.
"""
from __future__ import annotations

import time
from pathlib import Path

import numpy as np

from icwm.sims.base import SimulationError, Simulator, make_sim
from icwm.utils.io import provenance, rng_for, save_npz, write_json

SPLITS = ["train", "val", "calib", "test"]
KINDS = ["single", "step", "seq"]
#   single: one action changed at t0 for one interval, then the factual actions resume
#   step:   the change is sustained from t0 to the end of the horizon
#   seq:    a whole new random programme from t0


def split_of(seed: int, traj_id: int, fractions: dict) -> int:
    u = rng_for(seed, "split", traj_id).random()
    acc = 0.0
    for k, name in enumerate(SPLITS):
        acc += float(fractions.get(name, 0.0))
        if u < acc:
            return k
    return 0


def n_shards(dcfg: dict) -> int:
    return int(np.ceil(dcfg["n_traj"] / dcfg["shard_size"]))


def dataset_dir(cfg: dict) -> Path:
    return Path(cfg["root"]) / "data" / cfg["data"]["name"]


def check_dataset_config(cfg: dict) -> None:
    """A dataset directory belongs to exactly one (simulator, data) configuration."""
    from icwm.utils.config import config_hash
    from icwm.utils.io import read_json
    meta = dataset_dir(cfg) / "meta.json"
    if meta.exists():
        m = read_json(meta)
        if config_hash([m["data"], m["sim_cfg"]]) != config_hash([cfg["data"], cfg["sim"]]):
            raise RuntimeError(f"{dataset_dir(cfg)} was generated with a different `sim` or `data` configuration. "
                               "Give the changed dataset a new `data.name` (or delete that directory).")


def branch_actions(sim: Simulator, rng: np.random.Generator, spec: dict, factual: np.ndarray,
                   state) -> tuple[np.ndarray, int, float, int]:
    """Build the action sequence of one branch.  Returns (actions, actuator, signed magnitude, dist)."""
    H = len(factual)
    kind = spec["kind"]
    if kind == "seq":
        dist = spec.get("dist", "train")
        return sim.sample_programme(rng, H, dist, state=state), -1, 0.0, int(dist == "ood")
    unit = float(spec.get("unit", 0.25))
    span = sim.act_train_high - sim.act_train_low
    j = int(rng.integers(sim.act_dim)) if spec.get("dim") is None else int(spec["dim"])
    mag = float(spec["mag"]) * (1.0 if rng.random() < 0.5 else -1.0)
    acts = factual.copy()
    sl = slice(0, 1) if kind == "single" else slice(0, H)
    new = np.clip(acts[sl, j] + mag * unit * span[j], sim.act_low[j], sim.act_high[j])
    if np.allclose(new, acts[sl, j]):  # clipped to nothing at a hard limit: flip the sign
        mag = -mag
        new = np.clip(acts[sl, j] + mag * unit * span[j], sim.act_low[j], sim.act_high[j])
    acts[sl, j] = new
    # report the size actually applied (after clipping) in the same units
    applied = float(np.mean(acts[sl, j] - factual[sl, j]) / (unit * span[j]))
    outside = bool(np.any(acts < sim.act_train_low - 1e-12) or np.any(acts > sim.act_train_high + 1e-12))
    return acts, j, applied, int(outside)


def _simulate_base(sim: Simulator, seed: int, traj_id: int, T: int, attempt: int):
    rng = rng_for(seed, "traj", traj_id, attempt)
    obs = np.empty((T + 1, sim.obs_dim))
    states = []
    obs[0] = sim.reset(rng)
    acts = sim.sample_programme(rng, T, "train")
    for t in range(T):
        states.append(sim.get_state())
        obs[t + 1] = sim.step(acts[t])
    return obs, acts, states


def simulate_trajectory(sim: Simulator, dcfg: dict, traj_id: int, with_branches: bool = True) -> dict:
    """Base trajectory plus its branches.  Deterministic in ``(dcfg['seed'], traj_id)``."""
    seed, T = int(dcfg["seed"]), int(dcfg["traj_len"])
    split = split_of(seed, traj_id, dcfg["splits"])
    last_err = None
    for attempt in range(int(dcfg.get("max_retries", 8))):
        try:
            obs, acts, states = _simulate_base(sim, seed, traj_id, T, attempt)
            if not np.all(np.isfinite(obs)):
                raise SimulationError("non-finite observation")
            break
        except SimulationError as e:  # deterministic retry with the next sub-stream
            last_err = e
    else:
        raise SimulationError(f"trajectory {traj_id} failed {dcfg.get('max_retries', 8)} times: {last_err}")
    out = {"traj_id": traj_id, "split": split, "obs": obs, "act": acts, "attempt": attempt, "branches": []}
    bcfg = dcfg.get("branch")
    if not (with_branches and bcfg):
        return out
    H = int(bcfg["horizon"])
    split_name = SPLITS[split]
    n_points = int(bcfg.get("points_per_traj", {}).get(split_name, 0))
    specs = bcfg.get("kinds", {}).get(split_name, [])
    if n_points == 0 or not specs:
        return out
    lo, hi = int(bcfg.get("min_t", 0)), T - H
    if hi < lo:
        raise ValueError("traj_len too short for branch.min_t + branch.horizon")
    rng = rng_for(seed, "branch", traj_id, attempt)
    points = np.sort(rng.choice(np.arange(lo, hi + 1), size=min(n_points, hi - lo + 1), replace=False))
    for t0 in points:
        for si, spec in enumerate(specs):
            brng = rng_for(seed, "branchact", traj_id, int(t0), si, attempt)
            b_act, j, mag, dist = branch_actions(sim, brng, spec, acts[t0:t0 + H], states[t0])
            sim.set_state(states[t0])
            try:
                b_obs = sim.rollout(b_act)
            except SimulationError:
                continue  # an intervention the simulator cannot follow is dropped (and counted)
            if not np.all(np.isfinite(b_obs)):
                continue
            out["branches"].append({"t0": int(t0), "kind": KINDS.index(spec["kind"]), "dist": dist,
                                    "dim": j, "mag": mag, "act": b_act, "obs": b_obs})
    return out


def generate_shard(cfg: dict, shard: int, force: bool = False) -> Path:
    dcfg = cfg["data"]
    out_dir = dataset_dir(cfg)
    path = out_dir / f"shard_{shard:05d}.npz"
    check_dataset_config(cfg)
    if path.exists() and (out_dir / "meta.json").exists() and not force:
        return path
    sim = make_sim(cfg["sim"])
    write_json(out_dir / "meta.json", {"sim": sim.meta(), "data": dcfg, "sim_cfg": cfg["sim"],
                                       "splits": SPLITS, "kinds": KINDS})
    ids = range(shard * dcfg["shard_size"], min((shard + 1) * dcfg["shard_size"], dcfg["n_traj"]))
    t_start = time.time()
    trajs = [simulate_trajectory(sim, dcfg, i) for i in ids]
    H = int(dcfg.get("branch", {}).get("horizon", 1))
    brs = [(tr["traj_id"], b) for tr in trajs for b in tr["branches"]]
    n_planned = 0
    bc = dcfg.get("branch") or {}
    for tr in trajs:
        name = SPLITS[tr["split"]]
        n_planned += int(bc.get("points_per_traj", {}).get(name, 0)) * len(bc.get("kinds", {}).get(name, []))
    save_npz(
        path,
        traj_id=np.array([tr["traj_id"] for tr in trajs], dtype=np.int64),
        split=np.array([tr["split"] for tr in trajs], dtype=np.int8),
        attempt=np.array([tr["attempt"] for tr in trajs], dtype=np.int8),
        obs=np.stack([tr["obs"] for tr in trajs]),
        act=np.stack([tr["act"] for tr in trajs]),
        br_traj=np.array([i for i, _ in brs], dtype=np.int64),
        br_t0=np.array([b["t0"] for _, b in brs], dtype=np.int32),
        br_kind=np.array([b["kind"] for _, b in brs], dtype=np.int8),
        br_dist=np.array([b["dist"] for _, b in brs], dtype=np.int8),
        br_dim=np.array([b["dim"] for _, b in brs], dtype=np.int8),
        br_mag=np.array([b["mag"] for _, b in brs], dtype=np.float64),
        br_act=np.stack([b["act"] for _, b in brs]) if brs else np.zeros((0, H, sim.act_dim)),
        br_obs=np.stack([b["obs"] for _, b in brs]) if brs else np.zeros((0, H, sim.obs_dim)),
    )
    write_json(out_dir / "logs" / f"shard_{shard:05d}.json", provenance(
        cfg, shard=shard, seconds=time.time() - t_start, n_traj=len(trajs), n_branches=len(brs),
        n_branches_dropped=n_planned - len(brs), n_retried=int(sum(tr["attempt"] > 0 for tr in trajs))))
    return path


def replay_to(sim: Simulator, dcfg: dict, traj_id: int, t0: int, attempt: int = 0):
    """Reconstruct the exact simulator state of trajectory ``traj_id`` at step ``t0``.

    Returns ``(obs[:t0+1], act[:t0], full programme act[T, A])`` with ``sim``
    left in the state at ``t0``.  ``attempt`` must be the value stored in the shard.
    """
    seed, T = int(dcfg["seed"]), int(dcfg["traj_len"])
    rng = rng_for(seed, "traj", traj_id, attempt)
    obs = [sim.reset(rng)]
    acts = sim.sample_programme(rng, T, "train")
    for t in range(t0):
        obs.append(sim.step(acts[t]))
    return np.array(obs), acts[:t0].copy(), acts
