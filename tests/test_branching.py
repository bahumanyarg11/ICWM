"""Exact state save/restore and branching.

Stated tolerances: reactor and toy simulators are bit-for-bit reproducible (fixed-step
integrators, no hidden state).  TORAX is checked in test_torax.py with its own tolerance.
"""
import copy

import numpy as np
import pytest

from icwm.data.generate import generate_shard, replay_to, simulate_trajectory
from icwm.data.dataset import load_dataset
from icwm.sims.base import make_sim
from icwm.sims.reactor import ReactorSim


@pytest.mark.parametrize("name", ["reactor", "toy"])
def test_restore_and_replay_is_bitwise_exact(name):
    sim = make_sim({"name": name})
    rng = np.random.default_rng(1)
    sim.reset(rng)
    acts = sim.sample_programme(rng, 20, "ood")
    first = sim.rollout(acts[:8])
    snap = sim.get_state()
    rest = sim.rollout(acts[8:])
    sim.set_state(snap)
    again = sim.rollout(acts[8:])
    assert np.array_equal(rest, again)
    # a second, fresh simulator object restored from the snapshot gives the same bits
    sim2 = make_sim({"name": name})
    sim2.set_state(copy.deepcopy(snap))
    assert np.array_equal(rest, sim2.rollout(acts[8:]))
    # the snapshot is a copy, not a view of live state
    sim.set_state(snap)
    assert np.array_equal(sim.observe(), first[-1])


@pytest.mark.parametrize("name", ["reactor", "toy"])
def test_branch_with_different_action_diverges_and_leaves_history_alone(name):
    sim = make_sim({"name": name})
    rng = np.random.default_rng(2)
    sim.reset(rng)
    acts = sim.sample_programme(rng, 12, "train")
    sim.rollout(acts[:4])
    snap = sim.get_state()
    factual = sim.rollout(acts[4:])
    alt = acts[4:].copy()
    alt[0] = sim.act_high
    sim.set_state(snap)
    branch = sim.rollout(alt)
    assert not np.allclose(branch[-1], factual[-1])
    sim.set_state(snap)
    assert np.array_equal(sim.rollout(acts[4:]), factual)


def test_reactor_batched_rollout_equals_single_bitwise():
    sim = ReactorSim()
    rng = np.random.default_rng(3)
    sim.reset(rng)
    s0 = sim.get_state()
    progs = np.stack([sim.sample_programme(rng, 10, "ood", state=s0) for _ in range(7)])
    batched = sim.rollout_from(s0, progs)
    assert np.array_equal(sim.get_state(), s0)          # what-if rollouts do not move the simulator
    for b in range(len(progs)):
        sim.set_state(s0)
        assert np.array_equal(sim.rollout(progs[b]), batched[b])
    many = sim.rollout_many([s0, s0], progs[:2])
    assert np.array_equal(many, batched[:2])


def test_generic_rollout_from_matches_loop(toy_cfg):
    sim = make_sim(toy_cfg["sim"])
    rng = np.random.default_rng(0)
    sim.reset(rng)
    s0 = sim.get_state()
    acts = rng.uniform(-1, 1, (3, 6, 1))
    out = sim.rollout_from(s0, acts)
    for b in range(3):
        sim.set_state(s0)
        assert np.array_equal(sim.rollout(acts[b]), out[b])


def test_stored_branches_replay_exactly_and_replay_to_reconstructs_states(toy_cfg):
    cfg = toy_cfg
    cfg["sim"] = {"name": "reactor"}
    cfg["data"].update(n_traj=6, traj_len=24, shard_size=3)
    cfg["data"]["branch"].update(horizon=6, min_t=4)
    for s in range(2):
        generate_shard(cfg, s)
    from icwm import paths
    ds = load_dataset(paths.data_dir(cfg))
    sim = make_sim(cfg["sim"])
    n_checked = 0
    for sp in ds.splits.values():
        for b in range(len(sp.br_t0)):
            row, t0 = sp.br_row[b], int(sp.br_t0[b])
            obs, act, prog = replay_to(sim, cfg["data"], int(sp.traj_id[row]), t0, int(sp.attempt[row]))
            assert np.array_equal(obs, sp.obs[row, :t0 + 1])            # history reproduced bit-for-bit
            assert np.array_equal(prog, sp.act[row])
            assert np.array_equal(sim.rollout(sp.br_act[b]), sp.br_obs[b])   # stored counterfactual reproduced
            n_checked += 1
    assert n_checked > 5


def test_generation_is_independent_of_sharding(toy_cfg):
    sim = make_sim(toy_cfg["sim"])
    a = simulate_trajectory(sim, toy_cfg["data"], 11)
    sim2 = make_sim(toy_cfg["sim"])
    for i in (3, 5):                                    # other trajectories simulated in between
        simulate_trajectory(sim2, toy_cfg["data"], i)
    b = simulate_trajectory(sim2, toy_cfg["data"], 11)
    assert np.array_equal(a["obs"], b["obs"]) and np.array_equal(a["act"], b["act"])
    assert len(a["branches"]) == len(b["branches"])
    for x, y in zip(a["branches"], b["branches"]):
        assert np.array_equal(x["obs"], y["obs"]) and np.array_equal(x["act"], y["act"])
