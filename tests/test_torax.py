"""TORAX adapter: exact snapshot / restore / branching.  Skipped if TORAX is not installed.

Stated tolerance: bit-for-bit (0.0) within one process and through the exported (pickled)
snapshot, on one machine.  Across CPU architectures only closeness is expected.
"""
import pickle

import numpy as np
import pytest

torax = pytest.importorskip("torax")
pytestmark = pytest.mark.torax

from icwm.data.generate import replay_to, simulate_trajectory  # noqa: E402
from icwm.sims.base import make_sim  # noqa: E402


@pytest.fixture(scope="module")
def sim():
    return make_sim({"name": "torax"})


def test_observation_layout(sim):
    obs = sim.reset(np.random.default_rng(0))
    spec = sim.obs_spec
    assert obs.shape == (spec.dim,) == (4 * 25 + 8,)
    assert set(spec.profiles) == {"T_e", "T_i", "n_e", "iota"} and spec.n_grid == 25
    assert np.all(np.isfinite(obs))
    assert 3.0 <= obs[spec.index("Ip")] <= 15.0 and obs[spec.index("q_min")] > 0.5
    assert np.all(obs[slice(*spec.profiles["T_e"])] > 0)
    iota = obs[slice(*spec.profiles["iota"])]
    assert np.all((iota >= 0) & (iota <= 1.0))          # bounded even where q diverges


def test_legacy_q_profile_layout_is_the_reciprocal():
    a, b = make_sim({"name": "torax"}), make_sim({"name": "torax", "q_profile": "q"})
    oa, ob = a.reset(np.random.default_rng(0)), b.reset(np.random.default_rng(0))
    assert set(b.obs_spec.profiles) == {"T_e", "T_i", "n_e", "q"}
    sa, sb = slice(*a.obs_spec.profiles["iota"]), slice(*b.obs_spec.profiles["q"])
    assert np.array_equal(np.delete(oa, np.r_[sa]), np.delete(ob, np.r_[sb]))      # everything else identical
    assert np.allclose(oa[sa], 1.0 / ob[sb], rtol=0.05)   # cell means of 1/q vs 1/(cell mean of q): equal to first order


def test_restore_and_replay_is_bitwise_exact(sim):
    rng = np.random.default_rng(1)
    sim.reset(rng)
    acts = sim.sample_programme(rng, 14, "train")
    sim.rollout(acts[:5])
    snap = sim.get_state()
    blob = pickle.dumps(sim.export_state(snap))
    rest = sim.rollout(acts[5:])
    sim.set_state(snap)
    assert np.array_equal(sim.rollout(acts[5:]), rest)                       # in-memory snapshot
    sim.set_state(sim.import_state(pickle.loads(blob)))
    assert np.array_equal(sim.rollout(acts[5:]), rest)                       # exported snapshot
    batch = sim.rollout_from(snap, np.stack([acts[5:], acts[5:]]))
    assert np.array_equal(batch[0], rest) and np.array_equal(batch[1], rest)
    assert sim.get_state() is snap                                           # what-if rollouts leave the state alone


def test_branch_diverges_and_actions_take_effect(sim):
    rng = np.random.default_rng(2)
    sim.reset(rng)
    acts = sim.sample_programme(rng, 8, "train")
    sim.rollout(acts[:3])
    snap = sim.get_state()
    factual = sim.rollout(acts[3:])
    alt = acts[3:].copy()
    alt[0, sim.act_names.index("P_heat")] += 15.0
    sim.set_state(snap)
    branch = sim.rollout(alt)
    te0 = sim.obs_spec.index("T_e_0")
    assert abs(branch[0, te0] - factual[0, te0]) > 0.1                       # more heating, hotter core
    # the current ramp integrates: +0.3 MA/s for one 1 s interval moves Ip by 0.3 MA
    sim.set_state(snap)
    ip = sim.obs_spec.index("Ip")
    before = sim.observe()[ip]
    a = acts[3].copy()
    a[0] = 0.3
    assert sim.step(a)[ip] == pytest.approx(before + 0.3, abs=0.02)


def test_programmes_respect_their_box(sim):
    rng = np.random.default_rng(3)
    sim.reset(rng)
    for dist, lo, hi in (("train", sim.act_train_low, sim.act_train_high), ("ood", sim.act_low, sim.act_high)):
        p = sim.sample_programme(rng, 60, dist)
        assert np.all(p >= lo - 1e-9) and np.all(p <= hi + 1e-9)
        assert np.abs(np.diff(p[:, 1])).max() <= 16.0 + 1e-9                 # heating moves at a bounded rate


def test_dataset_trajectory_and_replay_agree(sim):
    dcfg = {"seed": 5, "traj_len": 12, "splits": {"train": 0.0, "val": 0.0, "calib": 0.0, "test": 1.0},
            "branch": {"horizon": 4, "min_t": 4, "points_per_traj": {"test": 1},
                       "kinds": {"test": [{"kind": "single", "mag": 1.0}, {"kind": "seq", "dist": "ood"}]}}}
    tr = simulate_trajectory(sim, dcfg, 0)
    assert len(tr["branches"]) == 2
    b = tr["branches"][0]
    obs, _, prog = replay_to(sim, dcfg, 0, b["t0"], tr["attempt"])
    assert np.array_equal(obs, tr["obs"][:b["t0"] + 1]) and np.array_equal(prog, tr["act"])
    assert np.array_equal(sim.rollout(b["act"]), b["obs"])                    # stored counterfactual reproduced
    assert not np.allclose(b["obs"], tr["obs"][b["t0"] + 1:b["t0"] + 5])
