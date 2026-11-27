"""Splits, branch bookkeeping, normalisation and window alignment."""
import numpy as np
import torch

from icwm import paths
from icwm.data.dataset import Normalizer, WindowSampler, branch_sequences, factual_sequences, load_dataset
from icwm.data.generate import KINDS, split_of
from icwm.sims.toy import ToySim


def _ds(toy_run):
    return load_dataset(paths.data_dir(toy_run))


def test_no_trajectory_or_branch_crosses_splits(toy_run):
    ds = _ds(toy_run)
    seen = {}
    for name, sp in ds.splits.items():
        for i in sp.traj_id:
            assert i not in seen, f"trajectory {i} in both {seen.get(i)} and {name}"
            seen[int(i)] = name
        # every branch belongs to a trajectory of the same split, and shares its history with it
        assert np.all(sp.br_row < len(sp))
        for b in range(len(sp.br_t0)):
            assert seen[int(sp.traj_id[sp.br_row[b]])] == name
    assert len(seen) == toy_run["data"]["n_traj"]
    assert all(len(sp) > 0 for sp in ds.splits.values())
    # the split is a function of (seed, trajectory id) only
    for name, sp in ds.splits.items():
        for i in sp.traj_id[:5]:
            assert ds.meta["splits"][split_of(toy_run["data"]["seed"], int(i), toy_run["data"]["splits"])] == name


def test_branch_kinds_change_exactly_what_they_claim(toy_run):
    sp = _ds(toy_run).splits["test"]
    H = sp.br_act.shape[1]
    for b in range(len(sp.br_t0)):
        fact = sp.act[sp.br_row[b], sp.br_t0[b]:sp.br_t0[b] + H]
        diff = np.any(sp.br_act[b] != fact, axis=-1)
        kind = KINDS[sp.br_kind[b]]
        if kind == "single":
            assert diff[0] and not diff[1:].any()
        elif kind == "step":
            assert diff.all()
        else:
            assert diff.any()


def test_branch_observations_follow_the_true_dynamics(toy_run):
    """Stitched sequences obey o[t+1] = A o[t] + B a[t] at every index: no off-by-one anywhere."""
    sp = _ds(toy_run).splits["test"]
    sim = ToySim()
    for fn in (branch_sequences, factual_sequences):
        obs, act = fn(sp, 5)
        assert obs.shape[1] == act.shape[1] + 1
        pred = obs[:, :-1] @ sim.A.T + np.clip(act, sim.act_low, sim.act_high) @ sim.B.T
        np.testing.assert_allclose(pred, obs[:, 1:], atol=1e-12)
    b_obs, _ = branch_sequences(sp, 5)
    f_obs, _ = factual_sequences(sp, 5)
    assert np.array_equal(b_obs[:, :6], f_obs[:, :6])       # shared history up to and including t0
    assert not np.allclose(b_obs[:, 6:], f_obs[:, 6:])


def test_normaliser_sees_training_split_only(toy_run):
    ds = _ds(toy_run)
    n1 = Normalizer.fit(ds.splits["train"], ds.meta)
    ds.splits["test"].obs[:] = 1e6                           # corrupt everything but train
    ds.splits["val"].obs[:] = -1e6
    ds.splits["calib"].obs[:] = 1e6
    n2 = Normalizer.fit(ds.splits["train"], ds.meta)
    assert np.array_equal(n1.obs_mean, n2.obs_mean) and np.array_equal(n1.obs_std, n2.obs_std)
    tr = ds.splits["train"].obs.reshape(-1, 2)
    np.testing.assert_allclose(n1.obs_mean, tr.mean(0))
    x = np.random.default_rng(0).normal(size=(4, 2))
    np.testing.assert_allclose(n1.d_obs(n1.n_obs(x)), x)
    a = np.array([[0.3]])
    np.testing.assert_allclose(n1.d_act(n1.n_act(a)), a)
    assert n1.n_act(np.array(ds.meta["sim"]["act_high"]))[0] == 1.0


def test_window_sampler_alignment_and_determinism(toy_run):
    ds = _ds(toy_run)
    tr = ds.splits["train"]
    norm = Normalizer.fit(tr, ds.meta)
    pools = [(tr.obs, tr.act), branch_sequences(tr, 8)]
    s = WindowSampler(pools, norm, 6, torch.device("cpu"), seed=3)
    obs, act = s.sample(5, 64)
    assert obs.shape == (64, 7, 2) and act.shape == (64, 6, 1)
    sim = ToySim()
    o, a = norm.d_obs(obs.double().numpy()), norm.d_act(act.double().numpy())
    np.testing.assert_allclose(o[:, :-1] @ sim.A.T + a @ sim.B.T, o[:, 1:], atol=1e-5)
    obs2, act2 = WindowSampler(pools, norm, 6, torch.device("cpu"), seed=3).sample(5, 64)
    assert torch.equal(obs, obs2) and torch.equal(act, act2)             # same (seed, step) -> same batch
    assert not torch.equal(obs, s.sample(6, 64)[0])
