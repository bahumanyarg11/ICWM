"""Architectures: shapes, gradients, causality, and exact time alignment end to end."""
import numpy as np
import pytest
import torch

from icwm import paths
from icwm.analysis.load import CATEGORIES
from icwm.data.dataset import Normalizer, load_dataset
from icwm.eval.counterfactual import evaluate_on_split
from icwm.eval.metrics import relative_effect_error
from icwm.models.base import REGISTRY, WorldModel, build_net
from icwm.models.train import load_trained
from icwm.sims.base import ObsSpec

D, A, B, K, H, L = 12, 2, 6, 4, 7, 12
SPEC = ObsSpec([f"p{i}" for i in range(10)] + ["s0", "s1"], {"u": (0, 5), "v": (5, 10)}, {"s0": 10, "s1": 11}, 5).to_dict()
SMALL = {
    "persistence": {}, "linear": {"delays": 2}, "mlp_ms": {"hidden": 16, "layers": 1, "rollout_train": 3},
    "koopman": {"latent": 8, "hidden": 16, "layers": 1, "rollout_train": 3},
    "pe_mlp": {"ensemble": 3, "hidden": 16, "layers": 1}, "pe_gru": {"ensemble": 2, "hidden": 16},
    "rssm": {"deter": 16, "stoch": 4, "hidden": 16}, "transformer": {"width": 16, "depth": 1, "heads": 2, "ctx": 6},
    "tno": {"width": 8, "modes": 4, "depth": 1, "window": 5}, "fno": {"width": 8, "modes": 3, "depth": 1, "rollout_train": 2},
}


def _net(arch, **kw):
    import icwm.models.nets  # noqa: F401
    torch.manual_seed(0)
    return build_net({"arch": arch, **SMALL[arch], **kw}, D, A, np.full(D, 0.1), SPEC)


def test_every_registered_architecture_is_covered():
    import icwm.models.nets  # noqa: F401
    assert set(REGISTRY) == set(SMALL)


@pytest.mark.parametrize("arch", sorted(SMALL))
def test_loss_backward_and_rollout_shapes(arch):
    net = _net(arch)
    obs, act = torch.randn(B, L + 1, D), torch.rand(B, L, A) * 2 - 1
    if net.closed_form:
        net.fit(obs, act)
    else:
        loss, logs = net.loss(obs, act)
        assert torch.isfinite(loss)
        loss.backward()
        assert any(p.grad is not None and torch.isfinite(p.grad).all() and p.grad.abs().sum() > 0 for p in net.parameters())
    net.eval()
    with torch.no_grad():
        out = net.rollout(obs[:, :K], act[:, :K - 1], act[:, K - 1:K - 1 + H])
        assert out.shape == (B, H, D) and torch.isfinite(out).all()
        mem = net.rollout_members(obs[:, :K], act[:, :K - 1], act[:, K - 1:K - 1 + H])
        assert mem.shape[1:] == (B, H, D)
        if net.is_ensemble:
            assert mem.shape[0] == net.E and mem.std(0).abs().sum() > 0
            torch.testing.assert_close(mem.mean(0), out)
        # evaluation rollouts are deterministic
        torch.testing.assert_close(out, net.rollout(obs[:, :K], act[:, :K - 1], act[:, K - 1:K - 1 + H]))


@pytest.mark.parametrize("arch", sorted(set(SMALL) - {"tno", "persistence"}))
def test_autoregressive_models_are_causal(arch):
    """Changing the action at lead k must not change predictions at leads < k."""
    net = _net(arch)
    obs, act = torch.randn(B, L + 1, D), torch.rand(B, L, A) * 2 - 1
    if net.closed_form:
        net.fit(obs, act)
    net.eval()
    fut = act[:, K - 1:K - 1 + H].clone()
    alt = fut.clone()
    k = 3
    alt[:, k] += 0.7
    with torch.no_grad():
        a, b = net.rollout(obs[:, :K], act[:, :K - 1], fut), net.rollout(obs[:, :K], act[:, :K - 1], alt)
    torch.testing.assert_close(a[:, :k], b[:, :k], atol=1e-6, rtol=0)
    assert (a[:, k:] - b[:, k:]).abs().max() > 1e-6          # and it does respond afterwards


def test_temporal_operator_is_not_causal_by_construction():
    """Documents why the evaluation carries a causality probe."""
    net = _net("tno")
    net.eval()
    obs, fut = torch.randn(B, K, D), torch.rand(B, 5, A)
    alt = fut.clone()
    alt[:, 3] += 0.7
    with torch.no_grad():
        a, b = net.rollout(obs, torch.zeros(B, K - 1, A), fut), net.rollout(obs, torch.zeros(B, K - 1, A), alt)
    assert (a[:, :3] - b[:, :3]).abs().max() > 0


def test_ensemble_members_see_different_data():
    net = _net("pe_mlp")
    x = torch.arange(12.0).reshape(12, 1)
    parts = net._split(x)
    assert parts.shape == (3, 4, 1) and len(set(parts.flatten().tolist())) == 12


def test_worldmodel_save_load_roundtrip(tmp_path):
    net = _net("transformer")
    norm = Normalizer(np.arange(D, dtype=float), np.arange(1, D + 1, dtype=float), np.full(D, 0.1), np.zeros(A), np.ones(A))
    wm = WorldModel(net, norm, {"arch": "transformer", **SMALL["transformer"]}, K, SPEC)
    wm.save(tmp_path / "m.pt")
    wm2 = WorldModel.load(tmp_path / "m.pt")
    rng = np.random.default_rng(0)
    oc, ac, af = rng.normal(size=(3, K, D)), rng.uniform(-1, 1, (3, K - 1, A)), rng.uniform(-1, 1, (3, H, A))
    np.testing.assert_array_equal(wm.predict(oc, ac, af), wm2.predict(oc, ac, af))
    # a longer context than the model uses is cropped to the most recent steps
    oc2 = np.concatenate([rng.normal(size=(3, 2, D)), oc], 1)
    ac2 = np.concatenate([rng.uniform(-1, 1, (3, 2, A)), ac], 1)
    np.testing.assert_array_equal(wm.predict(oc2, ac2, af), wm.predict(oc, ac, af))


# ---- alignment through the whole chain: data -> training -> rollout -> evaluation ------------------
def test_exact_linear_model_has_zero_error_everywhere(toy_run):
    """The toy system is linear, so DMDc is exact.  Any off-by-one between observations and
    actions in generation, windowing, context building, rollout or evaluation would show up
    as non-zero forecast or counterfactual error."""
    cfg = toy_run
    ds = load_dataset(paths.data_dir(cfg))
    wm = load_trained(cfg, "linear", 0)
    res = evaluate_on_split(wm, ds.splits["test"], ds.splits["train"], ds.meta, cfg["eval"])
    in_box = res["dist"] == 0          # the toy simulator clips actions at the hard limits only
    tol = 1e-5                         # inputs pass through float32; an indexing slip would give O(0.1)
    assert np.max(res["e_f"]) < tol
    assert np.max(res["e_cf"][in_box]) < tol
    assert np.max(res["e_eff"][in_box]) < tol
    assert np.nanmin(res["sign"][in_box]) == 1.0
    assert res["leak_pre"].max() < 1e-6 and res["leak_post"].max() > 1e-3
    assert res["e_f"].shape == (len(ds.splits["test"].br_t0), cfg["eval"]["horizon"])


def test_persistence_has_unit_relative_effect_error(toy_run):
    cfg = toy_run
    ds = load_dataset(paths.data_dir(cfg))
    wm = load_trained(cfg, "persistence", 0)
    res = evaluate_on_split(wm, ds.splits["test"], ds.splits["train"], ds.meta, cfg["eval"])
    for fn in CATEGORIES.values():
        mk = fn(res)
        if mk.any():
            assert relative_effect_error(res["e_eff"][mk], res["n_eff"][mk]) == pytest.approx(1.0)
    assert np.all(res["n_eff"][:, -1][res["kind"] == 1] > 0)     # sustained interventions do move the system


def test_out_of_box_branches_are_flagged(toy_run):
    ds = load_dataset(paths.data_dir(toy_run))
    wm = load_trained(toy_run, "linear", 0)
    res = evaluate_on_split(wm, ds.splits["test"], ds.splits["train"], ds.meta, toy_run["eval"])
    sp = ds.splits["test"]
    lo, hi = np.array(ds.meta["sim"]["act_train_low"]), np.array(ds.meta["sim"]["act_train_high"])
    outside = np.any((sp.br_act < lo - 1e-12) | (sp.br_act > hi + 1e-12), axis=(1, 2))
    assert np.array_equal(res["box_excess"] > 0, outside)
    assert np.all(res["knn"] > 0)


def test_transformer_cache_matches_full_forward_and_sliding_fallback():
    """Incremental decoding on the key/value cache must reproduce the full causal pass, and a
    rollout that outgrows the context must agree with explicit re-encoding of the last window."""
    net = _net("transformer", ctx=10)
    net.eval()
    obs, act = torch.randn(B, 11, D), torch.rand(B, 10, A) * 2 - 1
    with torch.no_grad():
        full, _ = net._forward(obs[:, :10], act)                    # teacher-forced predictions for all tokens
        caches, outs = None, []
        for t in range(10):
            y, caches = net._forward(obs[:, t:t + 1], act[:, t:t + 1], caches, t)
            outs.append(y[:, 0])
        torch.testing.assert_close(torch.stack(outs, 1), full, atol=1e-5, rtol=1e-5)
        # rollout: K=4 context, H=12 steps -> the window (10) fills after 7 steps and then slides
        K, H = 4, 12
        fut = torch.rand(B, H, A) * 2 - 1
        got = net.rollout(obs[:, :K], act[:, :K - 1], fut)
        o_hist, a_hist, want = obs[:, :K], act[:, :K - 1], []
        for h in range(H):                                          # reference: re-encode everything each step
            a_hist = torch.cat([a_hist, fut[:, h:h + 1]], 1)
            nxt = net._forward(o_hist[:, -10:], a_hist[:, -10:])[0][:, -1]
            want.append(nxt)
            o_hist = torch.cat([o_hist, nxt[:, None]], 1)
        torch.testing.assert_close(got, torch.stack(want, 1), atol=1e-4, rtol=1e-4)


def test_closed_form_linear_fit_uses_the_extra_branch_pool():
    """A linear model fitted with ``train.use_branches`` must see the branch transitions, and only
    those after the stitched history (which the base pool already contains)."""
    from icwm.models.nets import LinearDMDc
    g = torch.Generator().manual_seed(0)
    Dm, Am, pre, Hh = 3, 2, 4, 6
    A1, B1 = torch.randn(Dm, Dm, generator=g) * 0.1, torch.randn(Am, Dm, generator=g)

    def roll(n, T, Bm, lo, hi):
        a = torch.rand(n, T, Am, generator=g) * (hi - lo) + lo
        o = [torch.randn(n, Dm, generator=g)]
        for t in range(T):
            o.append(o[-1] + o[-1] @ A1 + a[:, t] @ Bm)
        return torch.stack(o, 1), a

    obs, act = roll(40, 12, B1, -1, 1)                       # base data: actions in [-1, 1]
    b_obs, b_act = roll(40, pre + Hh, 3.0 * B1, 2, 3)        # branches: other actions, other response
    plain, both = LinearDMDc(Dm, Am, ridge=1e-10), LinearDMDc(Dm, Am, ridge=1e-10)
    lp = plain.fit(obs, act)
    lb = both.fit(obs, act, [(b_obs, b_act, pre)])
    assert lb["n_fit_rows"] == lp["n_fit_rows"] + 40 * Hh     # history steps of the branch pool are skipped
    assert not torch.allclose(plain.W, both.W, atol=1e-3)
    assert lp["train_mse"] < 1e-12 < lb["train_mse"]          # one linear map cannot fit both responses
