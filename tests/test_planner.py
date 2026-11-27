"""Planner and task objective on a system with a known optimum."""
import numpy as np
import torch

from icwm.planning.planner import expand_knots, plan
from icwm.planning.tasks import TaskBatch, TrackTask
from icwm.sims.toy import ToySim

META = ToySim().meta()
TASK = {"horizon": 12, "track": [{"var": "pos", "scale": 1.0, "target": {"value": 0.0}}], "action_smooth": 0.0, "penalty": 100.0,
        "constraints": []}


def _rollout(sim, x0, act_phys):
    """Exact batched rollout of the linear toy system: act [N, P, H, 1] -> obs [N, P, H, 2]."""
    A, B = torch.as_tensor(sim.A), torch.as_tensor(sim.B)
    x = x0[:, None].expand(-1, act_phys.shape[1], -1)
    outs = []
    for h in range(act_phys.shape[2]):
        x = x @ A.T + act_phys[:, :, h] @ B.T
        outs.append(x)
    return torch.stack(outs, 2)


def _lq_optimum(sim, x0, ref, H):
    """Exact optimum of mean_h (pos_h - ref_h)^2 over the action box (a convex bounded
    least-squares problem, solved to tolerance by SciPy)."""
    A, B = sim.A, sim.B
    G = np.zeros((H, H))
    free = np.zeros(H)
    x = x0.copy()
    for h in range(H):
        x = A @ x
        free[h] = x[0]
    for k in range(H):
        e = B[:, 0].copy()
        for h in range(k, H):
            G[h, k] = e[0]
            e = A @ e
    from scipy.optimize import lsq_linear
    u = lsq_linear(G, ref - free, bounds=(sim.act_low[0], sim.act_high[0]), tol=1e-12).x
    return u, float(np.mean((G @ u + free - ref) ** 2))


def test_cem_and_mppi_reach_the_known_optimum():
    sim = ToySim()
    H = 12
    task = TrackTask(TASK, META)
    x0 = np.array([[0.8, -0.3], [-0.5, 0.4]])
    ref = np.stack([np.linspace(0.6, 0.0, H), np.full(H, -0.2)])
    tb = TaskBatch(torch.as_tensor(ref)[..., None], torch.as_tensor(x0), torch.zeros(2, 1, dtype=torch.float64))

    def objective(act_n):                    # action box is [-2, 2]: physical = 2 * normalised
        return task.objective(_rollout(sim, torch.as_tensor(x0), 2.0 * act_n), act_n, tb)["J"]
    best = []
    for j in range(2):
        u, J = _lq_optimum(sim, x0[j], ref[j], H)
        best.append(J)
    for method, iters in (("cem", 40), ("mppi", 60)):
        res = plan(objective, tb.a_prev, H, {"method": method, "population": 256, "iters": iters, "elites": 25,
                                             "init_std": 0.5, "min_std": 0.002, "temperature": 0.3}, seed=0)
        J = res["J"].numpy()
        assert np.all(J >= np.array(best) - 1e-9)                      # never better than the optimum
        assert np.all(J - np.array(best) < 5e-3 + 0.2 * np.array(best)), (method, J, best)
        torch.testing.assert_close(objective(res["actions"][:, None])[:, 0], res["J"])   # reported J is the plan's J
    # random shooting with the same number of evaluations is clearly worse
    rs = plan(objective, tb.a_prev, H, {"method": "random", "population": 256 * 40}, seed=0, chunk=4096)
    assert np.all(rs["J"].numpy() > J)


def test_planner_is_deterministic_and_respects_the_box():
    obj = lambda a: ((a - 0.9) ** 2).sum((-1, -2))  # noqa: E731
    init = torch.zeros(3, 2, dtype=torch.float64)
    cfg = {"method": "cem", "population": 64, "iters": 40, "action_repeat": 2, "min_std": 0.001}
    lo, hi = torch.tensor([-0.5, -0.5]), torch.tensor([0.5, 0.5])
    r1, r2 = plan(obj, init, 6, cfg, 3, lo, hi), plan(obj, init, 6, cfg, 3, lo, hi)
    assert torch.equal(r1["actions"], r2["actions"])
    assert r1["actions"].max() <= 0.5 + 1e-12 and r1["actions"].min() >= -0.5 - 1e-12
    torch.testing.assert_close(r1["actions"], torch.full_like(r1["actions"], 0.5), atol=0.08, rtol=0)   # optimum on the boundary (CEM gets close, not exact)
    assert torch.equal(r1["actions"][:, 0], r1["actions"][:, 1])       # action_repeat holds each knot
    assert r1["n_eval"] == 64 * 40
    assert expand_knots(torch.zeros(1, 2, 3, 1), 4, 10).shape == (1, 2, 10, 1)


def test_objective_cost_constraints_and_tube_tightening():
    cfg = {"horizon": 3, "track": [{"var": "pos", "scale": 0.5, "target": {"value": 1.0}}], "action_smooth": 0.1, "penalty": 10.0,
           "constraints": [{"name": "vmax", "expr": {"vel": 1.0}, "max": 1.0, "scale": 0.5},
                           {"name": "rate", "expr": {"pos": 1.0}, "rate_max": 0.5, "scale": 1.0},
                           {"name": "low", "expr": {"pos": 1.0, "vel": -1.0}, "min": -2.0, "scale": 1.0}]}
    task = TrackTask(cfg, META)
    assert list(task.task_dims) == [0, 1]
    obs = torch.tensor([[[[1.0, 0.0], [2.0, 2.0], [2.0, 0.0]]]], dtype=torch.float64)       # [1, 1, 3, 2]
    act = torch.tensor([[[[0.0], [1.0], [1.0]]]], dtype=torch.float64)
    tb = TaskBatch(torch.ones(1, 3, 1, dtype=torch.float64), torch.tensor([[0.0, 0.0]], dtype=torch.float64),
                   torch.zeros(1, 1, dtype=torch.float64))
    cost = task.stage_cost(obs, act, tb)
    # tracking: (|1-1|/0.5)^2, (|2-1|/0.5)^2, (|2-1|/0.5)^2 ; smoothness 0.1 * (0, 1, 0)
    torch.testing.assert_close(cost, torch.tensor([[[0.0, 4.1, 4.0]]], dtype=torch.float64))
    g = task.constraints(obs, tb)
    # vmax: (vel-1)/0.5 ; rate: |pos_h - pos_{h-1}| - 0.5 with pos_{-1} = 0 ; low: -2 - (pos - vel)
    torch.testing.assert_close(g[0, 0], torch.tensor([[-2.0, 0.5, -3.0], [2.0, 0.5, -2.0], [-2.0, -0.5, -4.0]], dtype=torch.float64))
    o = task.objective(obs, act, tb)
    viol = torch.relu(g)
    assert float(o["viol"]) == 2.0
    torch.testing.assert_close(o["J"], cost.mean(-1) + 10.0 * (viol + viol ** 2).sum(-1).mean(-1))
    # a tube of radius r tightens every constraint by the radius of the quantity it limits
    r = torch.full_like(obs, 0.25)
    gt = task.constraints(obs, tb, r)
    torch.testing.assert_close(gt[..., 0], g[..., 0] + 0.25 / 0.5)
    torch.testing.assert_close(gt[..., 1], g[..., 1] + torch.tensor([0.25, 0.5, 0.5], dtype=torch.float64))   # r_h + r_{h-1}
    torch.testing.assert_close(gt[..., 2], g[..., 2] + 0.5)                                                # |1| r + |-1| r
    ct = task.stage_cost(obs, act, tb, r)
    assert (ct >= cost).all()
    # if the truth lies inside the tube, the pessimistic objective bounds the true one
    truth = obs + 0.25 * torch.sign(torch.randn_like(obs))
    assert float(task.objective(truth, act, tb)["J"]) <= float(task.objective(obs, act, tb, r)["J"]) + 1e-12


def test_reference_generation():
    task = TrackTask({"horizon": 5, "track": [{"var": "pos", "scale": 1.0, "ramp": 0.1, "target": {"range": [1.0, 1.0]}}],
                      "constraints": []}, META)
    ref = task.make_reference(np.random.default_rng(0), np.array([0.7, 0.0]))
    np.testing.assert_allclose(ref[:, 0], [0.8, 0.9, 1.0, 1.0, 1.0])
    task = TrackTask({"horizon": 3, "track": [{"var": "pos", "scale": 1.0, "target": {"source": "reachable"}},
                                              {"var": "vel", "scale": 1.0, "target": {"source": "reachable", "at": "final"}}],
                      "constraints": []}, META)
    traj = np.arange(6.0).reshape(3, 2)
    ref = task.make_reference(np.random.default_rng(0), np.zeros(2), reachable=traj)
    np.testing.assert_allclose(ref, [[0, 5], [2, 5], [4, 5]])
