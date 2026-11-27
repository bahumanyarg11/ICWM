"""Reactor model against analytic / textbook behaviour and an independent stiff solver."""
import numpy as np
import pytest
from scipy.integrate import solve_ivp
from scipy.optimize import brentq

from icwm.sims.reactor import C0, NSTATE, TC, TF, TIN, I, N, ReactorCore, ReactorParams, ReactorSim, W, X, Z

HOLD = lambda y: np.array([0.0, y[W], y[TIN]])  # noqa: E731  (actions that hold the actuators)


def test_reference_state_is_steady():
    core = ReactorCore(ReactorParams())
    y = core.reference_state()
    assert np.max(np.abs(core.f(y, HOLD(y)))) < 1e-9
    y2 = core.advance(y, HOLD(y), 3600.0, 0.25)
    np.testing.assert_allclose(y2, y, rtol=1e-9)


def test_jacobian_matches_finite_differences():
    core = ReactorCore(ReactorParams())
    rng = np.random.default_rng(0)
    y = core.reference_state() * (1 + 0.05 * rng.standard_normal(NSTATE))
    y[Z] = 0.63
    u = np.array([0.3, 0.9, 558.0])
    J = core.jac(y)
    Jfd = np.empty((NSTATE, NSTATE))
    for k in range(NSTATE):
        e = np.zeros(NSTATE)
        e[k] = 1e-6 * max(1.0, abs(y[k]))
        Jfd[:, k] = (core.f(y + e, u) - core.f(y - e, u)) / (2 * e[k])
    np.testing.assert_allclose(J, Jfd, rtol=2e-5, atol=1e-6 * np.abs(Jfd).max())


def _inhour_root(p: ReactorParams, rho: float) -> float:
    """Largest root of the inhour equation rho = Lambda*w + sum beta_k w/(w+lambda_k)."""
    g = lambda w: p.Lambda * w + np.sum(p.beta_k * w / (w + p.lambda_k)) - rho  # noqa: E731
    return brentq(g, 1e-9, 50.0) if rho > 0 else brentq(g, -p.lambda_k.min() + 1e-12, -1e-12)


@pytest.mark.parametrize("rho_pcm", [50.0, 150.0, -200.0])
def test_stable_period_matches_inhour_equation(rho_pcm):
    """No feedback: after a reactivity step the asymptotic growth rate is the inhour root."""
    p = ReactorParams(feedback=False, xenon_feedback=False)
    core = ReactorCore(p)
    rho = rho_pcm * 1e-5
    y = core.reference_state()
    # choose the rod position whose worth change equals rho
    y[Z] = brentq(lambda z: p.rod_worth(np.asarray(z)) - p.rod_worth(np.asarray(p.z0)) - rho, 0.0, 1.0)
    omega = _inhour_root(p, rho)
    # let transients die (several periods of the slowest non-dominant mode), then measure the log-slope
    t1, t2 = (200.0, 260.0) if rho > 0 else (1500.0, 1800.0)
    y1 = core.advance(y, HOLD(y), t1, 0.1)
    y2 = core.advance(y1, HOLD(y), t2 - t1, 0.1)
    measured = np.log(y2[N] / y1[N]) / (t2 - t1)
    assert measured == pytest.approx(omega, rel=5e-3)


def test_prompt_jump():
    """Right after a small reactivity step the power jumps by ~ beta/(beta - rho)."""
    p = ReactorParams(feedback=False, xenon_feedback=False)
    core = ReactorCore(p)
    rho = 100e-5
    y = core.reference_state()
    y[Z] = brentq(lambda z: p.rod_worth(np.asarray(z)) - p.rod_worth(np.asarray(p.z0)) - rho, 0.0, 1.0)
    y1 = core.advance(y, HOLD(y), 0.05, 0.0005)  # >> Lambda/beta, << delayed time scales
    assert y1[N] == pytest.approx(p.beta / (p.beta - rho), rel=0.02)


def test_xenon_peak_after_shutdown_matches_analytic():
    """With the flux removed, xenon follows the closed-form iodine-decay solution."""
    p = ReactorParams()
    core = ReactorCore(p)
    y0 = core.reference_state()
    li, lx = p.lambda_I, p.lambda_X
    g = p.gamma_I + p.gamma_X
    kI = (p.lambda_X + p.sigma_X_phi0) * p.gamma_I / g  # coefficient of i in dx/dt
    x_analytic = lambda t: np.exp(-lx * t) + kI / (li - lx) * (np.exp(-lx * t) - np.exp(-li * t))  # noqa: E731
    t_peak = np.log((li / lx) * (1 - (li - lx) / kI)) / (li - lx)
    assert 6 * 3600 < t_peak < 14 * 3600  # textbook: xenon peaks roughly 7-11 h after shutdown

    # integrate only the (i, x) subsystem at n = 0 with the model's own right-hand side
    def rhs(t, s):
        y = y0.copy()
        y[N], y[I], y[X] = 0.0, s[0], s[1]
        d = core.f(y, HOLD(y))
        return [d[I], d[X]]
    sol = solve_ivp(rhs, [0, 20 * 3600], [1.0, 1.0], rtol=1e-10, atol=1e-12, dense_output=True)
    ts = np.linspace(0, 20 * 3600, 400)
    np.testing.assert_allclose(sol.sol(ts)[1], x_analytic(ts), rtol=1e-6)
    assert x_analytic(t_peak) > 1.5  # substantial build-up above equilibrium


def test_equilibrium_xenon_worth_is_textbook_sized():
    assert 0.015 < ReactorParams().rho_X0 < 0.035  # ~2-3 % dk/k


def test_energy_balance_and_negative_feedback():
    """Insert rods: power settles at a lower, stable level where heat removed equals heat produced."""
    sim = ReactorSim(dt=30.0, init={"warmup_steps": [0, 0], "xenon_scale": [1, 1], "iodine_scale": [1, 1]})
    sim.reset(np.random.default_rng(0))
    for _ in range(3):
        sim.step(np.array([-1.0, 1.0, 560.0]))
    for _ in range(40):
        sim.step(np.array([0.0, 1.0, 560.0]))
    y, p = sim.y, sim.params
    assert 0.3 < y[N] < 0.98
    removed = 2.0 * y[W] * p.mdot_cp * (y[TC] - y[TIN])
    assert removed == pytest.approx(p.P0 * y[N], rel=5e-3)
    assert y[TF] - y[TC] == pytest.approx(p.P0 * y[N] / p.UA, rel=5e-3)
    assert abs(sim.core.reactivity(y)) < 2e-5  # critical again


def test_ros2_agrees_with_radau_on_a_manoeuvre():
    """Fixed-step ROS2 vs. tight-tolerance SciPy Radau on a full random training programme."""
    sim = ReactorSim(dt=30.0)
    rng = np.random.default_rng(3)
    sim.reset(rng)
    y0 = sim.get_state()
    acts = sim.sample_programme(rng, 40, "train")
    ours = [y0]
    for a in acts:
        sim.step(a)
        ours.append(sim.get_state())
    ours = np.array(ours)
    core, y = sim.core, y0.copy()
    ref = [y0]
    for a in acts:
        sol = solve_ivp(lambda t, s: core.f(s, a), [0, sim.dt], y, method="Radau",
                        jac=lambda t, s: core.jac(s), rtol=1e-10, atol=1e-12)
        y = sol.y[:, -1]
        y[Z] = np.clip(y[Z], 0, 1)
        ref.append(y)
    ref = np.array(ref)
    scale = np.maximum(np.abs(ref).max(axis=0), 1e-6)
    assert np.max(np.abs(ours - ref) / scale) < 1e-3
    assert np.ptp(ref[:, N]) > 0.05  # the manoeuvre actually moved the power


def test_ros2_second_order_convergence():
    core = ReactorCore(ReactorParams())
    y0 = core.reference_state()
    u = np.array([0.5, 0.9, 556.0])
    ref = core.advance(y0, u, 20.0, 0.0025)
    errs = [abs(core.advance(y0, u, 20.0, h)[N] - ref[N]) for h in (0.4, 0.2, 0.1)]
    order = np.log2(errs[0] / errs[1]), np.log2(errs[1] / errs[2])
    assert all(1.6 < o < 2.6 for o in order), (errs, order)


def test_precursors_track_power_at_steady_state():
    sim = ReactorSim(dt=30.0, init={"warmup_steps": [0, 0], "xenon_scale": [1, 1], "iodine_scale": [1, 1]})
    sim.reset(np.random.default_rng(0))
    sim.step(np.array([-1.0, 1.0, 560.0]))
    for _ in range(60):
        sim.step(np.array([0.0, 1.0, 560.0]))
    np.testing.assert_allclose(sim.y[C0:C0 + 6], sim.y[N], rtol=2e-3)


def test_training_programmes_stay_in_a_sane_envelope():
    sim = ReactorSim(dt=30.0)
    lo, hi, tf = [], [], []
    for s in range(20):
        rng = np.random.default_rng(100 + s)
        sim.reset(rng)
        for a in sim.sample_programme(rng, 120, "train"):
            sim.step(a)
            lo.append(sim.y[N])
            hi.append(sim.y[N])
            tf.append(sim.y[TF])
            assert np.all(a >= sim.act_train_low - 1e-12) and np.all(a <= sim.act_train_high + 1e-12)
    assert min(lo) > 0.05 and max(hi) < 2.0 and max(tf) < 1500.0
    assert max(hi) - min(lo) > 0.4  # the programmes exercise a wide power range
