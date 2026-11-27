"""Lumped PWR-like fission reactor: point kinetics + iodine/xenon + thermal hydraulics.

State (per batch row, 14 numbers)::

    n        neutron power, fraction of rated power P0
    c[0:6]   delayed-neutron precursor groups, normalised to their rated-power equilibrium
    i, x     iodine-135 / xenon-135, normalised to their rated-power equilibrium
    Tf, Tc   lumped fuel / core-average coolant temperature [K]
    z        control-bank position, fraction withdrawn (actuator state)
    w        coolant mass-flow fraction (actuator state, first-order pump lag)
    Tin      core inlet temperature [K] (actuator state, first-order lag)

Equations (Hetrick, *Dynamics of Nuclear Reactors*; Kerlin & Upadhyaya,
*Dynamics and Control of Nuclear Reactors*; Duderstadt & Hamilton ch. 6, 15)::

    dn/dt   = (rho - beta)/Lambda * n + sum_k (beta_k/Lambda) c_k
    dc_k/dt = lambda_k (n - c_k)
    di/dt   = lambda_I (n - i)
    dx/dt   = (lambda_X + s) [g_X n + g_I i] - (lambda_X + s n) x,   s = sigma_X phi0
    Mf cf dTf/dt = P0 n - UA (Tf - Tc)
    Mc cc dTc/dt = UA (Tf - Tc) - 2 w mdot cp (Tc - Tin)
    dz/dt   = v_max * a_rod               (clipped to [0, 1])
    dw/dt   = (a_flow - w)/tau_w
    dTin/dt = (a_Tin - Tin)/tau_in
    rho = W(z) - W(z0) + alpha_f (Tf - Tf0) + alpha_c (Tc - Tc0) - rho_X0 (x - 1)

with the S-shaped integral rod worth ``W(z) = rho_rod (z - sin(2 pi z)/(2 pi))``.
The reference point (n=1, z=z0, w=1, Tin=Tin0, equilibrium xenon) is critical
by construction.

Integration: the prompt-neutron time scale (Lambda/beta ~ 3 ms) makes the
system stiff, so each control interval is integrated with a fixed-step,
L-stable, second-order Rosenbrock scheme (ROS2; Verwer et al., SIAM J. Sci.
Comput. 20, 1999) using the analytic Jacobian.  Fixed steps make every
trajectory a pure function of (state, actions): restoring a snapshot and
replaying actions is bit-for-bit reproducible, and the scheme is vectorised
over a batch so the oracle planner can evaluate hundreds of candidate action
sequences at once.  Accuracy is validated against SciPy Radau and analytic
results in ``tests/test_reactor_physics.py``.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

import numpy as np

from icwm.sims.base import ObsSpec, SimulationError, Simulator

# U-235 thermal fission, six delayed groups (Keepin).
BETA_K = np.array([0.000215, 0.001424, 0.001274, 0.002568, 0.000748, 0.000273])
LAMBDA_K = np.array([0.0124, 0.0305, 0.111, 0.301, 1.14, 3.01])

N, C0, I, X, TF, TC, Z, W, TIN = 0, 1, 7, 8, 9, 10, 11, 12, 13
NSTATE = 14
STATE_NAMES = ["n"] + [f"c{k+1}" for k in range(6)] + ["iodine", "xenon", "T_fuel", "T_cool", "rod", "flow", "T_in"]


@dataclass
class ReactorParams:
    Lambda: float = 2.0e-5            # prompt generation time [s]
    beta_k: np.ndarray = field(default_factory=lambda: BETA_K.copy())
    lambda_k: np.ndarray = field(default_factory=lambda: LAMBDA_K.copy())
    # xenon / iodine
    gamma_I: float = 0.0639
    gamma_X: float = 0.00237
    lambda_I: float = 2.87e-5         # [1/s]
    lambda_X: float = 2.09e-5         # [1/s]
    sigma_X_phi0: float = 7.8e-5      # sigma_a^Xe * rated thermal flux [1/s] (2.6e-18 cm2 * 3e13)
    nu: float = 2.43
    # thermal hydraulics
    P0: float = 3.0e9                 # rated thermal power [W]
    Mf_cf: float = 4.0e7              # fuel heat capacity [J/K]
    Mc_cc: float = 7.0e7              # in-core coolant heat capacity [J/K]
    UA: float = 9.375e6               # fuel-to-coolant conductance [W/K]  -> Tf0 - Tc0 = 320 K
    mdot_cp: float = 8.5714e7         # rated flow * cp [W/K]              -> core dT = 35 K
    Tin0: float = 560.0               # rated inlet temperature [K]
    # reactivity
    alpha_f: float = -2.5e-5          # Doppler coefficient [1/K]
    alpha_c: float = -2.0e-4          # moderator coefficient [1/K]
    rho_rod: float = 0.03             # total bank worth
    z0: float = 0.7                   # critical rod position at the reference point
    # actuators
    v_rod: float = 0.02 / 30.0        # max rod speed [fraction/s]
    tau_w: float = 10.0               # pump lag [s]
    tau_in: float = 30.0              # inlet-temperature lag [s]
    # switches used by the physics tests
    feedback: bool = True
    xenon_feedback: bool = True

    @property
    def beta(self) -> float:
        return float(np.sum(self.beta_k))

    @property
    def Tc0(self) -> float:
        return self.Tin0 + self.P0 / (2.0 * self.mdot_cp)

    @property
    def Tf0(self) -> float:
        return self.Tc0 + self.P0 / self.UA

    @property
    def rho_X0(self) -> float:
        """Magnitude of equilibrium xenon worth at rated power."""
        s = self.sigma_X_phi0
        return (self.gamma_I + self.gamma_X) / self.nu * s / (self.lambda_X + s)

    def rod_worth(self, z: np.ndarray) -> np.ndarray:
        return self.rho_rod * (z - np.sin(2 * np.pi * z) / (2 * np.pi))

    def rod_worth_slope(self, z: np.ndarray) -> np.ndarray:
        return self.rho_rod * (1.0 - np.cos(2 * np.pi * z))


class ReactorCore:
    """Batched right-hand side, Jacobian and ROS2 stepper (pure functions of arrays).

    This is the hot path of data generation and of the oracle planner, so constants are
    precomputed and the constant part of the Jacobian is built once.
    """

    def __init__(self, params: ReactorParams):
        p = self.p = params
        self._beta = p.beta
        self._bk_L = p.beta_k / p.Lambda
        self._W0 = float(p.rod_worth(np.asarray(p.z0)))
        self._Tf0, self._Tc0, self._rX0 = p.Tf0, p.Tc0, p.rho_X0
        g = p.gamma_I + p.gamma_X
        self._kXn = (p.lambda_X + p.sigma_X_phi0) * p.gamma_X / g
        self._kXi = (p.lambda_X + p.sigma_X_phi0) * p.gamma_I / g
        J0 = np.zeros((NSTATE, NSTATE))
        J0[N, C0:C0 + 6] = self._bk_L
        for k in range(6):
            J0[C0 + k, N] = p.lambda_k[k]
            J0[C0 + k, C0 + k] = -p.lambda_k[k]
        J0[I, N], J0[I, I] = p.lambda_I, -p.lambda_I
        J0[X, I] = self._kXi
        J0[TF, N], J0[TF, TF], J0[TF, TC] = p.P0 / p.Mf_cf, -p.UA / p.Mf_cf, p.UA / p.Mf_cf
        J0[TC, TF] = p.UA / p.Mc_cc
        J0[W, W], J0[TIN, TIN] = -1.0 / p.tau_w, -1.0 / p.tau_in
        self._J0 = J0
        self._eye = np.eye(NSTATE)

    def reference_state(self) -> np.ndarray:
        p = self.p
        y = np.ones(NSTATE)
        y[TF], y[TC], y[Z], y[W], y[TIN] = p.Tf0, p.Tc0, p.z0, 1.0, p.Tin0
        return y

    def reactivity(self, y: np.ndarray) -> np.ndarray:
        p = self.p
        z = y[..., Z]
        rho = p.rho_rod * (z - np.sin(2 * np.pi * z) / (2 * np.pi)) - self._W0
        if p.feedback:
            rho = rho + p.alpha_f * (y[..., TF] - self._Tf0) + p.alpha_c * (y[..., TC] - self._Tc0)
        if p.xenon_feedback:
            rho = rho - self._rX0 * (y[..., X] - 1.0)
        return rho

    def rod_rate(self, y: np.ndarray, u: np.ndarray) -> np.ndarray:
        """Rod speed with end stops: no motion past z=0 or z=1."""
        v = self.p.v_rod * u[..., 0]
        z = y[..., Z]
        return np.where(((z <= 0.0) & (v < 0)) | ((z >= 1.0) & (v > 0)), 0.0, v)

    def f(self, y: np.ndarray, u: np.ndarray, rho: np.ndarray | None = None) -> np.ndarray:
        p = self.p
        n = y[..., N]
        c = y[..., C0:C0 + 6]
        if rho is None:
            rho = self.reactivity(y)
        d = np.empty_like(y)
        d[..., N] = (rho - self._beta) / p.Lambda * n + (c * self._bk_L).sum(-1)
        d[..., C0:C0 + 6] = p.lambda_k * (n[..., None] - c)
        d[..., I] = p.lambda_I * (n - y[..., I])
        d[..., X] = self._kXn * n + self._kXi * y[..., I] - (p.lambda_X + p.sigma_X_phi0 * n) * y[..., X]
        q = p.UA * (y[..., TF] - y[..., TC])
        d[..., TF] = (p.P0 * n - q) / p.Mf_cf
        d[..., TC] = (q - 2.0 * y[..., W] * p.mdot_cp * (y[..., TC] - y[..., TIN])) / p.Mc_cc
        d[..., Z] = self.rod_rate(y, u)
        d[..., W] = (u[..., 1] - y[..., W]) / p.tau_w
        d[..., TIN] = (u[..., 2] - y[..., TIN]) / p.tau_in
        return d

    def jac(self, y: np.ndarray, rho: np.ndarray | None = None) -> np.ndarray:
        p = self.p
        n = y[..., N]
        if rho is None:
            rho = self.reactivity(y)
        J = np.empty(y.shape + (NSTATE,))
        J[...] = self._J0
        nL = n / p.Lambda
        J[..., N, N] = (rho - self._beta) / p.Lambda
        if p.feedback:
            J[..., N, TF] = p.alpha_f * nL
            J[..., N, TC] = p.alpha_c * nL
        if p.xenon_feedback:
            J[..., N, X] = -self._rX0 * nL
        J[..., N, Z] = p.rho_rod * (1.0 - np.cos(2 * np.pi * y[..., Z])) * nL
        J[..., X, N] = self._kXn - p.sigma_X_phi0 * y[..., X]
        J[..., X, X] = -(p.lambda_X + p.sigma_X_phi0 * n)
        wm = 2.0 * p.mdot_cp / p.Mc_cc
        J[..., TC, TC] = -p.UA / p.Mc_cc - wm * y[..., W]
        J[..., TC, W] = -wm * (y[..., TC] - y[..., TIN])
        J[..., TC, TIN] = wm * y[..., W]
        return J

    _GAMMA = 1.0 + 1.0 / np.sqrt(2.0)

    def ros2_step(self, y: np.ndarray, u: np.ndarray, h: float) -> np.ndarray:
        """One L-stable ROS2 step of size ``h`` for ``y[..., 14]`` with constant ``u[..., 3]``."""
        rho = self.reactivity(y)
        Ainv = np.linalg.inv(self._eye - (self._GAMMA * h) * self.jac(y, rho))
        # einsum (plain C loops) instead of BLAS matmul: BLAS picks kernels by array shape, which
        # would make a row's result depend on how many other rows are in the batch
        k1 = np.einsum("...ij,...j->...i", Ainv, self.f(y, u, rho))
        k2 = np.einsum("...ij,...j->...i", Ainv, self.f(y + h * k1, u) - 2.0 * k1)
        y_new = y + 1.5 * h * k1 + 0.5 * h * k2
        y_new[..., Z] = np.clip(y_new[..., Z], 0.0, 1.0)
        return y_new

    def advance(self, y: np.ndarray, u: np.ndarray, dt: float, h: float) -> np.ndarray:
        """Advance ``dt`` with ``round(dt/h)`` equal sub-steps."""
        m = max(1, int(round(dt / h)))
        hh = dt / m
        for _ in range(m):
            y = self.ros2_step(y, u, hh)
        return y


class ReactorSim(Simulator):
    """Reactor with the common simulator interface.

    Actions (held over each control interval ``dt``):
      ``rod_speed``  in [-1, 1]      fraction of the maximum bank speed (+ = withdraw)
      ``flow_set``   in [0.6, 1.1]   coolant-flow setpoint (fraction of rated)
      ``Tin_set``    in [545, 570] K inlet-temperature setpoint

    ``obs_mode="full"`` observes the complete 14-dim state (Markov);
    ``"partial"`` observes only what plant instrumentation gives (power, hot/cold
    leg temperature, rod position, flow) so precursors, iodine, xenon and fuel
    temperature are hidden and history matters.
    """
    name = "reactor"
    act_names = ["rod_speed", "flow_set", "Tin_set"]

    def __init__(self, dt: float = 30.0, substep: float = 0.5, obs_mode: str = "full",
                 init: dict | None = None, programme: dict | None = None, params: dict | None = None):
        self.dt = float(dt)
        self.substep = float(substep)
        self.params = ReactorParams(**(params or {}))
        self.core = ReactorCore(self.params)
        self.obs_mode = obs_mode
        self.act_low = np.array([-1.0, 0.6, 545.0])
        self.act_high = np.array([1.0, 1.1, 570.0])
        self.act_train_low = np.array([-0.6, 0.8, 553.0])
        self.act_train_high = np.array([0.6, 1.05, 565.0])
        # rod band the training programmes keep the bank inside (the hard range is [0, 1])
        self.z_train = (0.58, 0.80)
        self.z_ood = (0.50, 0.88)
        self.init_cfg = {"warmup_steps": [0, 40], "xenon_scale": [0.7, 1.3], "iodine_scale": [0.7, 1.3], **(init or {})}
        self.prog_cfg = {"mean_segment": 8.0, "p_hold": 0.5, "p_ramp": 0.3, **(programme or {})}
        if obs_mode == "full":
            self.obs_spec = ObsSpec(list(STATE_NAMES), {}, {s: k for k, s in enumerate(STATE_NAMES)}, 0)
        elif obs_mode == "partial":
            names = ["n", "T_hot", "T_in", "rod", "flow"]
            self.obs_spec = ObsSpec(names, {}, {s: k for k, s in enumerate(names)}, 0)
        else:
            raise ValueError(obs_mode)
        self.y = self.core.reference_state()

    # -- state ------------------------------------------------------------------------
    def get_state(self) -> np.ndarray:
        return self.y.copy()

    def set_state(self, state: np.ndarray) -> None:
        self.y = np.array(state, dtype=np.float64, copy=True)

    def _obs_of(self, y: np.ndarray) -> np.ndarray:
        if self.obs_mode == "full":
            return y.copy()
        t_hot = 2.0 * y[..., TC] - y[..., TIN]
        return np.stack([y[..., N], t_hot, y[..., TIN], y[..., Z], y[..., W]], axis=-1)

    def observe(self) -> np.ndarray:
        return self._obs_of(self.y)

    # -- dynamics ---------------------------------------------------------------------
    def step(self, action: np.ndarray) -> np.ndarray:
        u = self.clip_action(action)
        # same batched code path as rollout_from, so single and batched rollouts agree bit-for-bit
        y = self.core.advance(self.y[None], u[None], self.dt, self.substep)[0]
        if not np.all(np.isfinite(y)) or y[N] <= 0.0 or y[N] > 50.0:
            raise SimulationError("reactor state left the valid range")
        self.y = y
        return self.observe()

    def rollout_many(self, states: list, actions: np.ndarray) -> np.ndarray:
        return self.rollout_from(np.stack(states), actions)

    def rollout_from(self, state: np.ndarray, actions: np.ndarray) -> np.ndarray:
        """Vectorised what-if rollouts: ``actions[B, H, 3]`` from one state (or ``state[B, 14]``)."""
        actions = np.clip(np.asarray(actions, dtype=np.float64), self.act_low, self.act_high)
        B, H = actions.shape[:2]
        state = np.asarray(state, dtype=np.float64)
        y = np.broadcast_to(state, (B, NSTATE)).copy()
        out = np.full((B, H, self.obs_dim), np.nan)
        alive = np.ones(B, dtype=bool)
        with np.errstate(all="ignore"):
            for t in range(H):
                y = self.core.advance(y, actions[:, t], self.dt, self.substep)
                ok = np.all(np.isfinite(y), axis=-1) & (y[:, N] > 0.0) & (y[:, N] <= 50.0)
                alive &= ok
                y[~alive] = self.core.reference_state()  # keep dead rows numerically harmless
                out[alive, t] = self._obs_of(y[alive])
        return out

    # -- initial conditions and programmes --------------------------------------------
    def reset(self, rng: np.random.Generator) -> np.ndarray:
        """Reference state with perturbed iodine/xenon, then a random warm-up programme."""
        c = self.init_cfg
        y = self.core.reference_state()
        y[X] *= rng.uniform(*c["xenon_scale"])
        y[I] *= rng.uniform(*c["iodine_scale"])
        # re-balance the rods so the perturbed xenon state starts critical at n = 1
        y[Z] = self._critical_rod(y)
        self.y = y
        n_warm = int(rng.integers(c["warmup_steps"][0], c["warmup_steps"][1] + 1))
        if n_warm > 0:
            for a in self.sample_programme(rng, n_warm, "train"):
                self.step(a)
        return self.observe()

    def _critical_rod(self, y: np.ndarray) -> float:
        """Rod position that makes ``y`` exactly critical (bisection on the monotone worth curve)."""
        p = self.params
        target = p.rod_worth(np.asarray(y[Z])) - self.core.reactivity(y)
        lo, hi = 0.0, 1.0
        for _ in range(80):
            mid = 0.5 * (lo + hi)
            if p.rod_worth(np.asarray(mid)) < target:
                lo = mid
            else:
                hi = mid
        return 0.5 * (lo + hi)

    def sample_programme(self, rng: np.random.Generator, n_steps: int, dist: str = "train",
                         state: Any = None) -> np.ndarray:
        """Piecewise programme: rod moves toward random targets inside a band; flow and
        inlet-temperature setpoints hold, step or ramp between random levels."""
        y = self.y if state is None else np.asarray(state)
        c = self.prog_cfg
        if dist == "train":
            lo, hi, zband, vmax = self.act_train_low, self.act_train_high, self.z_train, self.act_train_high[0]
        elif dist == "ood":
            lo, hi, zband, vmax = self.act_low, self.act_high, self.z_ood, self.act_high[0]
        else:
            raise ValueError(dist)
        acts = np.empty((n_steps, 3))
        dz_max = self.params.v_rod * self.dt
        # rod: kinematics are known exactly, so the generator tracks z itself
        z = float(y[Z])
        t = 0
        while t < n_steps:
            seg = 1 + int(rng.geometric(1.0 / c["mean_segment"]))
            if rng.random() < c["p_hold"]:
                speed, target = 0.0, z
            else:
                target = rng.uniform(*zband)
                speed = rng.uniform(0.2, 1.0) * vmax
            for _ in range(seg):
                if t >= n_steps:
                    break
                a = float(np.clip((target - z) / dz_max, -speed, speed)) if speed > 0 else 0.0
                # if the bank has drifted outside the band, drive it back
                if z < zband[0]:
                    a = max(a, 0.2 * vmax)
                elif z > zband[1]:
                    a = min(a, -0.2 * vmax)
                acts[t, 0] = a
                z = float(np.clip(z + a * dz_max, 0.0, 1.0))
                t += 1
        # level actuators: hold / step / ramp
        for j, cur in ((1, float(y[W])), (2, float(y[TIN]))):
            level = float(np.clip(cur, lo[j], hi[j]))
            t = 0
            while t < n_steps:
                seg = 1 + int(rng.geometric(1.0 / c["mean_segment"]))
                r = rng.random()
                if r < c["p_hold"]:
                    new = level
                else:
                    new = rng.uniform(lo[j], hi[j])
                ramp = (r >= c["p_hold"]) and (rng.random() < c["p_ramp"])
                for s in range(seg):
                    if t >= n_steps:
                        break
                    acts[t, j] = level + (new - level) * (s + 1) / seg if ramp else new
                    t += 1
                level = new
        return acts
