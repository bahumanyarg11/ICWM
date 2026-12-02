"""TORAX (google-deepmind/torax) behind the common simulator interface.

Pinned to ``torax==2.0.0`` (see docs/decisions.md D-03): the stepping API used here lives
in ``torax.experimental`` and is not stable across releases.  Verified on that version:

* ``torax.experimental.make_step_fn(ToraxConfig)`` returns a step function; one control
  interval is a ``jax.lax.while_loop`` over solver steps (TORAX may backtrack its dt).
* Actions are written into the runtime-parameter provider *inside* the jitted interval
  function as two-point time series covering the interval, so array shapes never change
  and there is exactly one compilation per process.
* The complete state is ``(SimState, PostProcessedOutputs)`` plus the previous actuator
  values (start point of the ramped actuators).  These are immutable JAX pytrees, so a
  snapshot is a set of references and restore-and-replay is bit-for-bit identical
  (checked in tests/test_torax.py).

Scenario: the ITER-hybrid ramp-up example shipped with TORAX (CHEASE geometry, QLKNN
transport), 25 radial cells.  Actions per control interval (default 1 s):

    dIp      plasma-current ramp rate [MA/s]         (integrating actuator, like a rod speed)
    P_heat   auxiliary heating power [MW]
    heat_rho heating deposition radius [rho_norm]
    cd_frac  externally driven current / Ip [-]
    gas_puff gas-puff particle source [1e21 /s]
    pellet   pellet particle source [1e21 /s]
    ne_ped   pedestal-top density target [Greenwald fraction] (ramped over the interval)

Observation: T_e, T_i [keV], n_e [1e20 m^-3] and the rotational transform iota = 1/q on the
cell grid, then scalars
(Ip [MA], W_thermal [MJ], beta_N, li3, q95, q_min, line-averaged Greenwald fraction,
previous ne_ped command).

The profile carries iota, not q (docs/decisions.md D-06b): when the core current density
collapses (a current hole), q on the inner cells diverges -- values above 1e6 occur in ordinary
programmes -- while iota goes smoothly to zero.  ``q_profile: q`` restores the old layout so
that datasets generated before this change (``torax_v1``) can still be read.
"""
from __future__ import annotations

import copy
import os
from typing import Any, NamedTuple

import numpy as np

from icwm.sims.base import ObsSpec, SimulationError, Simulator

#              name        low    high   train_low train_high  default  max step (train programme)
_ACT = [("dIp",      -0.5,   0.5,   -0.25,    0.30,    0.0,   None),
        ("P_heat",    0.0,  70.0,    5.0,    55.0,   20.0,    8.0),
        ("heat_rho",  0.05,  0.7,    0.10,    0.50,   0.127,  0.08),
        ("cd_frac",   0.0,   0.5,    0.0,     0.35,   0.15,   0.05),
        ("gas_puff",  0.0,  20.0,    0.0,     5.0,    0.0,    1.0),
        ("pellet",    0.0,  20.0,    0.0,     5.0,    0.0,    1.0),
        ("ne_ped",    0.2,   0.9,    0.30,    0.75,   0.3,    0.03)]
IP_LIMITS = (3.0, 15.0)            # hard range of the plasma current [MA]
IP_BAND = {"train": (4.0, 13.0), "ood": (3.0, 15.0)}
PROFILES = ("T_e", "T_i", "n_e", "iota")
SCALARS = ("Ip", "W_th", "beta_N", "li3", "q95", "q_min", "f_GW", "ne_ped_cmd")
STEP_BUDGET_EXCEEDED = 100


class Snapshot(NamedTuple):
    sim_state: Any
    post: Any
    ip: float           # current-ramp integrator [MA]
    last: tuple         # last applied action (start point of ramps and of new programmes)
    n_intervals: int

    @property
    def ne_ped(self) -> float:
        return self.last[6]


def make_config(transport: str, solver: str, n_rho: int, dt_internal: float, min_dt: float) -> dict:
    from torax.examples import iterhybrid_rampup
    cfg = copy.deepcopy(iterhybrid_rampup.CONFIG)
    cfg["geometry"]["n_rho"] = n_rho

    def two_point(v):
        return {0.0: float(v), 1.0: float(v)}
    pc = cfg["profile_conditions"]
    pc["I_p"] = two_point(3e6)
    pc["n_e_right_bc"] = 0.2
    pc["normalize_n_e"] = True       # otherwise n_e_bar is silently ignored in 2.0.0
    src = cfg["sources"]
    src["generic_heat"]["P_total"] = two_point(20e6)
    src["generic_heat"]["gaussian_location"] = two_point(0.127)
    src["generic_current"]["fraction_of_total_current"] = two_point(0.15)
    src["gas_puff"]["S_total"] = two_point(0.0)
    src["pellet"]["S_total"] = two_point(0.0)
    cfg["pedestal"]["structure_model"]["n_e_top"] = two_point(0.3)
    if transport == "constant":
        cfg["transport"] = {"core_transport_models": {"prescribed": {
            "model_name": "prescribed", "chi_i": 1.0, "chi_e": 1.0, "D_e": 0.3, "V_e": -0.2}}}
    elif transport != "qlknn":
        raise ValueError(transport)
    if solver == "linear":
        cfg["solver"] = {"solver_type": "linear", "use_fixed_point": True, "n_fixed_point_iterations": 1,
                         "chi_pereverzev": 30, "D_pereverzev": 15, "use_pereverzev": True}
    elif solver != "newton_raphson":
        raise ValueError(solver)
    # TORAX's default min_dt (1e-8 s) lets a failing step crawl for minutes; 1e-3 s fails fast.
    cfg["time_step_calculator"] = {"calculator_type": "fixed", "dt": dt_internal, "dt_backtracking_factor": 3,
                                   "min_dt": min_dt, "t_final": 1.0e9}
    return cfg


class ToraxSim(Simulator):
    name = "torax"
    act_names = [a[0] for a in _ACT]

    def __init__(self, dt: float = 1.0, transport: str = "qlknn", solver: str = "newton_raphson", n_rho: int = 25,
                 max_steps_per_interval: int = 50, min_dt: float = 1e-3, init: dict | None = None,
                 programme: dict | None = None, q_profile: str = "iota"):
        try:
            import jax
            import torax
            from torax import experimental as tx
        except ImportError as e:  # pragma: no cover
            raise ImportError("the TORAX domain needs `pip install icwm[torax]` (torax==2.0.0)") from e
        if torax.__version__ != "2.0.0":
            raise RuntimeError(f"icwm's TORAX adapter is verified for torax==2.0.0 only (found {torax.__version__})")
        cache = os.environ.get("ICWM_JAX_CACHE")
        if cache:
            jax.config.update("jax_compilation_cache_dir", cache)
        self._jax, self._torax, self._tx = jax, torax, tx
        if q_profile not in ("iota", "q"):
            raise ValueError(f"sim.q_profile must be 'iota' or 'q' (got {q_profile!r})")
        self.q_profile = q_profile
        self.dt = float(dt)
        self.n_rho = int(n_rho)
        self.max_steps = int(max_steps_per_interval)
        self.cfg_dict = make_config(transport, solver, n_rho, self.dt, min_dt)
        self.step_fn = tx.make_step_fn(torax.ToraxConfig.from_dict(self.cfg_dict))
        self._allow_backtracking = bool(self.step_fn.runtime_params_provider.time_step_calculator.allow_backtracking)
        self._interval_jit = jax.jit(self._interval)
        self._init_jit = jax.jit(self._init)
        self.act_low = np.array([a[1] for a in _ACT])
        self.act_high = np.array([a[2] for a in _ACT])
        self.act_train_low = np.array([a[3] for a in _ACT])
        self.act_train_high = np.array([a[4] for a in _ACT])
        self._default = np.array([a[5] for a in _ACT])
        self._max_step = np.array([a[6] or 0.0 for a in _ACT])
        names, profiles = [], {}
        for p in PROFILES[:3] + (q_profile,):
            profiles[p] = (len(names), len(names) + n_rho)
            names += [f"{p}_{i}" for i in range(n_rho)]
        scalars = {s: len(names) + k for k, s in enumerate(SCALARS)}
        self.obs_spec = ObsSpec(names + list(SCALARS), profiles, scalars, n_rho)
        self.init_cfg = {"T_core_keV": [3.0, 8.0], "ne_bar_fGW": [0.4, 1.0], "Ip_MA": [3.0, 6.0], "P_heat_MW": [5.0, 30.0],
                         "warmup_steps": [0, 10], **(init or {})}
        self.prog_cfg = {"mean_segment": 6.0, "p_hold": 0.4, **(programme or {})}
        self._snap: Snapshot | None = None

    # -- jitted kernels ---------------------------------------------------------------------------
    def _provider_for(self, provider, t0, t1, start, end):
        """Provider whose actuators cover [t0, t1]; ``start``/``end`` are TORAX-unit values [6]."""
        jnp, tx = self._jax.numpy, self._tx
        times = jnp.stack([t0, t1])
        paths = ["profile_conditions.I_p", "sources.generic_heat.P_total", "sources.generic_heat.gaussian_location",
                 "sources.generic_current.fraction_of_total_current", "sources.gas_puff.S_total",
                 "sources.pellet.S_total", "pedestal.structure_model.n_e_top"]
        return provider.update_provider_from_mapping({
            p: tx.TimeVaryingScalarUpdate(value=jnp.stack([start[i], end[i]]), time=times) for i, p in enumerate(paths)})

    def _interval(self, step_fn, state, post, start, end):
        jnp, jax = self._jax.numpy, self._jax
        dt = jnp.asarray(self.dt, dtype=state.t.dtype)
        provider = self._provider_for(step_fn.runtime_params_provider, state.t, state.t + dt, start, end)
        eps = self._torax.constants.CONSTANTS.eps

        def cond(c):
            remaining, st, _, n = c
            failed = (st.solver_numeric_outputs.solver_error_state == 1) if self._allow_backtracking else False
            return (remaining > eps) & jnp.logical_not(failed) & (n < self.max_steps)

        def body(c):
            remaining, st, pp, n = c
            st, pp = step_fn(st, pp, max_dt=remaining, runtime_params_overrides=provider)
            return remaining - st.dt, st, pp, n + 1
        remaining, state, post, _ = jax.lax.while_loop(cond, body, (dt, state, post, jnp.zeros((), dtype=jnp.int32)))
        return state, post, dt - remaining

    def _init(self, step_fn, start, ic):
        jnp, tx = self._jax.numpy, self._tx
        provider = step_fn.runtime_params_provider
        t0 = jnp.asarray(provider.time_step_calculator.t_initial, dtype=start.dtype)
        provider = self._provider_for(provider, t0, t0 + self.dt, start, start)
        rho = jnp.asarray([0.0, 1.0], dtype=start.dtype)
        t_prof = jnp.stack([ic[0], jnp.asarray(0.1, start.dtype)])[None, :]
        provider = provider.update_provider_from_mapping({
            "profile_conditions.T_e": tx.TimeVaryingArrayUpdate(value=t_prof, rho_norm=rho),
            "profile_conditions.T_i": tx.TimeVaryingArrayUpdate(value=t_prof, rho_norm=rho),
            "profile_conditions.n_e_bar": tx.TimeVaryingScalarUpdate(value=ic[1][None])})
        return tx.get_initial_state_and_post_processed_outputs(step_fn, runtime_params_overrides=provider)

    @staticmethod
    def _to_torax(ip: float, a: np.ndarray) -> np.ndarray:
        """Actuator values in TORAX units: [Ip A, P W, rho, cd, gas 1/s, pellet 1/s, ne_ped]."""
        return np.array([ip * 1e6, a[1] * 1e6, a[2], a[3], a[4] * 1e21, a[5] * 1e21, a[6]])

    # -- interface --------------------------------------------------------------------------------
    def reset(self, rng: np.random.Generator) -> np.ndarray:
        c = self.init_cfg
        jnp = self._jax.numpy
        a0 = self._default.copy()
        ip = float(rng.uniform(*c["Ip_MA"]))
        a0[1] = rng.uniform(*c["P_heat_MW"])
        ic = jnp.asarray([rng.uniform(*c["T_core_keV"]), rng.uniform(*c["ne_bar_fGW"])])
        state, post = self._init_jit(self.step_fn, jnp.asarray(self._to_torax(ip, a0)), ic)
        self._check(state, post, self.dt)
        self._snap = Snapshot(state, post, ip, tuple(float(x) for x in a0), 0)
        n_warm = int(rng.integers(c["warmup_steps"][0], c["warmup_steps"][1] + 1))
        if n_warm > 0:
            for a in self.sample_programme(rng, n_warm, "train"):
                self.step(a)
        return self.observe()

    def _check(self, state, post, elapsed: float) -> None:
        err = int(self.step_fn.check_for_errors(state, post).value)
        if err == 0 and float(elapsed) < self.dt * (1.0 - 1e-9):
            err = STEP_BUDGET_EXCEEDED
        if err != 0:
            name = "STEP_BUDGET_EXCEEDED" if err == STEP_BUDGET_EXCEEDED else self._torax.SimError(err).name
            raise SimulationError(f"TORAX: {name}")

    def step(self, action: np.ndarray) -> np.ndarray:
        if self._snap is None:
            raise RuntimeError("call reset() first")
        jnp = self._jax.numpy
        a = self.clip_action(action)
        s = self._snap
        ip_new = float(np.clip(s.ip + a[0] * self.dt, *IP_LIMITS))      # current ramps; end stops like a rod
        start = self._to_torax(s.ip, np.concatenate([a[:6], [s.ne_ped]]))   # Ip and ne_ped ramp from their old values
        end = self._to_torax(ip_new, a)
        state, post, elapsed = self._interval_jit(self.step_fn, s.sim_state, s.post, jnp.asarray(start), jnp.asarray(end))
        self._check(state, post, elapsed)
        snap = Snapshot(state, post, ip_new, tuple(float(x) for x in a), s.n_intervals + 1)
        obs = self._obs_of(snap)
        if not np.all(np.isfinite(obs)):
            raise SimulationError("TORAX: non-finite observation")
        self._snap = snap
        return obs

    def _obs_of(self, s: Snapshot) -> np.ndarray:
        f = lambda x: np.asarray(x, dtype=np.float64)  # noqa: E731
        cp, pp = s.sim_state.core_profiles, s.post
        q_face = f(cp.poloidal_flux.q_face)
        if self.q_profile == "iota":       # bounded where q diverges; cell value = mean of the two face values
            with np.errstate(divide="ignore"):
                io = 1.0 / q_face
            qprof = 0.5 * (io[:-1] + io[1:])
        else:
            qprof = 0.5 * (q_face[:-1] + q_face[1:])
        prof = [f(cp.kinetic.T_e.value), f(cp.kinetic.T_i.value), f(cp.kinetic.n_e.value) / 1e20, qprof]
        scal = [f(cp.poloidal_flux.I_p_profile_face[-1]) / 1e6, f(pp.W_thermal_total) / 1e6, f(pp.beta_N), f(pp.li3),
                f(pp.q95), f(pp.q_min), f(pp.f_GW_n_e_line_avg), s.ne_ped]
        return np.concatenate(prof + [np.array(scal, dtype=np.float64)])

    def observe(self) -> np.ndarray:
        return self._obs_of(self._snap)

    def get_state(self) -> Snapshot:
        return self._snap           # immutable JAX arrays: a snapshot is a set of references

    def set_state(self, state: Snapshot) -> None:
        self._snap = state

    def export_state(self, state: Snapshot) -> dict:
        leaves = self._jax.tree.leaves((state.sim_state, state.post))
        return {"leaves": [np.asarray(x) for x in leaves], "ip": state.ip, "last": state.last, "n": state.n_intervals}

    def import_state(self, data: dict) -> Snapshot:
        if getattr(self, "_treedef", None) is None:     # any live state provides the tree structure
            keep = self._snap
            if keep is None:
                self.reset(np.random.default_rng(0))
            self._treedef = self._jax.tree.structure((self._snap.sim_state, self._snap.post))
            self._snap = keep
        jnp = self._jax.numpy
        treedef = self._treedef
        state, post = self._jax.tree.unflatten(treedef, [jnp.asarray(x) for x in data["leaves"]])
        return Snapshot(state, post, float(data["ip"]), tuple(data["last"]), int(data["n"]))

    def sample_programme(self, rng: np.random.Generator, n_steps: int, dist: str = "train", state: Any = None) -> np.ndarray:
        """Smooth piecewise programmes (white-noise actions break the transport solver): every
        actuator moves toward a random level at a bounded rate, then holds."""
        s = self._snap if state is None else state
        c = self.prog_cfg
        if dist == "train":
            lo, hi, rate = self.act_train_low, self.act_train_high, 1.0
        elif dist == "ood":
            lo, hi, rate = self.act_low, self.act_high, 2.0
        else:
            raise ValueError(dist)
        acts = np.empty((n_steps, len(_ACT)))
        # plasma current: ramp-rate commands that steer Ip toward targets inside a band
        ip, band, t = s.ip, IP_BAND[dist], 0
        while t < n_steps:
            seg = 1 + int(rng.geometric(1.0 / c["mean_segment"]))
            hold = rng.random() < c["p_hold"]
            target = ip if hold else rng.uniform(*band)
            speed = 0.0 if hold else rng.uniform(0.2, 1.0) * (hi[0] if target > ip else -lo[0])
            for _ in range(seg):
                if t >= n_steps:
                    break
                a = float(np.clip((target - ip) / self.dt, -speed, speed)) if speed > 0 else 0.0
                if ip < band[0]:
                    a = max(a, 0.3 * hi[0])
                elif ip > band[1]:
                    a = min(a, 0.3 * lo[0])
                acts[t, 0] = a
                ip = float(np.clip(ip + a * self.dt, *IP_LIMITS))
                t += 1
        for j in range(1, len(_ACT)):
            level = float(np.clip(s.last[j], lo[j], hi[j]))
            t = 0
            while t < n_steps:
                seg = 1 + int(rng.geometric(1.0 / c["mean_segment"]))
                target = level if rng.random() < c["p_hold"] else rng.uniform(lo[j], hi[j])
                step = rate * self._max_step[j] * rng.uniform(0.3, 1.0)
                for _ in range(seg):
                    if t >= n_steps:
                        break
                    level = level + float(np.clip(target - level, -step, step))
                    acts[t, j] = level
                    t += 1
        return acts
