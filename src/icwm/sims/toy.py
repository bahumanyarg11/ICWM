"""Tiny linear system with a known optimum, used only by tests and the plumbing check.

``x' = A x + B a`` (a damped double integrator driven by a force).  Because it
is linear, the DMDc baseline can represent it exactly and the LQ tracking
optimum is available in closed form, which gives planner and metric tests a
ground truth.
"""
from __future__ import annotations

from typing import Any

import numpy as np

from icwm.sims.base import ObsSpec, Simulator


class ToySim(Simulator):
    name = "toy"
    act_names = ["force"]

    def __init__(self, dt: float = 1.0, damping: float = 0.1):
        self.dt = float(dt)
        self.A = np.array([[1.0, 0.1], [0.0, 1.0 - damping]])
        self.B = np.array([[0.0], [0.1]])
        self.obs_spec = ObsSpec(["pos", "vel"], {}, {"pos": 0, "vel": 1}, 0)
        self.act_low = np.array([-2.0])
        self.act_high = np.array([2.0])
        self.act_train_low = np.array([-1.0])
        self.act_train_high = np.array([1.0])
        self.x = np.zeros(2)

    def reset(self, rng: np.random.Generator) -> np.ndarray:
        self.x = rng.uniform(-1.0, 1.0, size=2)
        return self.observe()

    def step(self, action: np.ndarray) -> np.ndarray:
        self.x = self.A @ self.x + self.B @ self.clip_action(action)
        return self.observe()

    def observe(self) -> np.ndarray:
        return self.x.copy()

    def get_state(self) -> Any:
        return self.x.copy()

    def set_state(self, state: Any) -> None:
        self.x = np.array(state, dtype=np.float64, copy=True)

    def sample_programme(self, rng: np.random.Generator, n_steps: int, dist: str = "train",
                         state: Any = None) -> np.ndarray:
        lo, hi = (self.act_train_low, self.act_train_high) if dist == "train" else (self.act_low, self.act_high)
        acts = np.empty((n_steps, 1))
        t = 0
        while t < n_steps:
            seg = 1 + int(rng.geometric(0.3))
            acts[t:t + seg] = rng.uniform(lo, hi)
            t += seg
        return acts
