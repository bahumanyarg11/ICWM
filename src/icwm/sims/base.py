"""Common simulator interface.

Time indexing used everywhere in this package::

    obs[0] --act[0]--> obs[1] --act[1]--> ... --act[T-1]--> obs[T]

``step(a)`` advances one control interval ``dt`` with the action held constant
and returns the observation at the *end* of the interval.  ``get_state`` /
``set_state`` give exact snapshots: restoring a snapshot and replaying the same
actions reproduces the trajectory (bit-for-bit for the reactor; see
``tests/test_branching.py`` for the stated tolerance per simulator).
"""
from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from typing import Any

import numpy as np


class SimulationError(RuntimeError):
    """The simulator failed (non-finite state, solver failure) for this action."""


@dataclass
class ObsSpec:
    """Layout of the flat observation vector.

    ``profiles`` maps a channel name to a slice of length ``n_grid`` (radial
    profiles on a common grid); ``scalars`` maps names to single indices.
    Models that exploit spatial structure (the spatial neural operator) read
    this; everything else treats the observation as a flat vector.
    """
    names: list[str]
    profiles: dict[str, tuple[int, int]] = field(default_factory=dict)
    scalars: dict[str, int] = field(default_factory=dict)
    n_grid: int = 0

    @property
    def dim(self) -> int:
        return len(self.names)

    def index(self, name: str) -> int:
        return self.names.index(name)

    def to_dict(self) -> dict:
        return {"names": self.names, "profiles": {k: list(v) for k, v in self.profiles.items()},
                "scalars": self.scalars, "n_grid": self.n_grid}

    @staticmethod
    def from_dict(d: dict) -> "ObsSpec":
        return ObsSpec(list(d["names"]), {k: tuple(v) for k, v in d["profiles"].items()},
                       dict(d["scalars"]), int(d["n_grid"]))


class Simulator(ABC):
    name: str = "sim"
    dt: float = 1.0                 # control interval [s]
    obs_spec: ObsSpec
    act_names: list[str]
    act_low: np.ndarray             # physical action bounds (hard limits)
    act_high: np.ndarray
    # Sub-box the *training* programmes stay inside; interventions may leave it
    # (but never the hard limits) to probe distance from the training distribution.
    act_train_low: np.ndarray
    act_train_high: np.ndarray

    @property
    def obs_dim(self) -> int:
        return self.obs_spec.dim

    @property
    def act_dim(self) -> int:
        return len(self.act_names)

    # -- core API -----------------------------------------------------------------
    @abstractmethod
    def reset(self, rng: np.random.Generator) -> np.ndarray:
        """Draw an initial condition and return the first observation."""

    @abstractmethod
    def step(self, action: np.ndarray) -> np.ndarray:
        """Advance one control interval; returns the new observation."""

    @abstractmethod
    def observe(self) -> np.ndarray:
        """Observation of the current state (no side effects)."""

    @abstractmethod
    def get_state(self) -> Any:
        """Opaque, picklable snapshot of the *complete* simulator state."""

    @abstractmethod
    def set_state(self, state: Any) -> None:
        """Restore a snapshot from :meth:`get_state` exactly."""

    @abstractmethod
    def sample_programme(self, rng: np.random.Generator, n_steps: int, dist: str = "train",
                         state: Any = None) -> np.ndarray:
        """Random action programme ``[n_steps, act_dim]`` starting from ``state``
        (default: the current state).  ``dist`` is ``"train"`` (inside the training
        sub-box) or ``"ood"`` (full physical range, faster moves)."""

    # -- conveniences -------------------------------------------------------------
    def clip_action(self, action: np.ndarray) -> np.ndarray:
        return np.clip(np.asarray(action, dtype=np.float64), self.act_low, self.act_high)

    def rollout(self, actions: np.ndarray) -> np.ndarray:
        """Apply ``actions[H, A]`` from the current state; returns ``obs[H, D]``."""
        out = np.empty((len(actions), self.obs_dim))
        for t, a in enumerate(actions):
            out[t] = self.step(a)
        return out

    def rollout_from(self, state: Any, actions: np.ndarray) -> np.ndarray:
        """Batched what-if: ``actions[B, H, A]`` each applied from ``state``.

        Returns ``obs[B, H, D]``; rows whose simulation failed are NaN.  The
        simulator's own state is left at ``state``.  Subclasses may vectorise.
        """
        actions = np.asarray(actions, dtype=np.float64)
        out = np.full((actions.shape[0], actions.shape[1], self.obs_dim), np.nan)
        for b in range(actions.shape[0]):
            self.set_state(state)
            try:
                out[b] = self.rollout(actions[b])
            except SimulationError:
                pass
        self.set_state(state)
        return out

    def export_state(self, state: Any) -> Any:
        """Picklable form of a snapshot (identity unless the snapshot holds device arrays)."""
        return state

    def import_state(self, data: Any) -> Any:
        return data

    def rollout_many(self, states: list, actions: np.ndarray) -> np.ndarray:
        """One rollout per state: ``actions[N, H, A]`` with ``states[n]`` -> ``obs[N, H, D]`` (NaN on failure)."""
        return np.concatenate([self.rollout_from(st, actions[j:j + 1]) for j, st in enumerate(states)])

    def meta(self) -> dict:
        return {
            "name": self.name, "dt": float(self.dt), "obs_spec": self.obs_spec.to_dict(),
            "act_names": list(self.act_names),
            "act_low": np.asarray(self.act_low, float).tolist(),
            "act_high": np.asarray(self.act_high, float).tolist(),
            "act_train_low": np.asarray(self.act_train_low, float).tolist(),
            "act_train_high": np.asarray(self.act_train_high, float).tolist(),
        }


def make_sim(cfg: dict) -> Simulator:
    """Build a simulator from a ``sim:`` config section (``name`` selects the class)."""
    cfg = dict(cfg)
    name = cfg.pop("name")
    if name == "reactor":
        from icwm.sims.reactor import ReactorSim
        return ReactorSim(**cfg)
    if name == "torax":
        from icwm.sims.torax_sim import ToraxSim
        return ToraxSim(**cfg)
    if name == "toy":
        from icwm.sims.toy import ToySim
        return ToySim(**cfg)
    if name == "komodo":
        from icwm.sims.komodo import KomodoSim
        return KomodoSim(**cfg)
    raise ValueError(f"unknown simulator '{name}'")
