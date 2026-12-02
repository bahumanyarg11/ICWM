"""Loading shards, splits, normalisation statistics and training-window sampling."""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np
import torch

from icwm.data.generate import KINDS, SPLITS
from icwm.utils.io import read_json


@dataclass
class Split:
    """One split.  ``br_row`` indexes the rows of ``obs``/``act`` in this split."""
    name: str
    traj_id: np.ndarray
    attempt: np.ndarray
    obs: np.ndarray      # [N, T+1, D]
    act: np.ndarray      # [N, T, A]
    br_row: np.ndarray   # [M]
    br_t0: np.ndarray
    br_kind: np.ndarray
    br_dist: np.ndarray
    br_dim: np.ndarray
    br_mag: np.ndarray
    br_act: np.ndarray   # [M, H, A]
    br_obs: np.ndarray   # [M, H, D]

    def __len__(self) -> int:
        return len(self.traj_id)

    def subset(self, n: int) -> "Split":
        """First ``n`` trajectories (by trajectory id) and their branches."""
        if n >= len(self):
            return self
        keep = self.br_row < n
        return Split(self.name, self.traj_id[:n], self.attempt[:n], self.obs[:n], self.act[:n],
                     self.br_row[keep], self.br_t0[keep], self.br_kind[keep], self.br_dist[keep],
                     self.br_dim[keep], self.br_mag[keep], self.br_act[keep], self.br_obs[keep])


@dataclass
class Dataset:
    meta: dict
    splits: dict[str, Split]

    @property
    def obs_dim(self) -> int:
        return len(self.meta["sim"]["obs_spec"]["names"])

    @property
    def act_dim(self) -> int:
        return len(self.meta["sim"]["act_names"])


def load_dataset(path: str | Path, splits: list[str] | None = None, expect_shards: int | None = None) -> Dataset:
    path = Path(path)
    meta = read_json(path / "meta.json")
    files = sorted(path.glob("shard_*.npz"))
    if not files:
        raise FileNotFoundError(f"no shards in {path}")
    if expect_shards is not None and len(files) != expect_shards:
        raise RuntimeError(f"{path}: found {len(files)} shards, expected {expect_shards} (data generation incomplete)")
    keys = ["traj_id", "split", "attempt", "obs", "act", "br_traj", "br_t0", "br_kind", "br_dist", "br_dim",
            "br_mag", "br_act", "br_obs"]
    parts: dict[str, list] = {k: [] for k in keys}
    for f in files:
        with np.load(f) as z:
            for k in keys:
                parts[k].append(z[k])
    a = {k: np.concatenate(v) for k, v in parts.items()}
    order = np.argsort(a["traj_id"], kind="stable")
    for k in ("traj_id", "split", "attempt", "obs", "act"):
        a[k] = a[k][order]
    if len(np.unique(a["traj_id"])) != len(a["traj_id"]):
        raise RuntimeError("duplicate trajectory ids across shards")
    out = {}
    for si, name in enumerate(SPLITS):
        if splits is not None and name not in splits:
            continue
        rows = np.nonzero(a["split"] == si)[0]
        ids = a["traj_id"][rows]
        bsel = np.nonzero(np.isin(a["br_traj"], ids))[0]
        # stable, deterministic branch order: by (trajectory, branch step, kind, original order)
        bsel = bsel[np.lexsort((bsel, a["br_kind"][bsel], a["br_t0"][bsel], a["br_traj"][bsel]))]
        row_of = np.searchsorted(ids, a["br_traj"][bsel])
        out[name] = Split(name, ids, a["attempt"][rows], a["obs"][rows], a["act"][rows], row_of,
                          a["br_t0"][bsel], a["br_kind"][bsel], a["br_dist"][bsel], a["br_dim"][bsel],
                          a["br_mag"][bsel], a["br_act"][bsel], a["br_obs"][bsel])
    return Dataset(meta, out)


def load_for(cfg: dict, splits: list[str] | None = None) -> Dataset:
    """Load the dataset of an experiment config, refusing incomplete or mismatching data."""
    from icwm.data.generate import check_dataset_config, dataset_dir, n_shards
    check_dataset_config(cfg)
    return load_dataset(dataset_dir(cfg), splits, expect_shards=n_shards(cfg["data"]))


@dataclass
class Normalizer:
    """Affine maps fitted on the *training split only* (base trajectories)."""
    obs_mean: np.ndarray
    obs_std: np.ndarray
    delta_std: np.ndarray   # std of one-step differences of normalised observations
    act_mid: np.ndarray
    act_half: np.ndarray

    @staticmethod
    def fit(train: Split, meta: dict, profile_std_floor: float = 0.0) -> "Normalizer":
        """``profile_std_floor`` > 0 floors the scale of every cell of a radial profile at that fraction of
        the profile's RMS scale.  A cell pinned by a boundary condition (the pedestal-top temperature in
        TORAX) has almost no spread, so dividing by its own standard deviation turns a rare, small
        excursion into tens of 'standard deviations' that dominate every squared-error metric."""
        obs = train.obs.reshape(-1, train.obs.shape[-1])
        mean, std = obs.mean(0), obs.std(0)
        std = np.maximum(std, 1e-8 * np.maximum(1.0, np.abs(mean)))
        if profile_std_floor > 0:
            for a, b in meta["sim"]["obs_spec"].get("profiles", {}).values():
                std[a:b] = np.maximum(std[a:b], profile_std_floor * np.sqrt(np.mean(std[a:b] ** 2)))
        d = np.diff(train.obs, axis=1) / std
        dstd = np.maximum(d.reshape(-1, d.shape[-1]).std(0), 1e-6)
        lo, hi = np.array(meta["sim"]["act_low"]), np.array(meta["sim"]["act_high"])
        return Normalizer(mean, std, dstd, 0.5 * (lo + hi), 0.5 * (hi - lo))

    def n_obs(self, x):
        return (x - _like(self.obs_mean, x)) / _like(self.obs_std, x)

    def d_obs(self, x):
        return x * _like(self.obs_std, x) + _like(self.obs_mean, x)

    def n_act(self, a):
        return (a - _like(self.act_mid, a)) / _like(self.act_half, a)

    def d_act(self, a):
        return a * _like(self.act_half, a) + _like(self.act_mid, a)

    def state_dict(self) -> dict:
        return {k: np.asarray(getattr(self, k), dtype=np.float64).tolist()
                for k in ("obs_mean", "obs_std", "delta_std", "act_mid", "act_half")}

    @staticmethod
    def from_state_dict(d: dict) -> "Normalizer":
        return Normalizer(**{k: np.array(v, dtype=np.float64) for k, v in d.items()})


def _like(v: np.ndarray, x):
    if isinstance(x, torch.Tensor):
        return torch.as_tensor(v, dtype=x.dtype, device=x.device)
    return v


def branch_sequences(split: Split, prefix: int) -> tuple[np.ndarray, np.ndarray]:
    """Stitch each branch to ``prefix`` steps of its own history: ``obs[M, prefix+1+H, D]``, ``act[M, prefix+H, A]``.

    Element ``prefix`` of the observation sequence is the state at the branch step ``t0``.
    """
    M, H = split.br_act.shape[:2]
    if M == 0:
        return (np.zeros((0, prefix + 1 + H, split.obs.shape[-1])), np.zeros((0, prefix + H, split.act.shape[-1])))
    if np.any(split.br_t0 < prefix):
        raise ValueError(f"branch step earlier than the requested prefix {prefix}; raise data.branch.min_t")
    t_idx = split.br_t0[:, None] + np.arange(-prefix, 1)[None]              # [M, prefix+1]
    hist_obs = split.obs[split.br_row[:, None], t_idx]
    hist_act = split.act[split.br_row[:, None], t_idx[:, :-1]]
    return np.concatenate([hist_obs, split.br_obs], 1), np.concatenate([hist_act, split.br_act], 1)


def factual_sequences(split: Split, prefix: int) -> tuple[np.ndarray, np.ndarray]:
    """The factual counterpart of :func:`branch_sequences` (same branch points, original actions)."""
    M, H = split.br_act.shape[:2]
    t_idx = split.br_t0[:, None] + np.arange(-prefix, H + 1)[None]
    return split.obs[split.br_row[:, None], t_idx], split.act[split.br_row[:, None], t_idx[:, :-1]]


class WindowSampler:
    """Uniform sampling of normalised training windows from sequence pools held on the device.

    A pool is a pair ``obs[N, S+1, D]``, ``act[N, S, A]``.  The base trajectories
    are one pool; stitched counterfactual branches (if used for training) are
    another.  Windows are drawn uniformly over all (sequence, start) pairs.
    Sampling at step ``k`` depends only on ``(seed, k)``, so a resumed run sees
    exactly the batches it would have seen without interruption.
    """

    def __init__(self, pools: list[tuple[np.ndarray, np.ndarray]], norm: Normalizer, length: int,
                 device: torch.device, seed: int):
        self.length = length
        self.pools = []
        counts = []
        for obs, act in pools:
            if len(obs) == 0 or act.shape[1] < length:
                continue
            o = torch.as_tensor(norm.n_obs(obs), dtype=torch.float32, device=device)
            a = torch.as_tensor(norm.n_act(act), dtype=torch.float32, device=device)
            self.pools.append((o, a))
            counts.append(len(obs) * (act.shape[1] - length + 1))
        if not self.pools:
            raise ValueError("no training sequences long enough for the requested window length")
        self.cum = np.cumsum(counts)
        self.seed = seed
        self.device = device
        self.n_windows = int(self.cum[-1])

    def sample(self, step: int, batch: int) -> tuple[torch.Tensor, torch.Tensor]:
        g = torch.Generator().manual_seed((self.seed * 1_000_003 + step) % (2**63 - 1))
        flat = torch.randint(0, self.n_windows, (batch,), generator=g).numpy()
        pool_idx = np.searchsorted(self.cum, flat, side="right")
        obs_out, act_out = [], []
        L = self.length
        ar = torch.arange(L + 1, device=self.device)
        for p, (o, a) in enumerate(self.pools):
            sel = flat[pool_idx == p] - (self.cum[p - 1] if p > 0 else 0)
            if len(sel) == 0:
                continue
            n_start = a.shape[1] - L + 1
            i = torch.as_tensor(sel // n_start, device=self.device)
            s = torch.as_tensor(sel % n_start, device=self.device)
            t = s[:, None] + ar[None]
            obs_out.append(o[i[:, None], t])
            act_out.append(a[i[:, None], t[:, :-1]])
        return torch.cat(obs_out), torch.cat(act_out)


__all__ = ["Dataset", "Split", "Normalizer", "WindowSampler", "load_dataset", "branch_sequences",
           "factual_sequences", "KINDS", "SPLITS"]
