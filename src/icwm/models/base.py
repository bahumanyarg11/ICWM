"""Model interface, registry and the physical-units wrapper.

All networks work in *normalised* units and share two methods::

    loss(obs[B, L+1, D], act[B, L, A]) -> (scalar loss, dict of logs)
    rollout(obs_ctx[B, K, D], act_ctx[B, K-1, A], act_fut[B, H, A]) -> mean[B, H, D]
        (ensembles return members[E, B, H, D] from ``rollout_members``)

Time alignment: ``obs_ctx[:, -1]`` is the observation at the branch step t0,
``act_ctx[:, k]`` is the action taken between ``obs_ctx[:, k]`` and
``obs_ctx[:, k+1]``, ``act_fut[:, h]`` is applied at step t0+h and
``mean[:, h]`` predicts the observation at step t0+h+1.
"""
from __future__ import annotations

from pathlib import Path
from typing import Callable

import numpy as np
import torch
from torch import nn

from icwm.data.dataset import Normalizer

REGISTRY: dict[str, Callable[..., "Net"]] = {}


def register(name: str):
    def deco(cls):
        REGISTRY[name] = cls
        cls.arch = name
        return cls
    return deco


class Net(nn.Module):
    arch = "net"
    is_ensemble = False
    closed_form = False     # fitted by least squares instead of SGD
    amp_ok = True           # safe under autocast

    def __init__(self, obs_dim: int, act_dim: int, delta_std: np.ndarray | None = None):
        super().__init__()
        self.obs_dim, self.act_dim = obs_dim, act_dim
        ds = torch.ones(obs_dim) if delta_std is None else torch.as_tensor(delta_std, dtype=torch.float32)
        self.register_buffer("delta_std", ds)

    def loss(self, obs: torch.Tensor, act: torch.Tensor) -> tuple[torch.Tensor, dict]:
        raise NotImplementedError

    def rollout(self, obs_ctx: torch.Tensor, act_ctx: torch.Tensor, act_fut: torch.Tensor) -> torch.Tensor:
        raise NotImplementedError

    def rollout_members(self, obs_ctx, act_ctx, act_fut) -> torch.Tensor:
        return self.rollout(obs_ctx, act_ctx, act_fut)[None]

    def n_params(self) -> int:
        return sum(p.numel() for p in self.parameters())


def build_net(mcfg: dict, obs_dim: int, act_dim: int, delta_std: np.ndarray | None, obs_spec: dict | None = None) -> Net:
    import icwm.models.nets  # noqa: F401  (registers architectures)
    kw = {k: v for k, v in mcfg.items() if k not in ("arch", "train")}
    cls = REGISTRY[mcfg["arch"]]
    if getattr(cls, "needs_obs_spec", False):
        kw["obs_spec"] = obs_spec
    return cls(obs_dim, act_dim, delta_std, **kw)


class WorldModel:
    """A trained network plus its normaliser; predicts in physical units."""

    def __init__(self, net: Net, norm: Normalizer, mcfg: dict, context: int, obs_spec: dict | None = None):
        self.net, self.norm, self.mcfg, self.context, self.obs_spec = net, norm, mcfg, context, obs_spec

    @property
    def device(self) -> torch.device:
        try:
            return next(self.net.parameters()).device
        except StopIteration:
            return self.net.delta_std.device

    def to(self, device) -> "WorldModel":
        self.net.to(device)
        return self

    @torch.no_grad()
    def predict_t(self, obs_ctx: torch.Tensor, act_ctx: torch.Tensor, act_fut: torch.Tensor,
                  members: bool = False) -> torch.Tensor:
        """Torch in/out, physical units.  ``obs_ctx[B, K, D]`` (uses the last ``context`` steps)."""
        K = self.context
        obs_ctx, act_ctx = obs_ctx[:, -K:], act_ctx[:, -(K - 1):] if K > 1 else act_ctx[:, :0]
        self.net.eval()
        o, a, f = self.norm.n_obs(obs_ctx.float()), self.norm.n_act(act_ctx.float()), self.norm.n_act(act_fut.float())
        out = self.net.rollout_members(o, a, f) if members else self.net.rollout(o, a, f)
        return self.norm.d_obs(out.double())

    def predict(self, obs_ctx: np.ndarray, act_ctx: np.ndarray, act_fut: np.ndarray, members: bool = False,
                batch: int = 4096) -> np.ndarray:
        dev = self.device
        outs = []
        for s in range(0, len(obs_ctx), batch):
            sl = slice(s, s + batch)
            out = self.predict_t(torch.as_tensor(obs_ctx[sl], device=dev), torch.as_tensor(act_ctx[sl], device=dev),
                                 torch.as_tensor(act_fut[sl], device=dev), members)
            outs.append(out.cpu().numpy())
        return np.concatenate(outs, axis=1 if members else 0)

    def save(self, path: str | Path, **extra) -> None:
        import io

        from icwm.utils.io import atomic_write_bytes
        buf = io.BytesIO()
        torch.save({"net": self.net.state_dict(), "norm": self.norm.state_dict(), "mcfg": self.mcfg,
                    "context": self.context, "obs_spec": self.obs_spec, **extra}, buf)
        atomic_write_bytes(path, buf.getvalue())

    @staticmethod
    def load(path: str | Path, device: str | torch.device = "cpu") -> "WorldModel":
        ck = torch.load(path, map_location="cpu", weights_only=False)
        norm = Normalizer.from_state_dict(ck["norm"])
        net = build_net(ck["mcfg"], len(norm.obs_mean), len(norm.act_mid), norm.delta_std, ck.get("obs_spec"))
        net.load_state_dict(ck["net"])
        return WorldModel(net.to(device), norm, ck["mcfg"], ck["context"], ck.get("obs_spec"))
