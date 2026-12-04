"""World-model architectures and baselines (all in normalised units; see models/base.py)."""
from __future__ import annotations

import math

import numpy as np
import torch
import torch.nn.functional as F
from torch import nn

from icwm.models.base import Net, register


def mlp(sizes: list[int], act=nn.SiLU, last_act: bool = False) -> nn.Sequential:
    layers: list[nn.Module] = []
    for i in range(len(sizes) - 1):
        layers.append(nn.Linear(sizes[i], sizes[i + 1]))
        if i < len(sizes) - 2 or last_act:
            layers.append(act())
    return nn.Sequential(*layers)


def autoregress(step_fn, obs0: torch.Tensor, act_fut: torch.Tensor) -> torch.Tensor:
    """Iterate ``o <- step_fn(o, a_h)`` over the last-but-one axis of ``act_fut``."""
    outs, o = [], obs0
    for h in range(act_fut.shape[-2]):
        o = step_fn(o, act_fut[..., h, :])
        outs.append(o)
    return torch.stack(outs, dim=-2)


# ------------------------------------------------------------------------------------------
# Lower-bound baselines
# ------------------------------------------------------------------------------------------
@register("persistence")
class Persistence(Net):
    """Predicts no change.  Its predicted intervention effect is exactly zero, so its
    relative effect error is 1 by construction: the reference a model must beat."""
    closed_form = True

    def fit(self, obs, act, extra=None):
        return {}

    def rollout(self, obs_ctx, act_ctx, act_fut):
        return obs_ctx[:, -1:].expand(-1, act_fut.shape[1], -1).clone()


@register("linear")
class LinearDMDc(Net):
    """DMD with control: ``o' = o + [o, a, 1] W`` fitted by ridge regression (closed form).

    ``delays > 1`` stacks past observations/actions (time-delay embedding, Hankel DMDc),
    which is the standard linear answer to partial observability.
    """
    closed_form = True

    def __init__(self, obs_dim, act_dim, delta_std=None, ridge: float = 1e-6, delays: int = 1):
        super().__init__(obs_dim, act_dim, delta_std)
        self.ridge, self.delays = ridge, delays
        n_in = delays * obs_dim + delays * act_dim + 1
        self.register_buffer("W", torch.zeros(n_in, obs_dim, dtype=torch.float64))

    def _features(self, obs_hist, act_hist):
        # obs_hist [B, d, D] (oldest first), act_hist [B, d, A] (the last one is the current action)
        B = obs_hist.shape[0]
        return torch.cat([obs_hist.reshape(B, -1), act_hist.reshape(B, -1),
                          torch.ones(B, 1, dtype=obs_hist.dtype, device=obs_hist.device)], -1)

    def fit(self, obs: torch.Tensor, act: torch.Tensor, extra=None) -> dict:
        """obs [N, T+1, D], act [N, T, A] (normalised, any device).

        ``extra`` is a list of further pools ``(obs, act, first)``: transitions ``t >= first`` of each
        are added to the regression.  It carries the counterfactual branches (``train.use_branches``);
        ``first`` skips the stitched history, whose transitions are already in the base pool.
        """
        d = self.delays
        X, Y = [], []
        for o, a, first in [(obs, act, 0)] + list(extra or []):
            o, a = o.double(), a.double()
            for t in range(max(d - 1, int(first)), a.shape[1]):
                X.append(self._features(o[:, t - d + 1:t + 1], a[:, t - d + 1:t + 1]))
                Y.append(o[:, t + 1] - o[:, t])
        X, Y = torch.cat(X), torch.cat(Y)
        G = X.T @ X + self.ridge * len(X) * torch.eye(X.shape[1], dtype=X.dtype, device=X.device)
        self.W.copy_(torch.linalg.solve(G, X.T @ Y))
        return {"train_mse": float(((X @ self.W - Y) ** 2).mean()), "n_fit_rows": len(X)}

    def rollout(self, obs_ctx, act_ctx, act_fut):
        d = self.delays
        if obs_ctx.shape[1] < d:
            raise ValueError("context shorter than the delay embedding")
        oh = obs_ctx[:, -d:].double()
        ah = torch.cat([act_ctx[:, act_ctx.shape[1] - (d - 1):], act_fut[:, :1]], 1).double()  # [B, d, A]
        outs = []
        for h in range(act_fut.shape[1]):
            if h > 0:
                ah = torch.cat([ah[:, 1:], act_fut[:, h:h + 1].double()], 1)
            nxt = oh[:, -1] + self._features(oh, ah) @ self.W
            outs.append(nxt)
            oh = torch.cat([oh[:, 1:], nxt[:, None]], 1)
        return torch.stack(outs, 1).float()


# ------------------------------------------------------------------------------------------
# Probabilistic ensembles (PETS-style)
# ------------------------------------------------------------------------------------------
class BatchedLinear(nn.Module):
    """E independent linear layers evaluated in one call: x[E, B, in] -> [E, B, out]."""

    def __init__(self, E: int, n_in: int, n_out: int):
        super().__init__()
        self.weight = nn.Parameter(torch.empty(E, n_in, n_out))
        self.bias = nn.Parameter(torch.zeros(E, 1, n_out))
        bound = 1.0 / math.sqrt(n_in)
        nn.init.uniform_(self.weight, -bound, bound)

    def forward(self, x):
        return torch.baddbmm(self.bias, x, self.weight)


def gaussian_nll(mean, logvar, target):
    return 0.5 * (((mean - target) ** 2) * torch.exp(-logvar) + logvar)


class _Ensemble(Net):
    is_ensemble = True

    def __init__(self, obs_dim, act_dim, delta_std, ensemble: int, beta_nll: float = 0.5):
        super().__init__(obs_dim, act_dim, delta_std)
        self.E = ensemble
        self.beta_nll = beta_nll
        self.max_logvar = nn.Parameter(torch.full((obs_dim,), 0.5))
        self.min_logvar = nn.Parameter(torch.full((obs_dim,), -10.0))

    def _bound(self, logvar):
        logvar = self.max_logvar - F.softplus(self.max_logvar - logvar)
        return self.min_logvar + F.softplus(logvar - self.min_logvar)

    def _split(self, x):
        """[B, ...] -> [E, B//E, ...]: each member sees its own part of the batch."""
        B = (x.shape[0] // self.E) * self.E
        return x[:B].reshape(self.E, B // self.E, *x.shape[1:])

    def _nll(self, mean, logvar, target):
        mean, logvar, target = mean.float(), logvar.float(), target.float()
        nll_i = gaussian_nll(mean, logvar, target)
        # beta-NLL (Seitzer et al. 2022): plain NLL down-weights the mean error wherever the predicted
        # variance is large, which stalls the fit of the mean; weighting by var^beta (no gradient) fixes it
        nll = (nll_i * torch.exp(self.beta_nll * logvar).detach()).mean() if self.beta_nll > 0 else nll_i.mean()
        reg = 0.01 * (self.max_logvar.sum() - self.min_logvar.sum())
        return nll + reg, {"nll": nll.detach(), "mse": ((mean - target) ** 2).mean().detach()}

    def rollout(self, obs_ctx, act_ctx, act_fut):
        return self.rollout_members(obs_ctx, act_ctx, act_fut).mean(0)


@register("pe_mlp")
class PEMLP(_Ensemble):
    """Probabilistic ensemble of MLPs (Chua et al. 2018).  Each member propagates its own
    mean trajectory; the ensemble prediction is the member average and the member spread
    is the epistemic-uncertainty signal used by the pessimism baselines."""

    def __init__(self, obs_dim, act_dim, delta_std=None, ensemble: int = 5, hidden: int = 256, layers: int = 3,
                 rollout_train: int = 1, beta_nll: float = 0.5):
        super().__init__(obs_dim, act_dim, delta_std, ensemble, beta_nll)
        sizes = [obs_dim + act_dim] + [hidden] * layers
        self.body = nn.ModuleList([BatchedLinear(ensemble, sizes[i], sizes[i + 1]) for i in range(layers)])
        self.head = BatchedLinear(ensemble, hidden, 2 * obs_dim)
        self.rollout_train = rollout_train

    def _step(self, o, a):
        x = torch.cat([o, a], -1)
        for lin in self.body:
            x = F.silu(lin(x))
        mean, logvar = self.head(x).chunk(2, -1)
        return o + self.delta_std * mean, self._bound(logvar)

    def loss(self, obs, act):
        obs, act = self._split(obs), self._split(act)            # [E, b, L+1, D]
        E, b, L = act.shape[:3]
        if self.rollout_train <= 1:                               # one-step, all transitions
            o = obs[:, :, :-1].reshape(E, b * L, -1)
            mean, logvar = self._step(o, act.reshape(E, b * L, -1))
            tgt = obs[:, :, 1:].reshape(E, b * L, -1)
            # NLL in units of the one-step change so slow and fast variables weigh the same
            return self._nll((mean - o) / self.delta_std, logvar, (tgt - o) / self.delta_std)
        o, total, logs = obs[:, :, 0], 0.0, {}
        for h in range(min(self.rollout_train, L)):
            mean, logvar = self._step(o, act[:, :, h])
            l, logs = self._nll((mean - o) / self.delta_std, logvar, (obs[:, :, h + 1] - o) / self.delta_std)
            total, o = total + l, mean
        return total / min(self.rollout_train, L), logs

    def rollout_members(self, obs_ctx, act_ctx, act_fut):
        o = obs_ctx[:, -1].expand(self.E, -1, -1)
        return autoregress(lambda o_, a_: self._step(o_, a_.expand(self.E, -1, -1))[0], o,
                           act_fut[None].expand(self.E, -1, -1, -1))


@register("pe_gru")
class PEGRU(_Ensemble):
    """Probabilistic ensemble of GRUs: a recurrent state summarises the history, so the
    model can track quantities that are not observed."""

    def __init__(self, obs_dim, act_dim, delta_std=None, ensemble: int = 5, hidden: int = 256, beta_nll: float = 0.5):
        super().__init__(obs_dim, act_dim, delta_std, ensemble, beta_nll)
        self.hidden = hidden
        self.embed = BatchedLinear(ensemble, obs_dim + act_dim, hidden)
        self.gi = BatchedLinear(ensemble, hidden, 3 * hidden)
        self.gh = BatchedLinear(ensemble, hidden, 3 * hidden)
        self.head = BatchedLinear(ensemble, hidden, 2 * obs_dim)

    def _cell(self, o, a, h):
        x = F.silu(self.embed(torch.cat([o, a], -1)))
        i_r, i_z, i_n = self.gi(x).chunk(3, -1)
        h_r, h_z, h_n = self.gh(h).chunk(3, -1)
        r, z = torch.sigmoid(i_r + h_r), torch.sigmoid(i_z + h_z)
        h = (1 - z) * torch.tanh(i_n + r * h_n) + z * h
        mean, logvar = self.head(h).chunk(2, -1)
        return o + self.delta_std * mean, self._bound(logvar), h

    def _h0(self, ref):
        return torch.zeros(self.E, ref.shape[1], self.hidden, device=ref.device, dtype=ref.dtype)

    def loss(self, obs, act):
        obs, act = self._split(obs), self._split(act)
        h = self._h0(obs[:, :, 0])
        means, logvars = [], []
        for t in range(act.shape[2]):
            m, lv, h = self._cell(obs[:, :, t], act[:, :, t], h)   # teacher forcing
            means.append(m)
            logvars.append(lv)
        mean, logvar = torch.stack(means, 2), torch.stack(logvars, 2)
        prev, tgt = obs[:, :, :-1], obs[:, :, 1:]
        return self._nll((mean - prev) / self.delta_std, logvar, (tgt - prev) / self.delta_std)

    def rollout_members(self, obs_ctx, act_ctx, act_fut):
        E = self.E
        oc, ac = obs_ctx.expand(E, -1, -1, -1), act_ctx.expand(E, -1, -1, -1)
        h = self._h0(oc[:, :, 0])
        for t in range(act_ctx.shape[1]):                          # warm the state on the true history
            _, _, h = self._cell(oc[:, :, t], ac[:, :, t], h)
        o, outs = oc[:, :, -1], []
        for k in range(act_fut.shape[1]):
            o, _, h = self._cell(o, act_fut[:, k].expand(E, -1, -1), h)
            outs.append(o)
        return torch.stack(outs, 2)


# ------------------------------------------------------------------------------------------
# Deterministic multi-step MLP and deep Koopman (strong simple baselines)
# ------------------------------------------------------------------------------------------
@register("mlp_ms")
class MultiStepMLP(Net):
    """Deterministic residual MLP trained through its own ``rollout_train``-step rollouts
    (the usual remedy for compounding one-step error)."""

    def __init__(self, obs_dim, act_dim, delta_std=None, hidden: int = 256, layers: int = 3, rollout_train: int = 8):
        super().__init__(obs_dim, act_dim, delta_std)
        self.f = mlp([obs_dim + act_dim] + [hidden] * layers + [obs_dim])
        self.rollout_train = rollout_train

    def _step(self, o, a):
        return o + self.delta_std * self.f(torch.cat([o, a], -1))

    def loss(self, obs, act):
        H = min(self.rollout_train, act.shape[1])
        pred = autoregress(self._step, obs[:, 0], act[:, :H])
        # error in units of the one-step change, so slow variables are not ignored
        l = (((pred - obs[:, 1:H + 1]) / self.delta_std) ** 2).mean()
        return l, {"mse": ((pred - obs[:, 1:H + 1]) ** 2).mean().detach()}

    def rollout(self, obs_ctx, act_ctx, act_fut):
        return autoregress(self._step, obs_ctx[:, -1], act_fut)


@register("koopman")
class DeepKoopman(Net):
    """Deep Koopman with control: ``z = enc(o)``, ``z' = z K + a B``, and the observation is
    decoded as a change from the starting point, ``o_h = o_0 + dec(z_h) - dec(z_0)``.

    Decoding the change rather than the state matters here: slow variables move by a small
    fraction of their range per step, far below the reconstruction error of an autoencoder,
    so an absolute decoder cannot even represent "nothing happened".
    """

    def __init__(self, obs_dim, act_dim, delta_std=None, latent: int = 64, hidden: int = 256, layers: int = 2,
                 rollout_train: int = 8):
        super().__init__(obs_dim, act_dim, delta_std)
        self.enc = mlp([obs_dim] + [hidden] * layers + [latent])
        self.dec = mlp([latent] + [hidden] * layers + [obs_dim])
        self.K = nn.Linear(latent, latent, bias=False)
        self.B = nn.Linear(act_dim, latent, bias=False)
        with torch.no_grad():
            self.K.weight.copy_(torch.eye(latent))
        self.rollout_train = rollout_train

    def _latent_rollout(self, z, act):
        zs = []
        for h in range(act.shape[1]):
            z = self.K(z) + self.B(act[:, h])
            zs.append(z)
        return torch.stack(zs, 1)

    def _predict(self, o0, act):
        z0 = self.enc(o0)
        zs = self._latent_rollout(z0, act)
        return o0[:, None] + self.delta_std * (self.dec(zs) - self.dec(z0)[:, None]), zs

    def loss(self, obs, act):
        H = min(self.rollout_train, act.shape[1])
        pred, zs = self._predict(obs[:, 0], act[:, :H])
        err = ((pred - obs[:, 1:H + 1]) / self.delta_std) ** 2
        lin = ((zs - self.enc(obs[:, 1:H + 1])) ** 2).mean()         # latent linearity (Koopman consistency)
        return err.mean() + 0.1 * lin, {"mse": ((pred - obs[:, 1:H + 1]) ** 2).mean().detach(), "lin": lin.detach()}

    def rollout(self, obs_ctx, act_ctx, act_fut):
        # The latent linear dynamics are only trained over `rollout_train` steps; longer rollouts
        # re-encode the prediction at the end of each such window instead of extrapolating in z.
        o, outs = obs_ctx[:, -1], []
        for s in range(0, act_fut.shape[1], self.rollout_train):
            pred = self._predict(o, act_fut[:, s:s + self.rollout_train])[0]
            outs.append(pred)
            o = pred[:, -1]
        return torch.cat(outs, 1)


# ------------------------------------------------------------------------------------------
# Dreamer-style recurrent state-space model
# ------------------------------------------------------------------------------------------
@register("rssm")
class RSSM(Net):
    """Recurrent state-space model (Hafner et al.): deterministic GRU path ``h`` plus a
    stochastic latent ``z``; prior ``p(z|h)``, posterior ``q(z|h, o)``, decoder ``p(o|h, z)``.
    Trained with reconstruction + balanced, free-bits KL (DreamerV2/V3).  ``latent`` is
    ``"gaussian"`` (V1) or ``"categorical"`` (V2/V3: ``classes`` x ``stoch`` one-hots with
    straight-through gradients and 1% uniform mixing).

    Rollouts filter the context with the posterior and then imagine with the prior.  For
    evaluation the latent mode is used (mean / argmax), so predictions are deterministic.
    """

    def __init__(self, obs_dim, act_dim, delta_std=None, deter: int = 256, stoch: int = 32, hidden: int = 256,
                 latent: str = "gaussian", classes: int = 16, kl_scale: float = 1.0, free_bits: float = 1.0,
                 kl_balance: float = 0.8):
        super().__init__(obs_dim, act_dim, delta_std)
        self.deter, self.stoch, self.latent, self.classes = deter, stoch, latent, classes
        self.kl_scale, self.free_bits, self.kl_balance = kl_scale, free_bits, kl_balance
        self.zdim = stoch * classes if latent == "categorical" else stoch
        n_stat = self.zdim if latent == "categorical" else 2 * stoch
        self.enc = mlp([obs_dim, hidden, hidden], last_act=True)
        self.inp = mlp([self.zdim + act_dim, hidden], last_act=True)
        self.gru = nn.GRUCell(hidden, deter)
        self.prior = mlp([deter, hidden, n_stat])
        self.post = mlp([deter + hidden, hidden, n_stat])
        self.dec = mlp([deter + self.zdim, hidden, hidden, obs_dim])

    # -- latent distributions -------------------------------------------------------------
    def _sample(self, stats, sample: bool):
        if self.latent == "categorical":
            logits = stats.float().reshape(*stats.shape[:-1], self.stoch, self.classes)
            probs = 0.99 * logits.softmax(-1) + 0.01 / self.classes
            if sample:
                idx = torch.distributions.Categorical(probs=probs).sample()
            else:
                idx = probs.argmax(-1)
            onehot = F.one_hot(idx, self.classes).to(probs.dtype)
            z = onehot + probs - probs.detach()                    # straight-through
            return z.flatten(-2), probs
        mean, raw = stats.float().chunk(2, -1)
        std = F.softplus(raw) + 0.1
        z = mean + std * torch.randn_like(mean) if sample else mean
        return z, (mean, std)

    def _kl(self, post, prior):
        if self.latent == "categorical":
            return (post * (post.clamp_min(1e-8).log() - prior.clamp_min(1e-8).log())).sum((-1, -2))
        (m1, s1), (m2, s2) = post, prior
        return (torch.log(s2 / s1) + (s1 ** 2 + (m1 - m2) ** 2) / (2 * s2 ** 2) - 0.5).sum(-1)

    @staticmethod
    def _sg(d):
        return d.detach() if isinstance(d, torch.Tensor) else tuple(x.detach() for x in d)

    # -- transitions ----------------------------------------------------------------------
    def _init(self, B, ref):
        return (torch.zeros(B, self.deter, device=ref.device, dtype=ref.dtype),
                torch.zeros(B, self.zdim, device=ref.device, dtype=ref.dtype))

    def _advance(self, h, z, a):
        return self.gru(self.inp(torch.cat([z.to(h.dtype), a], -1)), h)

    def _posterior(self, h, o, sample):
        return self._sample(self.post(torch.cat([h, self.enc(o)], -1)), sample)

    def loss(self, obs, act):
        B, L = act.shape[:2]
        h, z = self._init(B, obs)
        a_prev = torch.zeros_like(act[:, 0])
        recon, kl_dyn, kl_rep = 0.0, 0.0, 0.0
        for t in range(L + 1):
            h = self._advance(h, z, a_prev)
            _, prior = self._sample(self.prior(h), True)
            z, post = self._posterior(h, obs[:, t], True)
            recon = recon + ((self.dec(torch.cat([h, z.to(h.dtype)], -1)).float() - obs[:, t].float()) ** 2).sum(-1).mean()
            if t > 0:  # the t=0 prior has no information; do not train it
                kl_dyn = kl_dyn + self._kl(self._sg(post), prior).clamp_min(self.free_bits).mean()
                kl_rep = kl_rep + self._kl(post, self._sg(prior)).clamp_min(self.free_bits).mean()
            if t < L:
                a_prev = act[:, t]
        recon, kl_dyn, kl_rep = recon / (L + 1), kl_dyn / L, kl_rep / L
        kl = self.kl_balance * kl_dyn + (1 - self.kl_balance) * kl_rep
        return recon + self.kl_scale * kl, {"recon": recon.detach(), "kl": kl_dyn.detach()}

    def rollout(self, obs_ctx, act_ctx, act_fut):
        B, K = obs_ctx.shape[:2]
        h, z = self._init(B, obs_ctx)
        a_prev = torch.zeros_like(act_fut[:, 0])
        for t in range(K):                                         # filter the context
            h = self._advance(h, z, a_prev)
            z, _ = self._posterior(h, obs_ctx[:, t], False)
            if t < K - 1:
                a_prev = act_ctx[:, t]
        outs = []
        for k in range(act_fut.shape[1]):                          # imagine with the prior
            h = self._advance(h, z, act_fut[:, k])
            z, _ = self._sample(self.prior(h), False)
            outs.append(self.dec(torch.cat([h, z.to(h.dtype)], -1)))
        return torch.stack(outs, 1).float()


# ------------------------------------------------------------------------------------------
# Small causal transformer
# ------------------------------------------------------------------------------------------
class _CausalBlock(nn.Module):
    """Pre-norm transformer block with causal self-attention and a key/value cache, so a rollout
    costs one token per step instead of re-encoding the whole window."""

    def __init__(self, width: int, heads: int, dropout: float):
        super().__init__()
        self.heads = heads
        self.ln1, self.ln2 = nn.LayerNorm(width), nn.LayerNorm(width)
        self.qkv = nn.Linear(width, 3 * width)
        self.proj = nn.Linear(width, width)
        self.mlp = nn.Sequential(nn.Linear(width, 4 * width), nn.GELU(), nn.Linear(4 * width, width))
        self.drop = nn.Dropout(dropout)

    def _split(self, x):                                            # [B, L, W] -> [B, heads, L, W/heads]
        B, L, W = x.shape
        return x.view(B, L, self.heads, W // self.heads).transpose(1, 2)

    def forward(self, x, cache=None):
        """Full causal pass when ``cache`` is None; otherwise ``x`` holds only the new tokens and
        ``cache = (k, v)`` the keys/values of all earlier tokens.  Returns ``(y, (k, v))``."""
        q, k, v = (self._split(t) for t in self.qkv(self.ln1(x)).chunk(3, -1))
        if cache is None:
            att = F.scaled_dot_product_attention(q, k, v, is_causal=True)
        else:
            if x.shape[1] != 1:
                raise ValueError("incremental decoding takes one token at a time")
            k, v = torch.cat([cache[0], k], 2), torch.cat([cache[1], v], 2)
            att = F.scaled_dot_product_attention(q, k, v)           # the newest token may see everything
        B, _, L, _ = att.shape
        x = x + self.drop(self.proj(att.transpose(1, 2).reshape(B, L, -1)))
        return x + self.drop(self.mlp(self.ln2(x))), (k, v)


@register("transformer")
class CausalTransformer(Net):
    """GPT-style model over per-step tokens ``[o_t, a_t]`` predicting the change to ``o_{t+1}``.

    ``ctx`` is the longest sequence the model handles; it must not exceed the training window
    (the trainer checks) and should cover context + rollout horizon so that rollouts run on the
    key/value cache.  Longer rollouts fall back to re-encoding a sliding window.
    """

    def __init__(self, obs_dim, act_dim, delta_std=None, width: int = 128, depth: int = 4, heads: int = 4,
                 ctx: int = 32, dropout: float = 0.0):
        super().__init__(obs_dim, act_dim, delta_std)
        self.ctx = ctx
        self.embed = nn.Linear(obs_dim + act_dim, width)
        self.pos = nn.Parameter(torch.zeros(ctx, width))
        nn.init.normal_(self.pos, std=0.02)
        self.blocks = nn.ModuleList([_CausalBlock(width, heads, dropout) for _ in range(depth)])
        self.norm = nn.LayerNorm(width)
        self.head = nn.Linear(width, obs_dim)

    def _forward(self, obs, act, caches=None, pos0: int = 0):
        """Predictions for every given token; with ``caches`` the tokens continue a cached prefix."""
        L = obs.shape[1]
        x = self.embed(torch.cat([obs, act], -1)) + self.pos[pos0:pos0 + L]
        new = []
        for i, blk in enumerate(self.blocks):
            x, c = blk(x, None if caches is None else caches[i])
            new.append(c)
        return obs + self.delta_std * self.head(self.norm(x)), new

    def loss(self, obs, act):
        L = min(act.shape[1], self.ctx)
        pred, _ = self._forward(obs[:, :L], act[:, :L])
        l = (((pred - obs[:, 1:L + 1]) / self.delta_std) ** 2).mean()
        return l, {"mse": ((pred - obs[:, 1:L + 1]) ** 2).mean().detach()}

    def rollout(self, obs_ctx, act_ctx, act_fut):
        K, H = obs_ctx.shape[1], act_fut.shape[1]
        if K > self.ctx:
            obs_ctx, act_ctx, K = obs_ctx[:, -self.ctx:], act_ctx[:, -(self.ctx - 1):], self.ctx
        outs = []
        # prefix: the K-1 context tokens whose actions are known (cached once)
        caches, n = None, 0
        if K > 1:
            _, caches = self._forward(obs_ctx[:, :K - 1], act_ctx)
            n = K - 1
        o = obs_ctx[:, -1]
        obs_hist, act_hist = obs_ctx, act_ctx                      # only needed for the sliding fallback
        for h in range(H):
            a = act_fut[:, h]
            if n < self.ctx:                                        # fast path: one new token on the cache
                nxt, new = self._forward(o[:, None], a[:, None], caches, n)
                caches = new if caches is None else [(k, v) for (k, v) in new]
                nxt, n = nxt[:, 0], n + 1
            else:                                                   # window full: re-encode the last ctx tokens
                act_full = torch.cat([act_hist, act_fut[:, :h + 1]], 1)[:, -self.ctx:]
                nxt = self._forward(obs_hist[:, -self.ctx:], act_full)[0][:, -1]
            outs.append(nxt)
            obs_hist = torch.cat([obs_hist, nxt[:, None]], 1)
            o = nxt
        return torch.stack(outs, 1)


# ------------------------------------------------------------------------------------------
# Neural operators
# ------------------------------------------------------------------------------------------
class SpectralConv1d(nn.Module):
    def __init__(self, width: int, modes: int):
        super().__init__()
        self.modes = modes
        self.weight = nn.Parameter(torch.randn(width, width, modes, dtype=torch.cfloat) / width)

    def forward(self, x):                                           # [B, C, n]
        n = x.shape[-1]
        xf = torch.fft.rfft(x.float(), dim=-1)
        m = min(self.modes, xf.shape[-1])
        out = torch.zeros(x.shape[0], self.weight.shape[1], xf.shape[-1], dtype=torch.cfloat, device=x.device)
        out[..., :m] = torch.einsum("bim,iom->bom", xf[..., :m], self.weight[..., :m])
        return torch.fft.irfft(out, n=n, dim=-1)


class FNOBlock1d(nn.Module):
    def __init__(self, width: int, modes: int):
        super().__init__()
        self.spec = SpectralConv1d(width, modes)
        self.lin = nn.Conv1d(width, width, 1)

    def forward(self, x):
        return x + F.gelu(self.spec(x) + self.lin(x))


class FNO1d(nn.Module):
    """Fourier neural operator on a 1-D grid (Li et al. 2021) with zero padding for
    non-periodic domains.  Input/outputs are ``[B, C, n]``."""

    def __init__(self, c_in: int, c_out: int, width: int, modes: int, depth: int, pad_frac: float = 0.25):
        super().__init__()
        self.lift = nn.Conv1d(c_in + 1, width, 1)
        self.blocks = nn.ModuleList([FNOBlock1d(width, modes) for _ in range(depth)])
        self.proj = nn.Sequential(nn.Conv1d(width, width, 1), nn.GELU(), nn.Conv1d(width, c_out, 1))
        self.pad_frac = pad_frac

    def forward(self, x):
        n = x.shape[-1]
        grid = torch.linspace(0, 1, n, device=x.device, dtype=x.dtype).expand(x.shape[0], 1, n)
        x = self.lift(torch.cat([x, grid], 1))
        pad = max(1, int(round(self.pad_frac * n)))
        x = F.pad(x.float(), (0, pad))
        for blk in self.blocks:
            x = blk(x)
        return self.proj(x[..., :n])


@register("tno")
class TemporalNeuralOperator(Net):
    """Operator from an action *programme* to the state *trajectory*: an FNO along the time axis.

    Input channels at time index h: the action ``a_h`` and the branch-step observation
    (broadcast); output: ``o_{h+1} - o_0`` for every h in one forward pass.  Unlike the
    autoregressive models it is not causal by construction (a spectral convolution mixes
    all times), which the evaluation probes with interventions placed mid-window.
    Horizons longer than the training window are covered by chaining windows.
    """
    amp_ok = False

    def __init__(self, obs_dim, act_dim, delta_std=None, width: int = 64, modes: int = 12, depth: int = 4,
                 window: int = 32):
        super().__init__(obs_dim, act_dim, delta_std)
        self.window = window
        self.fno = FNO1d(act_dim + obs_dim, obs_dim, width, modes, depth)
        self.register_buffer("scale", torch.ones(window, obs_dim))   # per-step growth of |o_h - o_0|

    def set_output_scale(self, obs: torch.Tensor) -> None:
        """Fit the per-lead-time output scale from training sequences ``obs[N, >=window+1, D]``."""
        d = obs[:, 1:self.window + 1] - obs[:, :1]
        self.scale.copy_(d.std(0).clamp_min(1e-4).float())

    def _window(self, o0, act):                                     # act [B, n<=window, A]
        n = act.shape[1]
        x = torch.cat([act, o0[:, None].expand(-1, n, -1)], -1).transpose(1, 2)
        return o0[:, None] + self.scale[:n] * self.fno(x).transpose(1, 2)

    def loss(self, obs, act):
        n = min(self.window, act.shape[1])
        pred = self._window(obs[:, 0], act[:, :n])
        l = (((pred - obs[:, 1:n + 1]) / self.scale[:n]) ** 2).mean()
        return l, {"mse": ((pred - obs[:, 1:n + 1]) ** 2).mean().detach()}

    def rollout(self, obs_ctx, act_ctx, act_fut):
        o, outs = obs_ctx[:, -1], []
        for s in range(0, act_fut.shape[1], self.window):
            pred = self._window(o, act_fut[:, s:s + self.window])
            outs.append(pred)
            o = pred[:, -1]
        return torch.cat(outs, 1)


@register("fno")
class SpatialFNO(Net):
    """Autoregressive Fourier neural operator on the radial grid (profile domains only).

    Profiles are channels on the grid; scalar observations and actions are broadcast as
    constant channels.  The profile update comes from the operator; scalar updates from a
    head on the grid-averaged features.
    """
    amp_ok = False
    needs_obs_spec = True

    def __init__(self, obs_dim, act_dim, delta_std=None, obs_spec: dict | None = None, width: int = 64,
                 modes: int = 12, depth: int = 4, rollout_train: int = 4):
        super().__init__(obs_dim, act_dim, delta_std)
        if not obs_spec or not obs_spec.get("profiles"):
            raise ValueError("the spatial FNO needs a simulator with radial profiles (use 'tno' otherwise)")
        self.n_grid = int(obs_spec["n_grid"])
        prof = sorted(obs_spec["profiles"].values())
        self.register_buffer("prof_idx", torch.tensor([list(range(a, b)) for a, b in prof]))   # [P, n]
        in_prof = set(self.prof_idx.flatten().tolist())
        self.register_buffer("scal_idx", torch.tensor([i for i in range(obs_dim) if i not in in_prof], dtype=torch.long))
        P, S = len(prof), len(self.scal_idx)
        self.P, self.S = P, S
        self.fno = FNO1d(P + S + act_dim, width, width, modes, depth)
        self.prof_head = nn.Conv1d(width, P, 1)
        self.scal_head = mlp([width, width, max(S, 1)])
        self.rollout_train = rollout_train

    def _step(self, o, a):
        B, n = o.shape[0], self.n_grid
        prof = o[:, self.prof_idx]                                  # [B, P, n]
        const = torch.cat([o[:, self.scal_idx], a], -1)[:, :, None].expand(-1, -1, n)
        feat = self.fno(torch.cat([prof, const], 1))
        delta = torch.zeros_like(o)
        delta[:, self.prof_idx.flatten()] = self.prof_head(feat).reshape(B, -1)
        if self.S:
            delta[:, self.scal_idx] = self.scal_head(feat.mean(-1))
        return o + self.delta_std * delta

    def loss(self, obs, act):
        H = min(self.rollout_train, act.shape[1])
        pred = autoregress(self._step, obs[:, 0], act[:, :H])
        l = (((pred - obs[:, 1:H + 1]) / self.delta_std) ** 2).mean()
        return l, {"mse": ((pred - obs[:, 1:H + 1]) ** 2).mean().detach()}

    def rollout(self, obs_ctx, act_ctx, act_fut):
        return autoregress(self._step, obs_ctx[:, -1], act_fut)


def count_parameters(net: nn.Module) -> int:
    return int(np.sum([p.numel() for p in net.parameters() if p.requires_grad]))
