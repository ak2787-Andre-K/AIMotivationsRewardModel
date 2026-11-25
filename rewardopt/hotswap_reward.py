"""Whole-episode transformer reward model with PolicyHotswapping-style named inputs (JAX port).

Port of InputEmbeddingProjector's forward pass (signed gated projection from named-feature
embeddings; PolicyHotswapping/projectors.py) applied per grid cell over observation channels,
and of its append-only registry semantics:
  * rows are keyed by name; a name reused in another env is the SAME row;
  * 'extra' rows (names only in held-out envs) are not parameters: they are zero embeddings,
    so they add no signed weight, and their gate logit is capped at the current maximum
    (the adapter's gate 'admission offset'), so adding them cannot change the projection of
    the existing features;
  * deviation: inputs are symlog/log1p-compressed with fixed scaling, not running statistics.
Actions use the same scheme (embedding rows by action name, extra rows zero).
"""
import jax
import jax.numpy as jnp
import flax.linen as nn
import numpy as np
from flax.linen.initializers import normal, orthogonal, zeros

from rewardopt.seq_reward import Block, posenc


class NamedProjector(nn.Module):
    out_dim: int
    emb_dim: int
    n_train: int       # trainable embedding rows
    n_extra: int       # zero (hot-swapped) rows appended after them
    eps: float = 1.0

    @nn.compact
    def __call__(self, x, idx):
        """x (..., len(idx)) values for channels `idx` (indices into the registry)."""
        E_train = self.param("E", normal(1 / np.sqrt(self.emb_dim)), (self.n_train, self.emb_dim))
        Q = self.param("Q", normal(1 / np.sqrt(self.emb_dim)), (self.out_dim, self.emb_dim))
        Qg = self.param("Qg", zeros, (self.out_dim, self.emb_dim))
        gb = self.param("gb", zeros, (self.out_dim,))
        E = jnp.concatenate([E_train, jnp.zeros((self.n_extra, self.emb_dim))], 0)
        e = E[idx]                                                    # (F, emb)
        glog = Qg @ e.T + gb[:, None]                                 # (out, F) gate logits
        if self.n_extra:
            known = idx < self.n_train
            ref = jnp.where(known[None], glog, -jnp.inf).max(-1, keepdims=True)   # max over known feats
            offset = jnp.minimum(ref - gb[:, None], 0.0)             # cap new gates at current max
            glog = glog + jnp.where(known[None], 0.0, offset)
        g = jax.nn.sigmoid(glog)
        w = jnp.tanh(Q @ e.T) * g
        P = w / (jnp.abs(w).sum(-1, keepdims=True) + self.eps) * g.max(-1, keepdims=True)
        return x @ P.T


class NamedSeqRewardModel(nn.Module):
    n_ch_train: int
    n_ch_extra: int
    n_act_train: int
    n_act_extra: int
    proj: int = 12
    emb: int = 8
    d: int = 16
    layers: int = 1
    heads: int = 2
    conv: int = 8
    scale: float = 0.3
    lookahead: int = 1

    @nn.compact
    def __call__(self, obs, act, rew, chan_idx, act_idx):
        """obs (B,T,11,11,C), act (B,T) env action ids, rew (B,T); chan_idx (C,), act_idx (n_act,)."""
        B, T, H, W, C = obs.shape
        assert H == 11 and W == 11
        x = jnp.log1p(obs.astype(jnp.float32))
        x = NamedProjector(self.proj, self.emb, self.n_ch_train, self.n_ch_extra, name="chan")(x, chan_idx)
        x = nn.relu(x).reshape(B * T, H, W, self.proj)
        x = nn.relu(nn.Conv(self.conv, (3, 3), padding="SAME")(x))
        x = jnp.pad(x, ((0, 0), (0, 1), (0, 1), (0, 0)))
        x = x.reshape(B * T, 4, 3, 4, 3, self.conv).mean((2, 4)).reshape(B, T, -1)
        A_train = self.param("A", normal(0.3), (self.n_act_train, self.d))
        A = jnp.concatenate([A_train, jnp.zeros((self.n_act_extra, self.d))], 0)
        r = jnp.sign(rew) * jnp.log1p(jnp.abs(rew))
        tok = (nn.Dense(self.d)(x) + A[act_idx[act]] + nn.Dense(self.d)(r[..., None]) + posenc(T, self.d)[None])
        idx = jnp.arange(T)
        mask = idx[None, :] <= idx[:, None] + self.lookahead
        for _ in range(self.layers):
            tok = Block(self.d, self.heads)(tok, mask)
        out = nn.Dense(1, kernel_init=orthogonal(0.01))(nn.LayerNorm()(tok))
        return self.scale * jnp.tanh(out.squeeze(-1))
