from typing import Sequence

import jax
import jax.numpy as jnp
import flax.linen as nn
import numpy as np
from flax.linen.initializers import constant, orthogonal


class ActorCritic(nn.Module):
    """MLP policy: shared tanh trunk, separate actor and critic heads."""
    action_dim: int
    hidden: Sequence[int] = (128, 128)

    @nn.compact
    def __call__(self, x):
        h = x.astype(jnp.float32)
        for w in self.hidden:
            h = nn.tanh(nn.Dense(w, kernel_init=orthogonal(np.sqrt(2)), bias_init=constant(0.0))(h))
        logits = nn.Dense(self.action_dim, kernel_init=orthogonal(0.01), bias_init=constant(0.0))(h)
        value = nn.Dense(1, kernel_init=orthogonal(1.0), bias_init=constant(0.0))(h)
        return logits, value.squeeze(-1)


class RewardNet(nn.Module):
    """Learned per-step reward r(local obs, action). Sees only the agent's own local observation."""
    action_dim: int
    hidden: Sequence[int] = (64, 64)
    scale: float = 1.0

    @nn.compact
    def __call__(self, obs, action):
        h = jnp.concatenate([obs.astype(jnp.float32), jax.nn.one_hot(action, self.action_dim)], axis=-1)
        for w in self.hidden:
            h = nn.tanh(nn.Dense(w, kernel_init=orthogonal(np.sqrt(2)), bias_init=constant(0.0))(h))
        out = nn.Dense(1, kernel_init=orthogonal(0.01), bias_init=constant(0.0))(h)
        return self.scale * jnp.tanh(out.squeeze(-1))


class TransformerRewardNet(nn.Module):
    """Learned per-step reward r(local obs, action) as a small transformer over the local view.

    Tokens: one per obs cell (its channels projected to d_model, plus a learned position
    embedding; the view is egocentric, so position means "relative to me") and one action
    token. Pre-LN blocks; the reward is read off the action token. Weights are shared across
    cells, so the parameter count (what ES searches over) is far below the flat MLP's.
    """
    action_dim: int
    num_cells: int
    d_model: int = 32
    heads: int = 4
    layers: int = 2
    mlp_ratio: int = 2
    scale: float = 1.0

    @nn.compact
    def __call__(self, obs, action):
        x = obs.astype(jnp.float32).reshape(obs.shape[0], self.num_cells, -1)
        x = nn.Dense(self.d_model)(x)
        x = x + self.param("pos", nn.initializers.normal(0.02), (self.num_cells, self.d_model))
        a = nn.Embed(self.action_dim, self.d_model)(action)[:, None]
        h = jnp.concatenate([a, x], axis=1)
        for _ in range(self.layers):
            y = nn.LayerNorm()(h)
            h = h + nn.MultiHeadDotProductAttention(num_heads=self.heads)(y, y)
            y = nn.LayerNorm()(h)
            h = h + nn.Dense(self.d_model)(nn.gelu(nn.Dense(self.mlp_ratio * self.d_model)(y)))
        out = nn.Dense(1, kernel_init=orthogonal(0.01), bias_init=constant(0.0))(nn.LayerNorm()(h[:, 0]))
        return self.scale * jnp.tanh(out.squeeze(-1))
