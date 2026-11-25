"""Causal transformer reward model over a whole episode, shared across SocialJax envs.

Per agent, token t = enc(local obs_t) + emb(action_t) + enc(own true reward_t) + pos(t).
Reward for step t attends to tokens <= t + `lookahead`, so it can see the consequence of
a_t (the next local observation) but nothing later. Only the agent's own local view and own
reward are used: no global state, no other agents' actions or rewards.

Envs differ in observation channels (12-22) and action counts (6-9): channels are zero-padded
to CMAX and actions index one shared embedding table, so there is a single set of weights and
an unseen env passes through the same weights (no per-env parameters).
"""
import jax
import jax.numpy as jnp
import flax.linen as nn
import numpy as np
from flax.linen.initializers import orthogonal

CMAX = 22
AMAX = 9


class Block(nn.Module):
    d: int
    heads: int

    @nn.compact
    def __call__(self, x, mask):
        B, T, _ = x.shape
        dh = self.d // self.heads
        h = nn.LayerNorm()(x)
        qkv = nn.Dense(3 * self.d, use_bias=False)(h).reshape(B, T, 3, self.heads, dh)
        q, k, v = qkv[:, :, 0], qkv[:, :, 1], qkv[:, :, 2]
        att = jnp.einsum("bthd,bshd->bhts", q, k) / np.sqrt(dh)
        att = jax.nn.softmax(jnp.where(mask[None, None], att, -1e9), axis=-1)
        o = jnp.einsum("bhts,bshd->bthd", att, v).reshape(B, T, self.d)
        x = x + nn.Dense(self.d)(o)
        h = nn.LayerNorm()(x)
        return x + nn.Dense(self.d)(nn.gelu(nn.Dense(2 * self.d)(h)))


def posenc(T, d):
    pos = jnp.arange(T)[:, None]
    freq = jnp.exp(-jnp.log(1000.0) * (jnp.arange(0, d, 2) / d))[None]
    ang = pos * freq
    return jnp.concatenate([jnp.sin(ang), jnp.cos(ang)], -1)


class SeqRewardModel(nn.Module):
    d: int = 32
    layers: int = 2
    heads: int = 4
    scale: float = 0.3
    lookahead: int = 1

    @nn.compact
    def __call__(self, obs, act, rew):
        """obs (B,T,11,11,C), act (B,T) int, rew (B,T) own true reward -> learned reward (B,T)."""
        B, T, H, W, C = obs.shape
        assert H == 11 and W == 11 and C <= CMAX
        x = jnp.log1p(obs.astype(jnp.float32))
        x = jnp.pad(x, ((0, 0),) * 4 + ((0, CMAX - C),)).reshape(B * T, H, W, CMAX)
        x = nn.relu(nn.Conv(8, (3, 3), padding="SAME")(x))
        x = jnp.pad(x, ((0, 0), (0, 1), (0, 1), (0, 0)))             # 12x12
        x = x.reshape(B * T, 4, 3, 4, 3, 8).mean((2, 4)).reshape(B, T, -1)   # coarse 4x4 map
        r = jnp.sign(rew) * jnp.log1p(jnp.abs(rew))
        tok = (nn.Dense(self.d)(x) + nn.Embed(AMAX, self.d)(act)
               + nn.Dense(self.d)(r[..., None]) + posenc(T, self.d)[None])
        idx = jnp.arange(T)
        mask = idx[None, :] <= idx[:, None] + self.lookahead
        for _ in range(self.layers):
            tok = Block(self.d, self.heads)(tok, mask)
        out = nn.Dense(1, kernel_init=orthogonal(0.01))(nn.LayerNorm()(tok))
        return self.scale * jnp.tanh(out.squeeze(-1))


def apply_chunked(model, params, obs, act, rew, chunk, statics=()):
    """Run the model over B sequences in sequential chunks to bound attention memory."""
    B = obs.shape[0]
    assert B % chunk == 0
    split = lambda x: x.reshape((B // chunk, chunk) + x.shape[1:])
    out = jax.lax.map(lambda a: model.apply(params, *a, *statics), (split(obs), split(act), split(rew)))
    return out.reshape(B, -1)
