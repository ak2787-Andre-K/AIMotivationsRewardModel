"""Whole-episode transformer reward model with per-env hot-swappable heads (JAX).

  params = dict(trunk=<transformer>, shared=dict(Q, Qg, gb), heads={env: dict(E, A)})

  * trunk: conv over the per-cell projected map -> causal transformer over the episode -> reward.
  * shared: the projector's queries/gates (as in PolicyHotswapping, queries are shared; only the
    per-feature embedding rows are per-feature).
  * head (one per env): E = embedding rows for that env's observation channels (by name),
    A = embedding rows for that env's actions. Everything env-specific lives here.

A new env gets a head via `hot_swap_head`: rows for names already seen in donor heads start at the
donors' mean (same embedding space because the queries are shared); unseen names are appended with
the library's `add_feature` (zero embedding + gate admission offset), so they initially change
nothing. The head's rows can then be trained alone with the trunk frozen.
"""
import jax
import jax.numpy as jnp
import flax.linen as nn
from flax.linen.initializers import orthogonal

from rewardopt import jaxhotswap as hs
from rewardopt.registry import action_names, channel_names
from rewardopt.seq_reward import Block, posenc


class Trunk(nn.Module):
    proj: int
    conv: int
    d: int
    layers: int
    heads: int
    scale: float
    lookahead: int

    @nn.compact
    def __call__(self, x, a_emb, rew):
        """x (B,T,11,11,proj) head-projected obs, a_emb (B,T,d) head action rows, rew (B,T) own true reward or (B,T,2) own + others' mean."""
        B, T, H, W, _ = x.shape
        x = nn.relu(x).reshape(B * T, H, W, self.proj)
        x = nn.relu(nn.Conv(self.conv, (3, 3), padding="SAME")(x))
        x = jnp.pad(x, ((0, 0), (0, 1), (0, 1), (0, 0)))
        x = x.reshape(B * T, 4, 3, 4, 3, self.conv).mean((2, 4)).reshape(B, T, -1)
        r = jnp.sign(rew) * jnp.log1p(jnp.abs(rew))
        r = r[..., None] if r.ndim == 2 else r                  # (B,T,k): own reward [+ others' mean]
        tok = nn.Dense(self.d)(x) + a_emb + nn.Dense(self.d)(r) + posenc(T, self.d)[None]
        idx = jnp.arange(T)
        mask = idx[None, :] <= idx[:, None] + self.lookahead
        for _ in range(self.layers):
            tok = Block(self.d, self.heads)(tok, mask)
        out = nn.Dense(1, kernel_init=orthogonal(0.01))(nn.LayerNorm()(tok))
        return self.scale * jnp.tanh(out.squeeze(-1))


class RewardModel:
    def __init__(self, rc, dims):
        """dims: env -> (n_obs_channels, n_actions)."""
        self.rc, self.dims = rc, dict(dims)
        self.trunk = Trunk(rc.proj, rc.conv, rc.d, rc.layers, rc.heads, rc.scale, rc.lookahead)
        self.specs, self.bufs = {}, {}          # per-env static projector structure

    def init(self, key, envs):
        kt, *ks = jax.random.split(key, 1 + len(envs))
        heads, shared = {}, None
        for k, env in zip(ks, envs):
            C, na = self.dims[env]
            spec, p, buf = hs.init_input(k, channel_names(env, C), self.rc.proj, self.rc.emb, symlog=True)
            self.specs[env], self.bufs[env] = spec, buf
            shared = shared or dict(Q=p["Q"], Qg=p["Qg"], gb=p["gb"])
            heads[env] = dict(E=p["E"], A=jax.random.normal(jax.random.fold_in(k, 1), (na, self.rc.d)) * 0.3)
        trunk = self.trunk.init(kt, jnp.zeros((1, 8, 11, 11, self.rc.proj)), jnp.zeros((1, 8, self.rc.d)),
                                 jnp.zeros((1, 8, 2)) if self.rc.team_input else jnp.zeros((1, 8)))
        return dict(trunk=trunk, shared=shared, heads=heads)

    def _seq(self, spec, buf, rp, obs, act, rew):
        """rp = dict(trunk, shared, head). obs (B,T,11,11,C), act (B,T), rew (B,T) -> (B,T)."""
        x = hs.encode(spec, dict(rp["shared"], E=rp["head"]["E"]), buf, obs)
        return self.trunk.apply(rp["trunk"], x, rp["head"]["A"][act], rew)

    def chunked(self, spec, buf, rp, obs, act, rew, chunk, remat=False):
        B = obs.shape[0]
        assert B % chunk == 0
        sp = lambda x: x.reshape((B // chunk, chunk) + x.shape[1:])
        f = lambda a: self._seq(spec, buf, rp, *a)
        f = jax.checkpoint(f) if remat else f                  # recompute activations in the backward pass
        out = jax.lax.map(f, (sp(obs), sp(act), sp(rew)))
        return out.reshape(B, -1)

    def hot_swap_head(self, env, shared, donor_heads):
        """Pure: returns (head, spec, buf) for a new env built from donor heads (dict env -> head)."""
        C, na = self.dims[env]
        names, donors = channel_names(env, C), list(donor_heads)
        have = lambda n: [e for e in donors if n in self.specs[e].features]
        known = [n for n in names if have(n)]
        assert known, "no channel name shared with any donor env"
        row = lambda n: jnp.mean(jnp.stack([donor_heads[e]["E"][self.specs[e].features.index(n)] for e in have(n)]), 0)
        spec, p, buf = hs.init_input(jax.random.PRNGKey(0), known, self.rc.proj, self.rc.emb, symlog=True)
        p = dict(shared, E=jnp.stack([row(n) for n in known]))
        for n in names:
            if n not in known:
                spec, p, buf, _ = hs.add_feature(spec, p, buf, n)      # zero row + gate admission offset
        spec = hs.set_active_features(spec, names)                    # incoming columns follow env order
        a_names = {e: action_names(e) for e in donors}
        def a_row(n):
            rows = [donor_heads[e]["A"][a_names[e].index(n)] for e in donors if n in a_names[e]]
            return jnp.mean(jnp.stack(rows), 0) if rows else jnp.zeros(self.rc.d)
        A = jnp.stack([a_row(n) for n in action_names(env)])
        return dict(E=p["E"], A=A), spec, buf
