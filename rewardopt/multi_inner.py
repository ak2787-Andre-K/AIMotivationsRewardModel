"""Env-agnostic inner PPO (parameter-shared MLP policy) with a whole-episode transformer reward.

Rollout length == episode length, so each rollout is exactly one episode from reset to done.
The reward model reads the finished episode (causal, per agent, local obs only) and its output
is added to the env's true reward before GAE. Returns per-update metrics only (vmap-safe).
"""
from typing import NamedTuple

import jax
import jax.numpy as jnp
import optax
from flax.training.train_state import TrainState

from rewardopt.multi_config import PPOConfig
from rewardopt.seq_reward import apply_chunked


class Transition(NamedTuple):
    done: jnp.ndarray
    action: jnp.ndarray
    value: jnp.ndarray
    log_prob: jnp.ndarray
    obs: jnp.ndarray        # (B,H,W,C) float16, raw env observation
    true_r: jnp.ndarray


def prep(obs):
    """(N,H,W,C) raw obs -> (N, H*W*C) float32, log-compressed (some envs have count channels)."""
    return jnp.log1p(obs.reshape(obs.shape[0], -1).astype(jnp.float32))


def make_train(cfg: PPOConfig, env, policy, rmodel, T: int, E: int, statics=()):
    A = env.num_agents
    B = E * A
    num_updates = max(1, cfg.total_timesteps // (T * E))
    assert (B * T) % cfg.num_minibatches == 0
    mb_size = B * T // cfg.num_minibatches

    def lr_schedule(count):
        return cfg.lr * (1.0 - (count // (cfg.num_minibatches * cfg.update_epochs)) / num_updates)

    def train(rng, rparams, reward_on):
        rng, k = jax.random.split(rng)
        obs, env_state = jax.vmap(env.reset)(jax.random.split(k, E))
        obs = obs.reshape((B,) + obs.shape[2:])
        rng, k = jax.random.split(rng)
        params = policy.init(k, prep(obs[:1]))
        tx = optax.chain(optax.clip_by_global_norm(cfg.max_grad_norm),
                         optax.adam(lr_schedule if cfg.anneal_lr else cfg.lr, eps=1e-5))
        ts = TrainState.create(apply_fn=policy.apply, params=params, tx=tx)

        def update_step(carry, _):
            ts, env_state, obs, rng = carry

            def env_step(c, _):
                env_state, obs, rng = c
                rng, k_act, k_step = jax.random.split(rng, 3)
                logits, value = ts.apply_fn(ts.params, prep(obs))
                action = jax.random.categorical(k_act, logits)
                logp = jnp.take_along_axis(jax.nn.log_softmax(logits), action[:, None], -1).squeeze(-1)
                env_act = [a for a in action.reshape(E, A).T]
                obs2, env_state, reward, done, _ = jax.vmap(env.step)(
                    jax.random.split(k_step, E), env_state, env_act)
                tr = Transition(jnp.repeat(done["__all__"], A).astype(jnp.float32), action, value, logp,
                                obs.astype(jnp.float16), reward.reshape(B).astype(jnp.float32))
                return (env_state, obs2.reshape((B,) + obs2.shape[2:]), rng), tr

            (env_state, obs, rng), traj = jax.lax.scan(env_step, (env_state, obs, rng), None, T)

            # whole-episode reward: per agent, sequence over the T steps of this episode
            seq = lambda x: jnp.swapaxes(x, 0, 1)
            learned = apply_chunked(rmodel, rparams, seq(traj.obs), seq(traj.action), seq(traj.true_r), E, statics).T
            reward = cfg.true_weight * traj.true_r + reward_on * learned

            _, last_val = ts.apply_fn(ts.params, prep(obs))

            def gae_step(c, x):
                gae, next_val = c
                done, value, r = x
                delta = r + cfg.gamma * next_val * (1 - done) - value
                gae = delta + cfg.gamma * cfg.gae_lambda * (1 - done) * gae
                return (gae, value), gae

            _, adv = jax.lax.scan(gae_step, (jnp.zeros_like(last_val), last_val),
                                  (traj.done, traj.value, reward), reverse=True)
            targets = adv + traj.value

            def epoch(c, _):
                ts, rng = c
                rng, k = jax.random.split(rng)
                perm = jax.random.permutation(k, B * T)
                batch = (traj.obs, traj.action, traj.log_prob, traj.value, adv, targets)
                batch = jax.tree.map(lambda x: x.reshape((B * T,) + x.shape[2:])[perm], batch)
                mbs = jax.tree.map(lambda x: x.reshape((cfg.num_minibatches, mb_size) + x.shape[1:]), batch)

                def minibatch(ts, mb):
                    o, act, logp_old, val_old, adv_m, tgt = mb

                    def loss_fn(p):
                        logits, value = ts.apply_fn(p, prep(o))
                        lp = jax.nn.log_softmax(logits)
                        logp = jnp.take_along_axis(lp, act[:, None], -1).squeeze(-1)
                        v_clip = val_old + (value - val_old).clip(-cfg.clip_eps, cfg.clip_eps)
                        v_loss = 0.5 * jnp.maximum((value - tgt) ** 2, (v_clip - tgt) ** 2).mean()
                        ratio = jnp.exp(logp - logp_old)
                        a = (adv_m - adv_m.mean()) / (adv_m.std() + 1e-8)
                        pg = -jnp.minimum(ratio * a, jnp.clip(ratio, 1 - cfg.clip_eps, 1 + cfg.clip_eps) * a).mean()
                        ent = -(jnp.exp(lp) * lp).sum(-1).mean()
                        return pg + cfg.vf_coef * v_loss - cfg.ent_coef * ent

                    g = jax.grad(loss_fn)(ts.params)
                    return ts.apply_gradients(grads=g), None

                ts, _ = jax.lax.scan(minibatch, ts, mbs)
                return (ts, rng), None

            (ts, rng), _ = jax.lax.scan(epoch, (ts, rng), None, cfg.update_epochs)
            metrics = dict(welfare=traj.true_r.mean(), learned=learned.mean())
            return (ts, env_state, obs, rng), metrics

        _, metrics = jax.lax.scan(update_step, (ts, env_state, obs, rng), None, num_updates)
        return metrics

    return train, num_updates
