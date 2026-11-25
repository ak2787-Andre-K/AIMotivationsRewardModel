"""Inner loop: parameter-shared PPO with MLP policies, trained on a learned reward.

`make_train` returns a pure function train(rng, reward_params) -> {params, metrics} that is
safe to vmap over reward_params and rng (no host callbacks).
"""
from typing import NamedTuple

import jax
import jax.numpy as jnp
import optax
from flax.training.train_state import TrainState

from rewardopt.config import InnerConfig
from rewardopt.envs import split_pickups


class Transition(NamedTuple):
    done: jnp.ndarray
    action: jnp.ndarray
    value: jnp.ndarray
    reward: jnp.ndarray
    log_prob: jnp.ndarray
    obs: jnp.ndarray
    true_reward: jnp.ndarray
    learned_reward: jnp.ndarray
    own: jnp.ndarray
    wrong: jnp.ndarray


def flat_obs(obs):
    """(E, A, ...) env obs -> (E*A, D) uint8 batch. Parameter sharing: agents join the batch."""
    return obs.reshape(obs.shape[0] * obs.shape[1], -1).astype(jnp.uint8)


def make_train(cfg: InnerConfig, env, policy, reward_net):
    A, E, T = env.num_agents, cfg.num_envs, cfg.num_steps
    B = E * A
    num_updates = cfg.total_timesteps // (T * E)
    minibatch_size = B * T // cfg.num_minibatches
    assert B * T % cfg.num_minibatches == 0

    def lr_schedule(count):
        frac = 1.0 - (count // (cfg.num_minibatches * cfg.update_epochs)) / num_updates
        return cfg.lr * frac

    def train(rng, reward_params):
        rng, k = jax.random.split(rng)
        obs, env_state = jax.vmap(env.reset)(jax.random.split(k, E))
        obs_dim = flat_obs(obs).shape[-1]

        rng, k = jax.random.split(rng)
        params = policy.init(k, jnp.zeros((1, obs_dim)))
        tx = optax.chain(
            optax.clip_by_global_norm(cfg.max_grad_norm),
            optax.adam(lr_schedule if cfg.anneal_lr else cfg.lr, eps=1e-5),
        )
        ts = TrainState.create(apply_fn=policy.apply, params=params, tx=tx)

        def update_step(carry, _):
            ts, env_state, obs, rng = carry

            def env_step(c, _):
                env_state, obs, rng = c
                rng, k_act, k_step = jax.random.split(rng, 3)
                obs_b = flat_obs(obs)
                logits, value = ts.apply_fn(ts.params, obs_b)
                action = jax.random.categorical(k_act, logits)
                log_prob = jnp.take_along_axis(jax.nn.log_softmax(logits), action[:, None], -1).squeeze(-1)

                env_act = [a for a in action.reshape(E, A).T]
                obs2, env_state, reward, done, info = jax.vmap(env.step)(
                    jax.random.split(k_step, E), env_state, env_act)
                true_r = reward.reshape(B)
                learned_r = reward_net.apply(reward_params, obs_b, action)
                own, wrong = split_pickups(info, reward, A)
                tr = Transition(
                    jnp.repeat(done["__all__"], A), action, value,
                    cfg.true_weight * true_r + learned_r, log_prob, obs_b,
                    true_r, learned_r, own, wrong)
                return (env_state, obs2, rng), tr

            (env_state, obs, rng), traj = jax.lax.scan(
                env_step, (env_state, obs, rng), None, T)

            _, last_val = ts.apply_fn(ts.params, flat_obs(obs))

            def gae_step(carry, tr):
                gae, next_val = carry
                delta = tr.reward + cfg.gamma * next_val * (1 - tr.done) - tr.value
                gae = delta + cfg.gamma * cfg.gae_lambda * (1 - tr.done) * gae
                return (gae, tr.value), gae

            _, adv = jax.lax.scan(gae_step, (jnp.zeros_like(last_val), last_val), traj, reverse=True)
            targets = adv + traj.value

            def epoch(carry, _):
                ts, rng = carry
                rng, k = jax.random.split(rng)
                perm = jax.random.permutation(k, B * T)
                batch = (traj.obs, traj.action, traj.log_prob, traj.value, adv, targets)
                batch = jax.tree.map(lambda x: x.reshape((B * T,) + x.shape[2:])[perm], batch)
                mbs = jax.tree.map(
                    lambda x: x.reshape((cfg.num_minibatches, minibatch_size) + x.shape[1:]), batch)

                def minibatch(ts, mb):
                    obs_m, act_m, logp_old, val_old, adv_m, tgt_m = mb

                    def loss_fn(p):
                        logits, value = ts.apply_fn(p, obs_m)
                        logp = jnp.take_along_axis(jax.nn.log_softmax(logits), act_m[:, None], -1).squeeze(-1)
                        v_clip = val_old + (value - val_old).clip(-cfg.clip_eps, cfg.clip_eps)
                        v_loss = 0.5 * jnp.maximum((value - tgt_m) ** 2, (v_clip - tgt_m) ** 2).mean()
                        ratio = jnp.exp(logp - logp_old)
                        a = (adv_m - adv_m.mean()) / (adv_m.std() + 1e-8)
                        pg = -jnp.minimum(ratio * a, jnp.clip(ratio, 1 - cfg.clip_eps, 1 + cfg.clip_eps) * a).mean()
                        probs = jax.nn.softmax(logits)
                        ent = -(probs * jax.nn.log_softmax(logits)).sum(-1).mean()
                        return pg + cfg.vf_coef * v_loss - cfg.ent_coef * ent, ent

                    (loss, ent), g = jax.value_and_grad(loss_fn, has_aux=True)(ts.params)
                    return ts.apply_gradients(grads=g), (loss, ent)

                ts, out = jax.lax.scan(minibatch, ts, mbs)
                return (ts, rng), out

            (ts, rng), (loss, ent) = jax.lax.scan(epoch, (ts, rng), None, cfg.update_epochs)

            own, wrong = traj.own.sum(), traj.wrong.sum()
            metrics = dict(
                true_reward=traj.true_reward.mean(),
                learned_reward=traj.learned_reward.mean(),
                own=own, wrong=wrong,
                coop=own / jnp.maximum(own + wrong, 1.0),
                entropy=ent.mean(), loss=loss.mean())
            return (ts, env_state, obs, rng), metrics

        (ts, _, _, _), metrics = jax.lax.scan(update_step, (ts, env_state, obs, rng), None, num_updates)
        return {"params": ts.params, "metrics": metrics}

    return train
