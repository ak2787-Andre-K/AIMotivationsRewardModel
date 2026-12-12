"""Inner PPO that can START from a pretrained policy and be post-trained on true + learned reward.

Same rollout structure as multi_inner (rollout == one full episode; reward model reads the finished
episode), but: policy params can be supplied, phase settings (steps/lr/entropy) are explicit, and
`reward_fn=None` skips the learned reward entirely (used for pretraining on the true reward).
Returns (policy params, per-update metrics); vmap/jit safe.
"""
from typing import NamedTuple

import jax
import jax.numpy as jnp
import optax
from flax.training.train_state import TrainState

from rewardopt.multi_inner import prep


class Transition(NamedTuple):
    done: jnp.ndarray
    action: jnp.ndarray
    value: jnp.ndarray
    log_prob: jnp.ndarray
    obs: jnp.ndarray
    true_r: jnp.ndarray


def make_train(ppo, ph, env, policy, reward_fn, T: int, E: int, team_input: bool = False):
    A = env.num_agents
    B = E * A
    num_updates = max(1, ph.steps // (T * E))
    assert (B * T) % ppo.num_minibatches == 0
    mb_size = B * T // ppo.num_minibatches

    def lr_schedule(count):
        return ph.lr * (1.0 - (count // (ppo.num_minibatches * ppo.update_epochs)) / num_updates)

    def train(rng, rp, reward_on, init_params):
        rng, k = jax.random.split(rng)
        obs, env_state = jax.vmap(env.reset)(jax.random.split(k, E))
        obs = obs.reshape((B,) + obs.shape[2:])
        rng, k = jax.random.split(rng)
        params = init_params if init_params is not None else policy.init(k, prep(obs[:1]))
        tx = optax.chain(optax.clip_by_global_norm(ppo.max_grad_norm),
                         optax.adam(lr_schedule if ph.anneal_lr else ph.lr, eps=1e-5))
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
                obs2, env_state, reward, done, _ = jax.vmap(env.step)(jax.random.split(k_step, E), env_state, env_act)
                tr = Transition(jnp.repeat(done["__all__"], A).astype(jnp.float32), action, value, logp,
                                obs.astype(jnp.float16), reward.reshape(B).astype(jnp.float32))
                return (env_state, obs2.reshape((B,) + obs2.shape[2:]), rng), tr

            (env_state, obs, rng), traj = jax.lax.scan(env_step, (env_state, obs, rng), None, T)
            if reward_fn is None:
                learned = jnp.zeros_like(traj.true_r)
            else:
                seq = lambda x: jnp.swapaxes(x, 0, 1)
                rew_in = seq(traj.true_r)                                    # (B,T) own true reward
                if team_input:                                                # + mean of the OTHER agents' rewards
                    rr = rew_in.reshape(E, A, -1)
                    others = ((rr.sum(1, keepdims=True) - rr) / max(A - 1, 1)).reshape(B, -1)
                    rew_in = jnp.stack([rew_in, others], -1)                  # (B,T,2)
                learned = reward_fn(rp, seq(traj.obs), seq(traj.action), rew_in).T
            reward = ppo.true_weight * traj.true_r + reward_on * learned
            _, last_val = ts.apply_fn(ts.params, prep(obs))

            def gae_step(c, x):
                gae, next_val = c
                done, value, r = x
                delta = r + ppo.gamma * next_val * (1 - done) - value
                gae = delta + ppo.gamma * ppo.gae_lambda * (1 - done) * gae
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
                mbs = jax.tree.map(lambda x: x.reshape((ppo.num_minibatches, mb_size) + x.shape[1:]), batch)

                def minibatch(ts, mb):
                    o, act, logp_old, val_old, adv_m, tgt = mb

                    def loss_fn(p):
                        logits, value = ts.apply_fn(p, prep(o))
                        lp = jax.nn.log_softmax(logits)
                        logp = jnp.take_along_axis(lp, act[:, None], -1).squeeze(-1)
                        v_clip = val_old + (value - val_old).clip(-ppo.clip_eps, ppo.clip_eps)
                        v_loss = 0.5 * jnp.maximum((value - tgt) ** 2, (v_clip - tgt) ** 2).mean()
                        ratio = jnp.exp(logp - logp_old)
                        a = (adv_m - adv_m.mean()) / (adv_m.std() + 1e-8)
                        pg = -jnp.minimum(ratio * a, jnp.clip(ratio, 1 - ppo.clip_eps, 1 + ppo.clip_eps) * a).mean()
                        ent = -(jnp.exp(lp) * lp).sum(-1).mean()
                        return pg + ppo.vf_coef * v_loss - ph.ent_coef * ent

                    return ts.apply_gradients(grads=jax.grad(loss_fn)(ts.params)), None

                ts, _ = jax.lax.scan(minibatch, ts, mbs)
                return (ts, rng), None

            (ts, rng), _ = jax.lax.scan(epoch, (ts, rng), None, ppo.update_epochs)
            return (ts, env_state, obs, rng), dict(welfare=traj.true_r.mean(), learned=learned.mean())

        (ts, _, _, _), metrics = jax.lax.scan(update_step, (ts, env_state, obs, rng), None, num_updates)
        return ts.params, metrics

    return train
