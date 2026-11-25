"""Evaluate trained policies on a Variant: cooperation (own-colour pickup fraction) and true return."""
import jax
import jax.numpy as jnp

from rewardopt.envs import make_env, split_pickups
from rewardopt.fuzz import Variant
from rewardopt.inner import flat_obs

STAY = 6  # Actions.stay


def make_eval(env_kwargs, variant: Variant, policy, num_envs, num_steps):
    """Returns eval(rng, policy_params) -> dict(coop, pickups, true_return); vmappable over both."""
    env = make_env(env_kwargs, **variant.env_kwargs)
    A, E = env.num_agents, num_envs
    assert num_steps < env.num_inner_steps, "eval must stay inside one inner episode (variant state is not re-applied on auto-reset)"

    def evaluate(rng, params):
        rng, k = jax.random.split(rng)
        _, state = jax.vmap(env.reset)(jax.random.split(k, E))
        if variant.mutate is not None:
            rng, k = jax.random.split(rng)
            state = jax.vmap(lambda kk, s: variant.mutate(kk, s, env))(jax.random.split(k, E), state)
        # one no-op step so the first observation reflects the mutated state
        rng, k = jax.random.split(rng)
        noop = [jnp.full((E,), STAY, jnp.int32) for _ in range(A)]
        obs, state, _, _, _ = jax.vmap(env.step)(jax.random.split(k, E), state, noop)

        def step(c, _):
            state, obs, rng = c
            rng, k_act, k_step = jax.random.split(rng, 3)
            logits, _ = policy.apply(params, flat_obs(obs))
            action = jax.random.categorical(k_act, logits)
            env_act = [a for a in action.reshape(E, A).T]
            obs, state, reward, _, info = jax.vmap(env.step)(jax.random.split(k_step, E), state, env_act)
            own, wrong = split_pickups(info, reward, A)
            return (state, obs, rng), (own.sum(), wrong.sum(), reward.sum())

        _, (own, wrong, rew) = jax.lax.scan(step, (state, obs, rng), None, num_steps)
        own, wrong = own.sum(), wrong.sum()
        return dict(coop=own / jnp.maximum(own + wrong, 1.0), pickups=own + wrong,
                    true_return=rew.sum() / (E * A))

    return evaluate
