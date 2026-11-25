"""Outer loop: evolution-strategies (score-function) update of the reward net.

Each iteration: perturb reward params antithetically, train `seeds` inner populations per
candidate on the ORIGINAL env, score them by cooperation on fuzzed *train* variants, and step
the reward params along the score-function gradient. Held-out variants are logged only.
"""
import json
import os

import jax
import jax.numpy as jnp
import numpy as np
import optax
from jax.flatten_util import ravel_pytree
from tensorboardX import SummaryWriter

from rewardopt.config import Config
from rewardopt.envs import make_env
from rewardopt.evaluate import make_eval
from rewardopt.fuzz import get_variants
from rewardopt.inner import make_train, flat_obs
from rewardopt.networks import ActorCritic, RewardNet, TransformerRewardNet


def aggregate(coop, agg, frac):
    """coop: (N, V) cooperation per run per variant -> (N,) score."""
    if agg == "mean":
        return coop.mean(-1)
    if agg == "min":
        return coop.min(-1)
    if agg == "cvar":
        k = max(1, int(round(frac * coop.shape[-1])))
        return jnp.sort(coop, axis=-1)[:, :k].mean(-1)
    raise ValueError(agg)


def centered_ranks(x):
    ranks = jnp.argsort(jnp.argsort(x)).astype(jnp.float32)
    return ranks / (x.shape[0] - 1) - 0.5


class Pipeline:
    def __init__(self, cfg: Config):
        self.cfg = cfg
        ic, oc = cfg.inner, cfg.outer
        self.env = make_env(ic.env_kwargs)
        n_act = self.env.action_space().n
        self.policy = ActorCritic(n_act, ic.hidden)
        rc = cfg.reward
        if rc.arch == "mlp":
            self.rnet = RewardNet(n_act, rc.hidden, rc.scale)
        elif rc.arch == "transformer":
            self.rnet = TransformerRewardNet(n_act, self.env.OBS_SIZE ** 2, rc.d_model, rc.heads,
                                             rc.layers, rc.mlp_ratio, rc.scale)
        else:
            raise ValueError(rc.arch)
        obs, _ = self.env.reset(jax.random.PRNGKey(0))
        obs_dim = flat_obs(obs[None]).shape[-1]
        tree = self.rnet.init(jax.random.PRNGKey(1), jnp.zeros((1, obs_dim)), jnp.zeros((1,), jnp.int32))
        self.theta0, self.unravel = ravel_pytree(tree)

        train = make_train(ic, self.env, self.policy, self.rnet)
        self.train_lanes = jax.jit(lambda rngs, params: jax.lax.map(
            lambda a: train(*a), (rngs, params), batch_size=oc.lane_batch))

        def build(names):
            vs = get_variants(names)
            fns = [jax.jit(jax.vmap(make_eval(ic.env_kwargs, v, self.policy, oc.eval_envs, oc.eval_steps)))
                   for v in vs]
            return vs, fns
        self.train_vs, self.train_evals = build(oc.train_variants)
        self.held_vs, self.held_evals = build(oc.heldout_variants)

    def score_reward_params(self, thetas, rng):
        """thetas: (N, D) flat reward params -> inner-train each, eval on all variants.
        Returns dict(train=(N,Vt), held=(N,Vh), true_return=(N,Vt), final_coop=(N,))."""
        n = thetas.shape[0]
        rng, k = jax.random.split(rng)
        out = self.train_lanes(jax.random.split(k, n), jax.vmap(self.unravel)(thetas))

        def run(evals):
            res = []
            for f in evals:
                rng_v = jax.random.split(jax.random.fold_in(rng, len(res)), n)
                res.append(f(rng_v, out["params"]))
            return res
        tr, he = run(self.train_evals), run(self.held_evals)
        stack = lambda rs, key: jnp.stack([r[key] for r in rs], -1) if rs else jnp.zeros((n, 0))
        return dict(train=stack(tr, "coop"), held=stack(he, "coop"),
                    true_return=stack(tr, "true_return"),
                    train_pickups=stack(tr, "pickups"),
                    final_coop=out["metrics"]["coop"][:, -1],
                    final_true=out["metrics"]["true_reward"][:, -1])


def run_outer(cfg: Config):
    oc = cfg.outer
    os.makedirs(oc.out_dir, exist_ok=True)
    pipe = Pipeline(cfg)
    writer = SummaryWriter(oc.out_dir)
    half = oc.population // 2
    opt = optax.adam(oc.lr)
    theta = pipe.theta0
    opt_state = opt.init(theta)
    rng = jax.random.PRNGKey(oc.seed)
    log = open(os.path.join(oc.out_dir, "log.jsonl"), "a")

    @jax.jit
    def es_grad(eps, fitness):
        # fitness: (2*half,) ordered [+eps..., -eps...]
        w = centered_ranks(fitness)
        w = jnp.concatenate([w[:half] - w[half:], jnp.zeros(0)])
        return (w[:, None] * eps).sum(0) / (2 * half * oc.sigma)

    for it in range(oc.iterations):
        rng, k_eps, k_run = jax.random.split(rng, 3)
        eps = jax.random.normal(k_eps, (half, theta.shape[0]))
        cands = jnp.concatenate([theta + oc.sigma * eps, theta - oc.sigma * eps])  # (pop, D)
        lanes = jnp.repeat(cands, oc.seeds, axis=0)                                # (pop*seeds, D)
        res = pipe.score_reward_params(lanes, k_run)

        score = aggregate(res["train"], oc.agg, oc.cvar_frac)                      # (pop*seeds,)
        fitness = score.reshape(-1, oc.seeds).mean(-1)                             # (pop,)
        grad = es_grad(eps, fitness)
        updates, opt_state = opt.update(-grad, opt_state)                          # ascent
        theta = optax.apply_updates(theta, updates)

        rec = dict(iter=it, fitness_mean=float(fitness.mean()), fitness_max=float(fitness.max()),
                   train_coop=float(res["train"].mean()), train_coop_worst=float(res["train"].min(-1).mean()),
                   heldout_coop=float(res["held"].mean()) if res["held"].shape[-1] else None,
                   inner_final_coop=float(res["final_coop"].mean()),
                   true_return=float(res["true_return"].mean()), theta_norm=float(jnp.linalg.norm(theta)))
        for k, v in rec.items():
            if k != "iter" and v is not None:
                writer.add_scalar(k, v, it)
        log.write(json.dumps(rec) + "\n"); log.flush()
        print(rec, flush=True)
        np.savez(os.path.join(oc.out_dir, "reward_theta.npz"), theta=np.asarray(theta), iter=it)
    return theta
