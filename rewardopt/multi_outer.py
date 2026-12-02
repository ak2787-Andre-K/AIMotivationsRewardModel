"""Outer loop: antithetic evolution strategies (score-function estimator) on a shared transformer
reward model. Inner agents train on the learned reward in every TRAIN env; fitness is the
collective welfare (mean true reward per agent-step) they reach, z-scored per env and aggregated.
Held-out envs are never in the update: theta is only evaluated there (vs a true-reward baseline).
"""
import json
import os
import pickle
import time

import jax
import jax.numpy as jnp
import numpy as np
import optax
import socialjax
from jax.flatten_util import ravel_pytree
from tensorboardX import SummaryWriter

from rewardopt.multi_config import MultiConfig
from rewardopt.multi_inner import make_train, prep
from rewardopt.networks import ActorCritic
from rewardopt.hotswap_reward import NamedSeqRewardModel
from rewardopt.registry import Registry


def make_env(name, spec):
    return socialjax.make(name, num_agents=spec["num_agents"], num_inner_steps=spec["steps"],
                          num_outer_steps=1, cnn=False, shared_rewards=False, jit=True)


def zscore(x, floor=1e-3):
    return (x - x.mean()) / jnp.maximum(x.std(), floor)


def aggregate(z, agg, frac):
    """z: (n_env, P) -> (P,)."""
    if agg == "mean":
        return z.mean(0)
    if agg == "min":
        return z.min(0)
    if agg == "cvar":
        k = max(1, int(round(frac * z.shape[0])))
        return jnp.sort(z, axis=0)[:k].mean(0)
    raise ValueError(agg)


def centered_ranks(x):
    return jnp.argsort(jnp.argsort(x)).astype(jnp.float32) / (x.shape[0] - 1) - 0.5


class MultiPipeline:
    def __init__(self, cfg: MultiConfig):
        self.cfg = cfg
        pc, rc, ec = cfg.ppo, cfg.reward, cfg.es
        specs = {**{n: (sp, True) for n, sp in cfg.train_envs.items()},
                 **{n: (sp, False) for n, sp in cfg.heldout_envs.items()}}
        built = {n: make_env(n, sp) for n, (sp, _) in specs.items()}
        nch = {n: int(e.reset(jax.random.PRNGKey(0))[0].shape[-1]) for n, e in built.items()}
        self.reg = Registry({n: nch[n] for n in cfg.train_envs}, {n: nch[n] for n in cfg.heldout_envs})
        r = self.reg
        self.rmodel = NamedSeqRewardModel(r.n_ch_train, r.n_ch - r.n_ch_train, r.n_act_train, r.n_act - r.n_act_train,
                                          rc.proj, rc.emb, rc.d, rc.layers, rc.heads, rc.conv, rc.scale, rc.lookahead)
        n0 = next(iter(cfg.train_envs))
        tree = self.rmodel.init(jax.random.PRNGKey(1), jnp.zeros((1, 8, 11, 11, nch[n0])), jnp.zeros((1, 8), jnp.int32),
                                jnp.zeros((1, 8)), jnp.asarray(r.chan_idx[n0]), jnp.asarray(r.act_idx[n0]))
        self.theta0, self.unravel = ravel_pytree(tree)
        self.envs = specs
        self.fns, self.updates = {}, {}
        for name, (spec, _) in self.envs.items():
            env = built[name]
            policy = ActorCritic(env.action_space().n, tuple(pc.hidden))
            statics = (jnp.asarray(r.chan_idx[name]), jnp.asarray(r.act_idx[name]))
            train, nu = make_train(pc, env, policy, self.rmodel, spec["steps"], pc.num_envs, statics)
            self.updates[name] = nu
            lane = ec.lane_batch
            self.fns[name] = jax.jit(lambda rngs, th, on, train=train, lane=lane: jax.lax.map(
                lambda a: train(a[0], self.unravel(a[1]), on), (rngs, th), batch_size=lane))

    def welfare(self, name, thetas, rngs, reward_on=1.0):
        """thetas (N,D), rngs (N,) keys -> (N,) welfare: true reward per agent-step, end of training."""
        m = self.fns[name](rngs, thetas, jnp.float32(reward_on))
        k = max(1, int(self.cfg.es.final_frac * self.updates[name]))
        return m["welfare"][:, -k:].mean(-1), m["learned"][:, -k:].mean(-1)


def save_ckpt(path, obj):
    tmp = path + ".tmp"
    with open(tmp, "wb") as f:
        pickle.dump(jax.tree.map(np.asarray, obj), f)
    os.replace(tmp, path)


def run(cfg: MultiConfig):
    ec = cfg.es
    os.makedirs(cfg.out_dir, exist_ok=True)
    if cfg.jax_cache_dir:
        jax.config.update("jax_compilation_cache_dir", cfg.jax_cache_dir)
        jax.config.update("jax_persistent_cache_min_compile_time_secs", 5)
    t_start = time.monotonic()
    pipe = MultiPipeline(cfg)
    D = pipe.theta0.shape[0]
    print(f"registry: {pipe.reg.describe()}", flush=True)
    print(f"reward model params: {D}; train envs {list(cfg.train_envs)}; held-out {list(cfg.heldout_envs)}", flush=True)
    writer = SummaryWriter(cfg.out_dir)
    logf = open(os.path.join(cfg.out_dir, "log.jsonl"), "a")
    ckpt_path = os.path.join(cfg.out_dir, "ckpt.pkl")
    half = ec.population // 2
    opt = optax.adam(ec.lr)

    if os.path.exists(ckpt_path):
        with open(ckpt_path, "rb") as f:
            st = pickle.load(f)
        theta, opt_state, it0, baseline = jnp.asarray(st["theta"]), st["opt_state"], st["it"] + 1, st["baseline"]
        t_start -= float(st.get("elapsed", 0.0))   # the time budget is cumulative across restarts
        print(f"resumed from iteration {st['it']}", flush=True)
    else:
        theta, it0, baseline = pipe.theta0, 0, None
        opt_state = opt.init(theta)

    base_key = jax.random.PRNGKey(cfg.seed)

    def eval_theta(th, n_seeds, tag, reward_on=1.0):
        out = {}
        for name in pipe.envs:
            keys = jax.random.split(jax.random.fold_in(jax.random.PRNGKey(cfg.seed + 777), hash(name) % 10000), n_seeds)
            w, l = pipe.welfare(name, jnp.tile(th[None], (n_seeds, 1)), keys, reward_on)
            out[name] = (float(w.mean()), float(l.mean()))
        return out

    if baseline is None:
        t = time.monotonic()
        b = eval_theta(theta, ec.baseline_seeds, "baseline", reward_on=0.0)
        baseline = {k: v[0] for k, v in b.items()}
        print(f"baseline (true reward only) welfare/step, {time.monotonic()-t:.0f}s: {baseline}", flush=True)

    @jax.jit
    def es_grad(eps, fitness):
        w = centered_ranks(fitness)
        return ((w[:half] - w[half:])[:, None] * eps).sum(0) / (2 * half * ec.sigma)

    for it in range(it0, ec.iterations):
        t_it = time.monotonic()
        k_eps = jax.random.fold_in(base_key, it)
        eps = jax.random.normal(k_eps, (half, D))
        cands = jnp.concatenate([theta + ec.sigma * eps, theta - ec.sigma * eps])      # (P, D)
        lanes = jnp.repeat(cands, ec.seeds, axis=0)                                    # (P*seeds, D)
        zs, raw = [], {}
        for ei, name in enumerate(cfg.train_envs):
            # common random numbers: the same inner seeds for every candidate
            seed_keys = jax.random.split(jax.random.fold_in(k_eps, 1000 + ei), ec.seeds)
            keys = jnp.tile(seed_keys, (ec.population, 1))
            w, l = pipe.welfare(name, lanes, keys)
            w = w.reshape(ec.population, ec.seeds).mean(-1)
            raw[name] = (float(w.mean()), float(w.std()), float(l.mean()))
            zs.append(zscore(w))
        fitness = aggregate(jnp.stack(zs), ec.agg, ec.cvar_frac)
        grad = es_grad(eps, fitness)
        upd, opt_state = opt.update(-grad, opt_state)
        theta = optax.apply_updates(theta, upd)
        if not bool(jnp.isfinite(theta).all()):
            raise FloatingPointError("theta became non-finite")

        rec = dict(iter=it, sec=round(time.monotonic() - t_it, 1), hours=round((time.monotonic() - t_start) / 3600, 2),
                   fitness_max=float(fitness.max()), theta_norm=float(jnp.linalg.norm(theta)),
                   pop_welfare={k: v[0] for k, v in raw.items()}, pop_welfare_std={k: v[1] for k, v in raw.items()},
                   pop_learned={k: v[2] for k, v in raw.items()})
        last = ((time.monotonic() - t_start) / 3600 > ec.max_hours or it == ec.iterations - 1
                or os.path.exists(os.path.join(cfg.out_dir, "STOP")))
        if it % ec.eval_every == 0 or last:
            ev = eval_theta(theta, ec.final_eval_seeds if last else ec.eval_seeds, "theta")
            rec["eval_welfare"] = {k: v[0] for k, v in ev.items()}
            rec["eval_minus_baseline"] = {k: v[0] - baseline[k] for k, v in ev.items()}
            rec["heldout"] = {k: v[0] - baseline[k] for k, v in ev.items() if not pipe.envs[k][1]}
            for k, v in rec["eval_minus_baseline"].items():
                writer.add_scalar(f"eval_minus_baseline/{k}", v, it)
        writer.add_scalar("fitness_max", rec["fitness_max"], it)
        logf.write(json.dumps(rec) + "\n"); logf.flush()
        print(json.dumps(rec), flush=True)
        save_ckpt(ckpt_path, dict(theta=theta, opt_state=opt_state, it=it, baseline=baseline,
                                    elapsed=time.monotonic() - t_start))
        if it % ec.ckpt_every_keep == 0:
            np.savez(os.path.join(cfg.out_dir, f"theta_{it:05d}.npz"), theta=np.asarray(theta))
        if last:
            print("time budget reached; stopping after iteration", it, flush=True)
            break
    np.savez(os.path.join(cfg.out_dir, "theta_final.npz"), theta=np.asarray(theta))
    return theta
