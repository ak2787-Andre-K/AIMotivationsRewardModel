"""Full pipeline: (1) pretrain per-env policies on the TRUE reward, (2) outer ES on a shared-trunk
reward model with per-env heads, post-training the pretrained policies on true + learned reward,
(3) held-out env: hot-swap a new head, evaluate zero-shot and after adapting only that head,
against a true-reward-only baseline and a random-trunk control.
"""
import json
import os
import pickle
import time
import zlib

import jax
import jax.numpy as jnp
import numpy as np
import optax
import socialjax
from jax.flatten_util import ravel_pytree
from tensorboardX import SummaryWriter

from rewardopt.full_config import FullConfig
from rewardopt.full_inner import make_train
from rewardopt.hs_reward import RewardModel
from rewardopt.networks import ActorCritic


def make_env(name, spec):
    return socialjax.make(name, num_agents=spec["num_agents"], num_inner_steps=spec["steps"],
                          num_outer_steps=1, cnn=False, shared_rewards=False, jit=True)


crc = lambda s: zlib.crc32(s.encode()) % 100000          # deterministic across processes (unlike hash())
zscore = lambda x, floor=1e-3: (x - x.mean()) / jnp.maximum(x.std(), floor)
centered_ranks = lambda x: jnp.argsort(jnp.argsort(x)).astype(jnp.float32) / (x.shape[0] - 1) - 0.5


def aggregate(z, agg, frac):
    if agg == "mean":
        return z.mean(0)
    if agg == "min":
        return z.min(0)
    if agg == "cvar":
        return jnp.sort(z, axis=0)[:max(1, int(round(frac * z.shape[0])))].mean(0)
    raise ValueError(agg)


def dump(path, obj):
    tmp = path + ".tmp"
    with open(tmp, "wb") as f:
        pickle.dump(jax.tree.map(np.asarray, obj), f)
    os.replace(tmp, path)


class Full:
    def __init__(self, cfg: FullConfig):
        self.cfg = cfg
        self.out = cfg.out_dir
        os.makedirs(self.out, exist_ok=True)
        self.specs = {**cfg.train_envs, **cfg.heldout_envs}
        self.envs = {n: make_env(n, s) for n, s in self.specs.items()}
        self.dims = {n: (int(e.reset(jax.random.PRNGKey(0))[0].shape[-1]), int(e.action_space().n))
                     for n, e in self.envs.items()}
        self.pol = {n: ActorCritic(self.dims[n][1], tuple(cfg.ppo.hidden)) for n in self.envs}
        self.rm = RewardModel(cfg.reward, self.dims)
        self.params0 = self.rm.init(jax.random.PRNGKey(cfg.seed + 1), list(cfg.train_envs))
        self.theta0, self.unravel = ravel_pytree(self.params0)
        self.pre, self._runners = {}, {}

    T = property(lambda self: None)
    def steps(self, env): return self.specs[env]["steps"]

    # ------------------------------------------------------------------ stage 1: pretraining
    def pretrain(self):
        d = os.path.join(self.out, "pretrained"); os.makedirs(d, exist_ok=True)
        for env in self.envs:
            path = os.path.join(d, f"{env}.pkl")
            if os.path.exists(path):
                continue
            t = time.monotonic()
            train = make_train(self.cfg.ppo, self.cfg.pretrain, self.envs[env], self.pol[env], None,
                               self.steps(env), self.cfg.pretrain.num_envs)
            fn = jax.jit(lambda rng: train(rng, None, jnp.float32(0), None))
            params, m = fn(jax.random.PRNGKey(self.cfg.seed + crc(env)))
            curve = np.asarray(m["welfare"]); k = max(1, len(curve) // 5)
            final, prev = float(curve[-k:].mean()), float(curve[-2 * k:-k].mean())
            dump(path, dict(params=params, curve=curve, final=final, prev=prev))
            print(f"[pretrain] {env}: welfare/step {prev:.4f} -> {final:.4f} over the last 2 fifths "
                  f"({'plateaued' if final - prev < 0.05 * max(abs(final), 1e-3) + 1e-3 else 'STILL IMPROVING'}), "
                  f"{time.monotonic() - t:.0f}s", flush=True)

    def load_pretrained(self):
        for env in self.envs:
            with open(os.path.join(self.out, "pretrained", f"{env}.pkl"), "rb") as f:
                self.pre[env] = jax.tree.map(jnp.asarray, pickle.load(f)["params"])

    # ------------------------------------------------------------------ post-training runners
    def build_full(self, env):
        def f(theta, fixed):
            p = self.unravel(theta)
            return dict(trunk=p["trunk"], shared=p["shared"], head=p["heads"][env])
        return f

    _mon_build = staticmethod(lambda th, fx: dict(trunk=fx["trunk"], shared=fx["shared"], head=fx["head"], buf=fx["buf"]))

    def welfare(self, env, tag, build_rp, thetas, rngs, on=1.0, fixed=None, spec=None, buf=None, override=None):
        """Post-train the pretrained policy of `env` from each lane's reward params; return end welfare."""
        key = (env, tag)
        if key not in self._runners:
            spec, buf = spec or self.rm.specs[env], buf or self.rm.bufs[env]
            E = self.cfg.post.num_envs
            rf = override or (lambda rp, o, a, r: self.rm.chunked(spec, rp.get("buf", buf), rp, o, a, r, E))
            train = make_train(self.cfg.ppo, self.cfg.post, self.envs[env], self.pol[env], rf, self.steps(env), E, self.cfg.reward.team_input)
            lane = self.cfg.es.lane_batch
            def run(rngs, thetas, on, init, fixed):
                f = lambda a: train(a[0], build_rp(a[1], fixed), on, init)[1]
                return jax.lax.map(f, (rngs, thetas), batch_size=lane)
            self._runners[key] = jax.jit(run)
        m = self._runners[key](rngs, thetas, jnp.float32(on), self.pre[env], fixed)
        k = max(1, int(self.cfg.es.final_frac * m["welfare"].shape[-1]))
        return m["welfare"][:, -k:].mean(-1), m["learned"][:, -k:].mean(-1)

    def eval_envs(self, theta, n_seeds, envs, on):
        out = {}
        for env in envs:
            base = jax.random.PRNGKey(self.cfg.seed + 777 + crc(env))
            keys = jnp.stack([jax.random.fold_in(base, i) for i in range(n_seeds)])   # prefix-consistent => paired
            w, _ = self.welfare(env, "full", self.build_full(env), jnp.tile(theta[None], (n_seeds, 1)), keys, on)
            out[env] = np.asarray(w)
        return out

    # ------------------------------------------------------------------ stage 2: outer ES
    def ho_eval(self, theta, n, on):
        """Hot-swap a head for each held-out env from the CURRENT donors; post-train with it (never used for updates)."""
        p, out = self.unravel(theta), {}
        for env in self.cfg.heldout_envs:
            head, spec, buf = self.rm.hot_swap_head(env, p["shared"], p["heads"])
            fixed = dict(trunk=p["trunk"], shared=p["shared"], head=head, buf=buf)
            base = jax.random.PRNGKey(self.cfg.seed + 777 + crc(env))
            keys = jnp.stack([jax.random.fold_in(base, i) for i in range(n)])
            out[env] = np.asarray(self.welfare(env, "monitor", self._mon_build, jnp.zeros((n, 1)), keys, on, fixed, spec, buf)[0])
        return out

    def outer(self):
        cfg, ec = self.cfg, self.cfg.es
        writer = SummaryWriter(self.out)
        logf = open(os.path.join(self.out, "outer_log.jsonl"), "a")
        ckpt = os.path.join(self.out, "outer_ckpt.pkl")
        half, D = ec.population // 2, self.theta0.shape[0]
        opt = optax.adam(ec.lr)
        t0 = time.monotonic()
        if os.path.exists(ckpt):
            st = pickle.load(open(ckpt, "rb"))
            theta, opt_state, it0, baseline = jnp.asarray(st["theta"]), st["opt_state"], st["it"] + 1, st["baseline"]
            t0 -= float(st.get("elapsed", 0.0)); print(f"[outer] resumed from iteration {st['it']}", flush=True)
        else:
            theta, it0, opt_state = self.theta0, 0, opt.init(self.theta0)
            b = self.eval_envs(theta, ec.baseline_seeds, cfg.train_envs, on=0.0)
            baseline = dict(b)
            baseline["__heldout__"] = self.ho_eval(theta, ec.baseline_seeds, 0.0)
            print("[outer] post-training baseline (true reward only, from pretrained policy): "
                  f"{ {k: round(float(v.mean()), 4) for k, v in baseline.items() if k != '__heldout__'} }, "
                  f"held-out: { {k: round(float(v.mean()), 4) for k, v in baseline['__heldout__'].items()} }", flush=True)
        print(f"[outer] reward model params {D}", flush=True)
        base_key = jax.random.PRNGKey(cfg.seed + 5)

        @jax.jit
        def es_grad(eps, fit):
            w = centered_ranks(fit)
            return ((w[:half] - w[half:])[:, None] * eps).sum(0) / (2 * half * ec.sigma)

        for it in range(it0, ec.iterations):
            t_it = time.monotonic()
            k = jax.random.fold_in(base_key, it)
            eps = jax.random.normal(k, (half, D))
            lanes = jnp.repeat(jnp.concatenate([theta + ec.sigma * eps, theta - ec.sigma * eps]), ec.seeds, axis=0)
            zs, raw = [], {}
            for ei, env in enumerate(cfg.train_envs):
                keys = jnp.tile(jax.random.split(jax.random.fold_in(k, 1000 + ei), ec.seeds), (ec.population, 1))   # CRN
                w, l = self.welfare(env, "full", self.build_full(env), lanes, keys)
                w = w.reshape(ec.population, ec.seeds).mean(-1)
                raw[env] = (float(w.mean()), float(w.std()), float(l.mean()))
                zs.append(zscore(w))
            fit = aggregate(jnp.stack(zs), ec.agg, ec.cvar_frac)
            g_all = es_grad(eps, fit)
            g_env = {e: es_grad(eps, z) for e, z in zip(cfg.train_envs, zs)}
            cos = lambda a, b: float(a @ b / (jnp.linalg.norm(a) * jnp.linalg.norm(b) + 1e-12))
            names = list(cfg.train_envs)
            grad_cos = {f"{a}|{b}": round(cos(g_env[a], g_env[b]), 3) for i, a in enumerate(names) for b in names[i + 1:]}
            grad_cos_update = {e: round(cos(g_env[e], g_all), 3) for e in names}
            upd, opt_state = opt.update(-g_all, opt_state)
            theta = optax.apply_updates(theta, upd)
            if not bool(jnp.isfinite(theta).all()):
                raise FloatingPointError("theta became non-finite")
            elapsed_h = (time.monotonic() - t0) / 3600
            last = elapsed_h > ec.max_hours or it == ec.iterations - 1 or os.path.exists(os.path.join(self.out, "STOP"))
            rec = dict(iter=it, sec=round(time.monotonic() - t_it), hours=round(elapsed_h, 2),
                       fitness_max=float(fit.max()), theta_norm=float(jnp.linalg.norm(theta)),
                       pop_welfare={e: v[0] for e, v in raw.items()}, pop_welfare_std={e: v[1] for e, v in raw.items()},
                       pop_learned={e: v[2] for e, v in raw.items()},
                       grad_cos=grad_cos, grad_cos_with_update=grad_cos_update)
            if it % ec.eval_every == 0 or last:
                ev = self.eval_envs(theta, ec.eval_seeds, cfg.train_envs, on=1.0)
                rec["gain_vs_baseline"] = {e: round(float((ev[e] - baseline[e][:ec.eval_seeds]).mean()), 5) for e in ev} \
                    if ec.eval_seeds <= ec.baseline_seeds else {}
                for e, g in rec["gain_vs_baseline"].items():
                    writer.add_scalar(f"gain_vs_baseline/{e}", g, it)
                hev = self.ho_eval(theta, ec.eval_seeds, 1.0)       # zero-shot held-out monitor (not used for selection)
                rec["heldout_zero_shot_gain"] = {e: round(float((hev[e] - baseline["__heldout__"][e][:ec.eval_seeds]).mean()), 5) for e in hev}
                for e, g in rec["heldout_zero_shot_gain"].items():
                    writer.add_scalar(f"heldout_zero_shot_gain/{e}", g, it)
            logf.write(json.dumps(rec) + "\n"); logf.flush(); print("[outer]", json.dumps(rec), flush=True)
            dump(ckpt, dict(theta=theta, opt_state=opt_state, it=it, baseline=baseline,
                            elapsed=time.monotonic() - t0))
            if it % ec.ckpt_every_keep == 0:
                np.savez(os.path.join(self.out, f"theta_{it:05d}.npz"), theta=np.asarray(theta))
            if last:
                print("[outer] stopping after iteration", it, flush=True)
                break
        np.savez(os.path.join(self.out, "theta_final.npz"), theta=np.asarray(theta))
        return theta

    # ------------------------------------------------------------------ stage 3: held-out env
    def _adapt(self, env, tag, head, spec, buf, fixed, key):
        """ES over ONLY the new head's rows (trunk + shared frozen). Returns the adapted head."""
        hc = self.cfg.heldout
        v0, unravel_h = ravel_pytree(head)
        build = lambda th, fx: dict(trunk=fx["trunk"], shared=fx["shared"], head=unravel_h(th))
        half, opt = hc.adapt_population // 2, optax.adam(hc.adapt_lr)
        v, st = v0, opt.init(v0)
        for it in range(hc.adapt_iterations):
            k = jax.random.fold_in(key, it)
            eps = jax.random.normal(k, (half, v.shape[0]))
            cands = jnp.concatenate([v + hc.adapt_sigma * eps, v - hc.adapt_sigma * eps])
            keys = jnp.tile(jax.random.split(jax.random.fold_in(k, 5), 1), (hc.adapt_population, 1))
            w, _ = self.welfare(env, tag, build, cands, keys, 1.0, fixed, spec, buf)
            r = centered_ranks(w)
            g = ((r[:half] - r[half:])[:, None] * eps).sum(0) / (2 * half * hc.adapt_sigma)
            upd, st = opt.update(-g, st); v = optax.apply_updates(v, upd)
            print(f"[heldout/{tag}] adapt it {it}: pop welfare {float(w.mean()):.4f} (max {float(w.max()):.4f})", flush=True)
        return unravel_h(v), build

    def heldout(self):
        cfg, hc = self.cfg, self.cfg.heldout
        path = os.path.join(self.out, "heldout.json")
        theta = jnp.asarray(np.load(os.path.join(self.out, "theta_final.npz"))["theta"])
        trained = self.unravel(theta)
        fixed_t = dict(trunk=trained["trunk"], shared=trained["shared"])
        fixed_r = dict(trunk=self.params0["trunk"], shared=self.params0["shared"])       # random-trunk control
        res = {}
        for env in cfg.heldout_envs:
            keys = jax.random.split(jax.random.PRNGKey(cfg.seed + 999 + crc(env)), hc.seeds)   # paired across arms
            ev = lambda tag, head, spec, buf, fixed, on: np.asarray(self.welfare(
                env, tag, lambda th, fx, hh=head: dict(trunk=fx["trunk"], shared=fx["shared"], head=hh),
                jnp.zeros((hc.seeds, 1)), keys, on, fixed, spec, buf)[0])
            head_t, spec_t, buf_t = self.rm.hot_swap_head(env, trained["shared"], trained["heads"])
            head_r, spec_r, buf_r = self.rm.hot_swap_head(env, self.params0["shared"], self.params0["heads"])
            arms = {"baseline_true_reward_only": ev("base", head_t, spec_t, buf_t, fixed_t, 0.0),
                    "zero_shot_hot_swapped_head": ev("zs", head_t, spec_t, buf_t, fixed_t, 1.0)}
            ha, _ = self._adapt(env, "adapt_t", head_t, spec_t, buf_t, fixed_t, jax.random.PRNGKey(cfg.seed + 31))
            arms["head_adapted_trained_trunk"] = ev("fs", ha, spec_t, buf_t, fixed_t, 1.0)
            hc_, _ = self._adapt(env, "adapt_r", head_r, spec_r, buf_r, fixed_r, jax.random.PRNGKey(cfg.seed + 32))
            arms["head_adapted_random_trunk(control)"] = ev("fr", hc_, spec_r, buf_r, fixed_r, 1.0)
            rows = [json.loads(l) for l in open(os.path.join(self.out, "outer_log.jsonl"))]
            c = float(np.mean(list(rows[-1]["pop_learned"].values())))             # mean learned reward/step on train envs
            arms[f"constant_shaping_control(c={c:+.3f})"] = np.asarray(self.welfare(
                env, "const", lambda th, fx: {}, jnp.zeros((hc.seeds, 1)), keys, 1.0, None, spec_t, buf_t,
                override=lambda rp, o, a, r, c=c: jnp.full(r.shape[:2], c))[0])
            th_x = jax.random.normal(jax.random.PRNGKey(cfg.seed + 55), theta.shape) * (jnp.linalg.norm(theta) / jnp.sqrt(theta.shape[0]))
            px = self.unravel(th_x)
            head_x, spec_x, buf_x = self.rm.hot_swap_head(env, px["shared"], px["heads"])
            arms["random_theta_matched_norm(control)"] = ev("rx", head_x, spec_x, buf_x, dict(trunk=px["trunk"], shared=px["shared"]), 1.0)
            base = arms["baseline_true_reward_only"]
            res[env] = {}
            for name, w in arms.items():
                diff = w - base
                res[env][name] = dict(mean=float(w.mean()), gain_vs_baseline=float(diff.mean()),
                                      gain_sem=float(diff.std(ddof=1) / np.sqrt(len(diff))) if len(diff) > 1 else None,
                                      per_seed=[float(x) for x in w])
            print(f"[heldout] {env}:", json.dumps({k: (round(v['mean'], 4), round(v['gain_vs_baseline'], 4), v['gain_sem'])
                                                    for k, v in res[env].items()}), flush=True)
        json.dump(res, open(path, "w"), indent=1)
        return res
