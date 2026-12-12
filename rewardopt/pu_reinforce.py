"""Per-update REINFORCE outer loop (alternative to ES).

The reward model is treated as a Gaussian policy over rewards: for every agent-step the PPO reward is
    r = true + (mu_theta(episode) + sigma * eps),   eps ~ N(0, 1)
Each PPO update k is one "experiment". Its return is the change in a cooperation metric measured on
the rollout batches K updates apart:
    R_k = M_{k+K} - M_k          (M_k = metric on batch k, collected by the policy BEFORE update k)
and its score-function gradient is the mean over the samples used in update k of
    grad_theta log N(r | mu_theta, sigma) = (eps / sigma) * grad_theta mu_theta.
theta follows  sum_env  mean_streams  A_k * g_k,  with A_k = (R_k - leave-one-out stream mean) / running std.

Rounds: every round restarts the policies from the pretrained checkpoints (fresh seeds) and runs the
same number of PPO updates as evaluation post-training, so theta is trained for exactly the protocol it
is evaluated on. theta is updated after every PPO update (once R_{k} becomes available).
"""
import json
import os
import pickle
import time
from collections import deque

import jax
import jax.numpy as jnp
import numpy as np
import optax
from flax.training.train_state import TrainState
from tensorboardX import SummaryWriter

from rewardopt.multi_inner import prep


# ---------------------------------------------------------------- cooperation metrics
# Each returns (numerator, denominator) for ONE env step; arrays are (E, A); summed over the batch.
# Counters come from the envs' own `info` dicts (the ones SocialJax logs); territory has none, so it
# uses actions. M = sum(num) / sum(den) over the rollout batch.
def _rate(x):
    x = jnp.asarray(x, jnp.float32)
    return (x > 0).sum(), jnp.float32(x.size)


def _coin(info, act, r):
    # own pickups give the picker +1; picking the OTHER colour gives the picker +1 and the owner -2.
    # Summed over both agents: R = own - other  =>  other = own - R;  rate = own / (own + other).
    own = info["eat_own_coins"].sum() / 2.0          # env reports own pickups * num_agents (=2)
    other = jnp.maximum(own - r.sum(), 0.0)
    return own, own + other


COOP = {
    "coin_game": _coin,                                              # own-colour pickups / all pickups
    "mushrooms": lambda i, a, r: _rate(i["eat_blue_mushrooms"]),     # agent-steps eating a blue (prosocial) mushroom
    "gift": lambda i, a, r: _rate(i["give_actions"]),                # agent-steps giving a gift
    # NB: info["waste_cleared"] / ["cleaned_water"] are the river's current dirt level (global state), not agent acts
    "clean_up": lambda i, a, r: _rate(i["clean_action_info"]),       # agent-steps firing the cleaning beam
    "coop_mining": lambda i, a, r: _rate(i["mining_gold"]),          # agent-steps mining gold (needs a partner)
    "pd_arena": lambda i, a, r: _rate(i["eat_coop_tokens_number"]),  # agent-steps collecting a cooperate token
    "territory_open": lambda i, a, r: ((a != 7).sum().astype(jnp.float32), jnp.float32(a.size)),  # not zapping
}
WELFARE = lambda i, a, r: (r.sum(), jnp.float32(r.size))             # fallback: mean true reward


def metric_fn(env, kind):
    if kind == "welfare":
        return WELFARE
    return COOP.get(env, WELFARE)


# ---------------------------------------------------------------- one PPO update, stepwise
def make_stepper(ppo, ph, env, policy, reward_fn, T, E, team_input, coop):
    """reward_fn(theta, obs, act, rew_in) -> mu (B,T). Returns init(rng, params) and step(carry, theta, sigma, on)."""
    A = env.num_agents
    B = E * A
    assert (B * T) % ppo.num_minibatches == 0
    mb_size = B * T // ppo.num_minibatches
    tx = optax.chain(optax.clip_by_global_norm(ppo.max_grad_norm), optax.adam(ph.lr, eps=1e-5))

    def init(rng, params):
        obs, env_state = jax.vmap(env.reset)(jax.random.split(rng, E))
        ts = TrainState.create(apply_fn=policy.apply, params=params, tx=tx)
        return ts, env_state, obs.reshape((B,) + obs.shape[2:]), jax.random.fold_in(rng, 1)

    def step(carry, theta, sigma, on):
        ts, env_state, obs, rng = carry

        def env_step(c, _):
            env_state, obs, rng = c
            rng, k_act, k_step = jax.random.split(rng, 3)
            logits, value = ts.apply_fn(ts.params, prep(obs))
            action = jax.random.categorical(k_act, logits)
            logp = jnp.take_along_axis(jax.nn.log_softmax(logits), action[:, None], -1).squeeze(-1)
            obs2, env_state, reward, done, info = jax.vmap(env.step)(
                jax.random.split(k_step, E), env_state, [a for a in action.reshape(E, A).T])
            num, den = coop(info, action.reshape(E, A), reward)
            out = (jnp.repeat(done["__all__"], A).astype(jnp.float32), action, value, logp,
                   obs.astype(jnp.float16), reward.reshape(B).astype(jnp.float32), num, den)
            return (env_state, obs2.reshape((B,) + obs2.shape[2:]), rng), out

        (env_state, obs, rng), tr = jax.lax.scan(env_step, (env_state, obs, rng), None, T)
        done, action, value, logp_old, tobs, true_r, num, den = tr
        seq = lambda x: jnp.swapaxes(x, 0, 1)
        rew_in = seq(true_r)
        if team_input:
            rr = rew_in.reshape(E, A, -1)
            rew_in = jnp.stack([rew_in, ((rr.sum(1, keepdims=True) - rr) / max(A - 1, 1)).reshape(B, -1)], -1)
        o_s, a_s = seq(tobs), seq(action)
        mu, vjp = jax.vjp(lambda th: reward_fn(th, o_s, a_s, rew_in), theta)       # (B,T)
        rng, k_eps = jax.random.split(rng)
        eps = jax.random.normal(k_eps, mu.shape)
        learned = mu + sigma * eps
        # grad of mean log N(learned | mu, sigma) wrt theta; zero when sigma == 0 (evaluation)
        (g,) = vjp(jnp.where(sigma > 0, eps / jnp.maximum(sigma, 1e-8), 0.0) / eps.size)
        reward = ppo.true_weight * true_r + on * learned.T
        _, last_val = ts.apply_fn(ts.params, prep(obs))

        def gae_step(c, x):
            gae, next_val = c
            d, v, r = x
            delta = r + ppo.gamma * next_val * (1 - d) - v
            gae = delta + ppo.gamma * ppo.gae_lambda * (1 - d) * gae
            return (gae, v), gae

        _, adv = jax.lax.scan(gae_step, (jnp.zeros_like(last_val), last_val), (done, value, reward), reverse=True)
        targets = adv + value

        def epoch(c, _):
            ts, rng = c
            rng, k = jax.random.split(rng)
            perm = jax.random.permutation(k, B * T)
            batch = (tobs, action, logp_old, value, adv, targets)
            batch = jax.tree.map(lambda x: x.reshape((B * T,) + x.shape[2:])[perm], batch)
            mbs = jax.tree.map(lambda x: x.reshape((ppo.num_minibatches, mb_size) + x.shape[1:]), batch)

            def minibatch(ts, mb):
                o, act, lp_old, val_old, adv_m, tgt = mb

                def loss_fn(p):
                    logits, v = ts.apply_fn(p, prep(o))
                    lp = jax.nn.log_softmax(logits)
                    logp = jnp.take_along_axis(lp, act[:, None], -1).squeeze(-1)
                    v_clip = val_old + (v - val_old).clip(-ppo.clip_eps, ppo.clip_eps)
                    v_loss = 0.5 * jnp.maximum((v - tgt) ** 2, (v_clip - tgt) ** 2).mean()
                    ratio = jnp.exp(logp - lp_old)
                    a = (adv_m - adv_m.mean()) / (adv_m.std() + 1e-8)
                    pg = -jnp.minimum(ratio * a, jnp.clip(ratio, 1 - ppo.clip_eps, 1 + ppo.clip_eps) * a).mean()
                    ent = -(jnp.exp(lp) * lp).sum(-1).mean()
                    return pg + ppo.vf_coef * v_loss - ph.ent_coef * ent

                return ts.apply_gradients(grads=jax.grad(loss_fn)(ts.params)), None

            ts, _ = jax.lax.scan(minibatch, ts, mbs)
            return (ts, rng), None

        (ts, rng), _ = jax.lax.scan(epoch, (ts, rng), None, ppo.update_epochs)
        m = dict(coop=num.sum() / jnp.maximum(den.sum(), 1e-8), welfare=true_r.mean(), learned=mu.mean(), g=g)
        return (ts, env_state, obs, rng), m

    return init, step


# ---------------------------------------------------------------- outer loop
class PerUpdateReinforce:
    def __init__(self, F):
        """F: a rewardopt.full_run.Full with pretrained policies loaded."""
        self.F, self.cfg, self.pc = F, F.cfg, F.cfg.pu
        self.envs = list(self.cfg.train_envs)
        E, T = self.cfg.post.num_envs, None
        self.U = {e: max(1, self.cfg.post.steps // (F.steps(e) * E)) for e in self.envs}
        self._fns = {}

    def fns(self, env):
        if env not in self._fns:
            F, cfg = self.F, self.cfg
            E, spec, buf, build = cfg.post.num_envs, F.rm.specs[env], F.rm.bufs[env], F.build_full(env)
            rf = lambda th, o, a, r: F.rm.chunked(spec, buf, build(th, None), o, a, r, E, remat=True)
            init, step = make_stepper(cfg.ppo, cfg.post, F.envs[env], F.pol[env], rf, F.steps(env), E,
                                      cfg.reward.team_input, metric_fn(env, self.pc.metric))
            S = self.pc.streams
            vinit = jax.jit(jax.vmap(init, in_axes=(0, None)))
            vstep = jax.jit(jax.vmap(step, in_axes=(0, None, None, None)))
            self._fns[env] = (vinit, vstep, S)
        return self._fns[env]

    def run_post(self, env, theta, keys, sigma, on):
        """Full post-training (no theta updates) for evaluation; returns per-stream final-fraction means."""
        vinit, vstep, _ = self.fns(env)
        c = vinit(keys, self.F.pre[env])
        hist = []
        for _ in range(self.U[env]):
            c, m = vstep(c, theta, jnp.float32(sigma), jnp.float32(on))
            hist.append({k: np.asarray(m[k]) for k in ("coop", "welfare")})
        k = max(1, int(self.cfg.es.final_frac * len(hist)))
        return {key: np.mean([h[key] for h in hist[-k:]], 0) for key in ("coop", "welfare")}

    def evaluate(self, theta, n):
        out = {}
        for env in self.envs:
            from rewardopt.full_run import crc
            base = jax.random.PRNGKey(self.cfg.seed + 4242 + crc(env))
            keys = jnp.stack([jax.random.fold_in(base, i) for i in range(n)])
            b = self.run_post(env, theta, keys, 0.0, 0.0)
            l = self.run_post(env, theta, keys, 0.0, 1.0)            # mean reward only (no sampling noise)
            out[env] = {f"{k}_gain": round(float((l[k] - b[k]).mean()), 5) for k in ("coop", "welfare")}
            out[env].update({f"{k}_base": round(float(b[k].mean()), 5) for k in ("coop", "welfare")})
        return out

    def train(self):
        F, cfg, pc = self.F, self.cfg, self.pc
        out = F.out
        writer = SummaryWriter(out)
        logf = open(os.path.join(out, "outer_log.jsonl"), "a")
        ckpt = os.path.join(out, "pu_ckpt.pkl")
        opt = optax.adam(pc.lr)
        t0 = time.monotonic()
        if os.path.exists(ckpt):
            st = pickle.load(open(ckpt, "rb"))
            theta, opt_state, r0, run_sd = jnp.asarray(st["theta"]), st["opt_state"], st["round"] + 1, st["run_sd"]
            t0 -= st["elapsed"]; print(f"[pu] resumed after round {st['round']}", flush=True)
        else:
            theta, opt_state, r0, run_sd = F.theta0, opt.init(F.theta0), 0, {e: None for e in self.envs}
        print(f"[pu] reward model params {theta.shape[0]}; metric={pc.metric}; K={pc.K}; sigma={pc.sigma}; "
              f"streams={pc.streams}; updates/round={self.U}", flush=True)
        for rnd in range(r0, pc.rounds):
            t_r = time.monotonic()
            carries, queues, stats = {}, {}, {e: dict(R=[], coop=[], welfare=[], learned=[]) for e in self.envs}
            for ei, env in enumerate(self.envs):
                vinit, _, S = self.fns(env)
                keys = jax.random.split(jax.random.fold_in(jax.random.PRNGKey(cfg.seed + 77), rnd * 100 + ei), S)
                carries[env], queues[env] = vinit(keys, F.pre[env]), deque()
            n_up = max(self.U.values())
            for u in range(n_up):
                grads = []
                for env in self.envs:
                    if u >= self.U[env]:
                        continue
                    _, vstep, S = self.fns(env)
                    carries[env], m = vstep(carries[env], theta, jnp.float32(pc.sigma), jnp.float32(1.0))
                    M = m["coop"]
                    queues[env].append((M, m["g"]))
                    st = stats[env]; st["coop"].append(float(M.mean())); st["welfare"].append(float(m["welfare"].mean()))
                    st["learned"].append(float(m["learned"].mean()))
                    if len(queues[env]) > pc.K:                       # R_k = M_{k+K} - M_k, credited to update k
                        M_k, g_k = queues[env].popleft()
                        R = M - M_k                                   # (S,)
                        base = (R.sum() - R) / max(S - 1, 1) if S > 1 else jnp.zeros_like(R)
                        adv = R - base
                        sd = float(jnp.sqrt((adv ** 2).mean()))
                        run_sd[env] = sd if run_sd[env] is None else 0.99 * run_sd[env] + 0.01 * sd
                        adv = adv / (run_sd[env] + 1e-8)
                        grads.append((adv[:, None] * g_k).mean(0))
                        st["R"].append(float(R.mean()))
                if grads:
                    G = jnp.stack(grads).mean(0)
                    upd, opt_state = opt.update(-G, opt_state)        # ascend
                    theta = optax.apply_updates(theta, upd)
            if not bool(jnp.isfinite(theta).all()):
                raise FloatingPointError("theta became non-finite")
            elapsed = (time.monotonic() - t0) / 3600
            last = elapsed > pc.max_hours or rnd == pc.rounds - 1 or os.path.exists(os.path.join(out, "STOP"))
            rec = dict(round=rnd, sec=round(time.monotonic() - t_r), hours=round(elapsed, 2),
                       theta_norm=float(jnp.linalg.norm(theta)),
                       coop_first={e: round(s["coop"][0], 5) for e, s in stats.items()},
                       coop_last={e: round(s["coop"][-1], 5) for e, s in stats.items()},
                       mean_R={e: float(np.mean(s["R"])) if s["R"] else None for e, s in stats.items()},
                       pop_learned={e: float(np.mean(s["learned"])) for e, s in stats.items()},
                       pop_welfare={e: float(np.mean(s["welfare"])) for e, s in stats.items()})
            if rnd % pc.eval_every == 0 or last:
                rec["eval"] = self.evaluate(theta, pc.eval_seeds)
                for e, v in rec["eval"].items():
                    for k, x in v.items():
                        writer.add_scalar(f"eval/{e}/{k}", x, rnd)
            logf.write(json.dumps(rec) + "\n"); logf.flush(); print("[pu]", json.dumps(rec), flush=True)
            with open(ckpt, "wb") as f:
                pickle.dump(dict(theta=np.asarray(theta), opt_state=jax.device_get(opt_state), round=rnd,
                                 run_sd=run_sd, elapsed=time.monotonic() - t0), f)
            np.savez(os.path.join(out, "theta_final.npz"), theta=np.asarray(theta))
            if last:
                print("[pu] stopping after round", rnd, flush=True)
                break
        return theta
