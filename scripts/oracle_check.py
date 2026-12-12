"""Can ANY reward move welfare in the post-training budget? Post-train each pretrained policy with
total reward = team-mean true reward (oracle, ignores the reward model) vs true-only, paired seeds."""
import sys, json, zlib
sys.path.insert(0, ".")
import jax, jax.numpy as jnp, numpy as np
from rewardopt.full_config import load_full_config
from rewardopt.full_run import Full

cfg = load_full_config("configs/full_ho_harvest.yaml")
F = Full(cfg); F.load_pretrained()
N = 6
res = {}
for steps in (1_000_000, 5_000_000):
    cfg.post.steps = steps
    for env in F.envs:
        A, E = F.envs[env].num_agents, cfg.post.num_envs
        def oracle(rp, o, a, r, A=A, E=E):               # r: (B,T), B = E*A env-major
            m = r.reshape(E, A, -1).mean(1, keepdims=True)
            return (jnp.broadcast_to(m, (E, A, r.shape[-1])).reshape(E * A, -1) - r)   # total = team mean
        base = jax.random.PRNGKey(cfg.seed + 777 + zlib.crc32(env.encode()))
        keys = jnp.stack([jax.random.fold_in(base, i) for i in range(N)])
        z = jnp.zeros((N, 1)); bp = lambda th, fx: {}
        tag = f"oracle{steps}"
        b = np.asarray(F.welfare(env, tag, bp, z, keys, 0.0, spec=object(), buf=object(), override=oracle)[0])
        o = np.asarray(F.welfare(env, tag, bp, z, keys, 1.0, spec=object(), buf=object(), override=oracle)[0])
        d = o - b
        res[f"{env}@{steps}"] = dict(true_only=float(b.mean()), team_mean=float(o.mean()),
                                     gain=float(d.mean()), sem=float(d.std() / np.sqrt(N)))
        print(env, steps, res[f"{env}@{steps}"], flush=True)
json.dump(res, open("runs/full_ho_harvest/oracle_check.json", "w"), indent=1)
