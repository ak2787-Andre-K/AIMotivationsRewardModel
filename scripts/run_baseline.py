"""Train on the TRUE reward only (reward net zeroed) and evaluate on every variant.

This is the reference point: the reward net's contribution is cooperation gained over it.
Usage: python scripts/run_baseline.py [--config configs/x.yaml] [key=value ...]
"""
import argparse
import sys

import jax
import jax.numpy as jnp

sys.path.insert(0, ".")
from rewardopt.config import load_config
from rewardopt.outer import Pipeline

p = argparse.ArgumentParser()
p.add_argument("--config", default=None)
args, overrides = p.parse_known_args()
cfg = load_config(args.config, overrides)
pipe = Pipeline(cfg)
n = cfg.outer.seeds
res = pipe.score_reward_params(jnp.zeros((n, pipe.theta0.shape[0])), jax.random.PRNGKey(cfg.outer.seed))
for names, key in [(cfg.outer.train_variants, "train"), (cfg.outer.heldout_variants, "held")]:
    for i, name in enumerate(names):
        print(f"{key:5s} {name:18s} coop={float(res[key][:, i].mean()):.3f}")
print(f"inner final coop={float(res['final_coop'].mean()):.3f} true={float(res['final_true'].mean()):.4f}")
