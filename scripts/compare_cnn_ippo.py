"""Run SocialJax's own CNN IPPO on Coins (unmodified make_train) and report the same metrics
as rewardopt: cooperation fraction and mean true reward per step.

Usage: python scripts/compare_cnn_ippo.py [hydra overrides, e.g. TOTAL_TIMESTEPS=3e7 NUM_SEEDS=1]
Needs PYTHONPATH to include the SocialJax clone. Defaults to reward=individual.
"""
import os
import sys

os.environ.setdefault("WANDB_MODE", "disabled")
import jax
import numpy as np
import wandb
from hydra import compose, initialize_config_dir
from omegaconf import OmegaConf

import algorithms.IPPO.ippo_cnn_coins as mod

cfg_dir = os.path.join(os.path.dirname(mod.__file__), "config")
overrides = ["reward=individual", "WANDB_MODE=disabled"] + sys.argv[1:]
with initialize_config_dir(config_dir=cfg_dir, version_base=None):
    cfg = compose(config_name="ippo_cnn_coins", overrides=overrides)
cfg = OmegaConf.to_container(cfg, resolve=True)
print("shared_rewards:", cfg["ENV_KWARGS"]["shared_rewards"], "| timesteps:", cfg["TOTAL_TIMESTEPS"],
      "| envs:", cfg["NUM_ENVS"], "| seeds:", cfg["NUM_SEEDS"])
wandb.init(mode="disabled")

rngs = jax.random.split(jax.random.PRNGKey(cfg["SEED"]), cfg["NUM_SEEDS"])
out = jax.block_until_ready(jax.jit(jax.vmap(mod.make_train(cfg)))(rngs))
m = {k: np.asarray(v) for k, v in out["metrics"].items()}   # (seeds, updates)
print("metric keys:", sorted(m))

n_inner = cfg["ENV_KWARGS"]["num_inner_steps"]
own = m["eat_own_coins"] / n_inner          # make_train multiplied by num_inner_steps; undo -> own pickups/step (both agents)
net = m["original_rewards"]                 # mean over agents of (2 * reward) = net reward per step
wrong = own - net
coop = own / np.maximum(own + wrong, 1e-9)
steps = m["env_step"][0]
for frac in (0.0, 0.17, 0.5, 1.0):          # ~5M and ~30M of a 30M run, and the end
    i = min(int(frac * (len(steps) - 1)), len(steps) - 1)
    sl = slice(max(0, i - 4), i + 1)
    print(f"env_step={int(steps[i]):>10d}  coop={coop[:, sl].mean():.3f}  true_reward/step={net[:, sl].mean():+.4f}  own/step={own[:, sl].mean():.4f}")
