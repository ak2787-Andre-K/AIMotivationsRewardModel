"""Usage: python scripts/run_full.py [--config configs/full.yaml] [--stage all|pretrain|outer|heldout] [key=value ...]
Each stage is resumable: pretrain skips finished envs, outer resumes from its checkpoint."""
import argparse
import sys

import jax

sys.path.insert(0, ".")
from rewardopt.full_config import load_full_config
from rewardopt.full_run import Full

p = argparse.ArgumentParser()
p.add_argument("--config", default=None)
p.add_argument("--stage", default="all", choices=["all", "pretrain", "outer", "heldout"])
args, overrides = p.parse_known_args()
cfg = load_full_config(args.config, overrides)
if cfg.jax_cache_dir:
    jax.config.update("jax_compilation_cache_dir", cfg.jax_cache_dir)
    jax.config.update("jax_persistent_cache_min_compile_time_secs", 5)
F = Full(cfg)
if args.stage in ("all", "pretrain"):
    F.pretrain()
F.load_pretrained()
if args.stage in ("all", "outer"):
    if cfg.outer_method == "pu":
        from rewardopt.pu_reinforce import PerUpdateReinforce
        PerUpdateReinforce(F).train()
    else:
        F.outer()
if args.stage in ("all", "heldout"):
    F.heldout()
