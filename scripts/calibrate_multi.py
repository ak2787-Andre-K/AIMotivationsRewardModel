"""Time one outer iteration's worth of inner runs per env (post-compile) and report peak GPU memory.
Usage: python scripts/calibrate_multi.py [--config f] [key=value ...]"""
import argparse
import sys
import time

import jax
import jax.numpy as jnp

sys.path.insert(0, ".")
from rewardopt.multi_config import load_multi_config
from rewardopt.multi_outer import MultiPipeline

p = argparse.ArgumentParser()
p.add_argument("--config", default=None)
args, overrides = p.parse_known_args()
cfg = load_multi_config(args.config, overrides)
jax.config.update("jax_compilation_cache_dir", cfg.jax_cache_dir)
jax.config.update("jax_persistent_cache_min_compile_time_secs", 5)
pipe = MultiPipeline(cfg)
n = cfg.es.population * cfg.es.seeds
th = jnp.tile(pipe.theta0[None], (n, 1))
keys = jax.random.split(jax.random.PRNGKey(0), n)
total = 0.0
for name in pipe.envs:
    t = time.time(); jax.block_until_ready(pipe.welfare(name, th, keys)); tc = time.time() - t
    t = time.time(); jax.block_until_ready(pipe.welfare(name, th, keys)); dt = time.time() - t
    peak = jax.devices()[0].memory_stats()["peak_bytes_in_use"] / 2**30
    if name in cfg.train_envs:
        total += dt
    print(f"{name:20s} first={tc:6.1f}s run={dt:6.1f}s ({dt/n:5.1f}s/inner run)  peak_mem={peak:.1f}GiB", flush=True)
print(f"==> one outer iteration (train envs, {n} lanes each): ~{total/60:.1f} min")
