"""Usage: python scripts/run_multi.py [--config configs/x.yaml] [key=value ...]   (resumes from out_dir/ckpt.pkl)"""
import argparse
import sys

sys.path.insert(0, ".")
from rewardopt.multi_config import load_multi_config
from rewardopt.multi_outer import run

p = argparse.ArgumentParser()
p.add_argument("--config", default=None)
args, overrides = p.parse_known_args()
run(load_multi_config(args.config, overrides))
