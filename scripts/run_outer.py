"""Usage: python scripts/run_outer.py [--config configs/x.yaml] [key=value ...]"""
import argparse
import sys

sys.path.insert(0, ".")
from rewardopt.config import load_config
from rewardopt.outer import run_outer

p = argparse.ArgumentParser()
p.add_argument("--config", default=None)
args, overrides = p.parse_known_args()
run_outer(load_config(args.config, overrides))
