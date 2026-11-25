from dataclasses import dataclass, field
from typing import Dict, List

from omegaconf import OmegaConf

EnvTable = Dict[str, Dict[str, int]]   # name -> {num_agents, steps}; steps == episode length == rollout length


def _train_envs() -> EnvTable:
    return {
        "coin_game": dict(num_agents=2, steps=256),
        "harvest_common_open": dict(num_agents=7, steps=256),
        "coop_mining": dict(num_agents=6, steps=256),
        "mushrooms": dict(num_agents=5, steps=256),
    }   # clean_up and pd_arena are left out: agents earn ~0 in a 2M-step run, so they carry no signal


def _heldout_envs() -> EnvTable:
    return {"gift": dict(num_agents=5, steps=256)}


@dataclass
class PPOConfig:
    num_envs: int = 64
    total_timesteps: int = 1_500_000      # env steps per inner run
    update_epochs: int = 4
    num_minibatches: int = 4
    lr: float = 5e-4
    anneal_lr: bool = True
    gamma: float = 0.99
    gae_lambda: float = 0.95
    clip_eps: float = 0.2
    ent_coef: float = 0.01
    vf_coef: float = 0.5
    max_grad_norm: float = 0.5
    hidden: List[int] = field(default_factory=lambda: [128, 128])
    true_weight: float = 1.0              # PPO reward = true_weight * env reward + learned reward


@dataclass
class RewardConfig:
    proj: int = 12                        # per-cell channel projection width (named-feature projector)
    emb: int = 8                          # embedding width of each named channel
    conv: int = 8
    d: int = 16
    layers: int = 1
    heads: int = 2
    scale: float = 0.3                    # |learned reward| <= scale per step
    lookahead: int = 1


@dataclass
class ESConfig:
    iterations: int = 100000
    max_hours: float = 9.0                # stop cleanly (after finishing an iteration) past this
    population: int = 16                  # antithetic: population // 2 noise vectors
    seeds: int = 1                        # inner runs per (candidate, env); shared across candidates
    sigma: float = 0.1
    lr: float = 0.01
    lane_batch: int = 4                   # inner runs trained in parallel on the GPU (memory knob)
    agg: str = "mean"                     # across envs: mean | min | cvar
    cvar_frac: float = 0.5
    final_frac: float = 0.2               # welfare = mean over the last fraction of PPO updates
    eval_every: int = 5                   # iterations between evals of theta (train + held-out)
    eval_seeds: int = 2
    final_eval_seeds: int = 5
    baseline_seeds: int = 3
    ckpt_every_keep: int = 10


@dataclass
class MultiConfig:
    train_envs: EnvTable = field(default_factory=_train_envs)
    heldout_envs: EnvTable = field(default_factory=_heldout_envs)
    ppo: PPOConfig = field(default_factory=PPOConfig)
    reward: RewardConfig = field(default_factory=RewardConfig)
    es: ESConfig = field(default_factory=ESConfig)
    seed: int = 0
    out_dir: str = "runs/multi"
    jax_cache_dir: str = ".jax_cache"


def load_multi_config(path=None, overrides=None) -> MultiConfig:
    cfg = OmegaConf.structured(MultiConfig)
    if path:
        cfg = OmegaConf.merge(cfg, OmegaConf.load(path))
    if overrides:
        cfg = OmegaConf.merge(cfg, OmegaConf.from_dotlist(overrides))
    return OmegaConf.to_object(cfg)
