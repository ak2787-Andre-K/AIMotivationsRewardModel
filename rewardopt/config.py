"""Plain dataclass configs, loaded from YAML with optional dotlist overrides."""
from dataclasses import dataclass, field
from typing import Any, Dict, List, Tuple

from omegaconf import OmegaConf


@dataclass
class InnerConfig:
    # PPO (see README for rationale)
    num_envs: int = 128
    num_steps: int = 128
    total_timesteps: int = 5_000_000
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
    hidden: Tuple[int, ...] = (128, 128)
    # reward used for PPO = true_weight * env reward + learned reward net output
    true_weight: float = 1.0
    env_kwargs: Dict[str, Any] = field(default_factory=lambda: dict(
        num_agents=2, num_inner_steps=1000, cnn=False, shared_rewards=False, jit=True))


@dataclass
class RewardNetConfig:
    arch: str = "mlp"           # mlp | transformer
    hidden: Tuple[int, ...] = (64, 64)   # mlp only
    scale: float = 1.0  # output = scale * tanh(...)
    # transformer only
    d_model: int = 32
    heads: int = 4
    layers: int = 2
    mlp_ratio: int = 2


@dataclass
class OuterConfig:
    iterations: int = 100
    population: int = 16        # antithetic pairs = population // 2
    seeds: int = 2              # inner runs per candidate
    sigma: float = 0.1
    lr: float = 0.01
    lane_batch: int = 8         # inner runs trained in parallel (memory knob)
    eval_envs: int = 64
    eval_steps: int = 999       # must be < env num_inner_steps
    train_variants: List[str] = field(default_factory=lambda: ["identity", "relocate", "scatter"])
    heldout_variants: List[str] = field(default_factory=lambda: ["relocate_scatter", "regrow_x4"])
    agg: str = "cvar"           # mean | min | cvar (mean of worst `cvar_frac` of variants)
    cvar_frac: float = 0.5
    seed: int = 0
    out_dir: str = "runs/outer"


@dataclass
class Config:
    inner: InnerConfig = field(default_factory=InnerConfig)
    reward: RewardNetConfig = field(default_factory=RewardNetConfig)
    outer: OuterConfig = field(default_factory=OuterConfig)


def load_config(path: str | None = None, overrides: List[str] | None = None) -> Config:
    cfg = OmegaConf.structured(Config)
    if path:
        cfg = OmegaConf.merge(cfg, OmegaConf.load(path))
    if overrides:
        cfg = OmegaConf.merge(cfg, OmegaConf.from_dotlist(overrides))
    return OmegaConf.to_object(cfg)
