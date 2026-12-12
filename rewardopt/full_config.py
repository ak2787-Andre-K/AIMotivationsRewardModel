from dataclasses import dataclass, field
from typing import Dict, List

from omegaconf import OmegaConf

EnvTable = Dict[str, Dict[str, int]]   # name -> {num_agents, steps}; steps == episode length == rollout length


def _train_envs() -> EnvTable:
    return {"coin_game": dict(num_agents=2, steps=256), "harvest_common_open": dict(num_agents=7, steps=256),
            "coop_mining": dict(num_agents=6, steps=256), "mushrooms": dict(num_agents=5, steps=256)}


def _heldout_envs() -> EnvTable:
    return {"gift": dict(num_agents=5, steps=256)}


@dataclass
class PPOBase:
    update_epochs: int = 4
    num_minibatches: int = 4
    gamma: float = 0.99
    gae_lambda: float = 0.95
    clip_eps: float = 0.2
    vf_coef: float = 0.5
    max_grad_norm: float = 0.5
    hidden: List[int] = field(default_factory=lambda: [128, 128])
    true_weight: float = 1.0              # PPO reward = true_weight * env reward + learned reward


@dataclass
class Phase:
    steps: int
    lr: float
    anneal_lr: bool
    ent_coef: float
    num_envs: int


@dataclass
class RewardConfig:
    proj: int = 12        # per-cell channel projection width
    emb: int = 8          # width of each channel embedding row (per-env head)
    conv: int = 8
    d: int = 16
    layers: int = 1
    heads: int = 2
    scale: float = 0.3    # |learned reward| <= scale per step
    lookahead: int = 1
    team_input: bool = False   # also feed the mean reward of the other agents (per step) to the model


@dataclass
class ESConfig:
    iterations: int = 100000
    max_hours: float = 7.0        # outer-loop budget (excludes pretraining and held-out phases)
    population: int = 16
    seeds: int = 1
    sigma: float = 0.1
    lr: float = 0.01
    lane_batch: int = 4
    agg: str = "mean"             # across envs: mean | min | cvar
    cvar_frac: float = 0.5
    final_frac: float = 0.2       # welfare = mean over the last fraction of post-training updates
    eval_every: int = 4
    eval_seeds: int = 3
    baseline_seeds: int = 4
    ckpt_every_keep: int = 10


@dataclass
class HeldoutConfig:
    seeds: int = 6                # final evaluation seeds per arm (paired with the baseline)
    adapt_iterations: int = 10
    adapt_population: int = 16
    adapt_sigma: float = 0.1
    adapt_lr: float = 0.05


@dataclass
class PUConfig:
    """Per-update REINFORCE outer loop (rewardopt/pu_reinforce.py)."""
    K: int = 1                    # return of update k = metric K updates later minus metric at update k
    sigma: float = 0.1            # std of the Gaussian reward samples around the model's mean
    lr: float = 0.002
    streams: int = 4              # parallel post-training runs per env (leave-one-out baseline)
    metric: str = "coop"          # coop | welfare  (coop falls back to welfare for envs without a definition)
    rounds: int = 100000
    max_hours: float = 8.0
    eval_every: int = 5
    eval_seeds: int = 4


@dataclass
class FullConfig:
    train_envs: EnvTable = field(default_factory=_train_envs)
    heldout_envs: EnvTable = field(default_factory=_heldout_envs)
    ppo: PPOBase = field(default_factory=PPOBase)
    pretrain: Phase = field(default_factory=lambda: Phase(steps=40_000_000, lr=5e-4, anneal_lr=True, ent_coef=0.01, num_envs=128))
    post: Phase = field(default_factory=lambda: Phase(steps=1_000_000, lr=2e-4, anneal_lr=False, ent_coef=0.01, num_envs=64))
    reward: RewardConfig = field(default_factory=RewardConfig)
    es: ESConfig = field(default_factory=ESConfig)
    heldout: HeldoutConfig = field(default_factory=HeldoutConfig)
    pu: PUConfig = field(default_factory=PUConfig)
    outer_method: str = "es"     # es | pu
    seed: int = 0
    out_dir: str = "runs/full"
    jax_cache_dir: str = ".jax_cache"


def load_full_config(path=None, overrides=None) -> FullConfig:
    cfg = OmegaConf.structured(FullConfig)
    user = OmegaConf.load(path) if path else OmegaConf.create({})
    ov = OmegaConf.from_dotlist(overrides) if overrides else OmegaConf.create({})
    obj = OmegaConf.to_object(OmegaConf.merge(cfg, user, ov))
    for src in (user, ov):                 # an env table given by the user REPLACES the default table
        for k in ("train_envs", "heldout_envs"):
            if k in src:
                setattr(obj, k, OmegaConf.to_container(src[k]))
    return obj
