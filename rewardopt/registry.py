"""Name registry for observation channels and actions, shared across SocialJax envs.

Channels/actions are keyed by NAME (as in PolicyHotswapping's append-only registries), so
"wall" or "turn_left" means the same row in every env. Names appearing only in held-out envs
are 'extra': they get no trainable rows and are hot-swapped in as zero embeddings.

Obs channels = [Items minus 'empty'] + tail. For envs with a 10-channel tail the order is the one
documented in coin_game.combine_channels (self, other, 4 orientation, pickup, 2 inventory, frozen);
checked empirically for coin_game, harvest_common_open, mushrooms, gift, clean_up, territory_open
(exactly one 'self' cell per agent; orientation one-hot exactly on 'other' cells).
lb_foraging is NOT supported: its observation is a flat vector, not an 11x11 grid. coop_mining / pd_arena tails differ
and stay env-private. Action aliases (coop_mining step_left->left, ...) are a guess.
"""
import importlib
from typing import Dict, List, Tuple

import numpy as np

ENV_MODULES = {
    "coin_game": "coin_game.coin_game", "harvest_common_open": "common_harvest.harvest_open",
    "coop_mining": "coop_mining.coop_mining", "gift": "gift.gift", "mushrooms": "mushrooms.mushrooms",
    "clean_up": "cleanup.clean_up", "pd_arena": "pd_arena.pd_arena",
    "territory_open": "territory.territory_env",
}
TAIL10 = ["self", "other", "dir0", "dir1", "dir2", "dir3", "pickup", "inv0", "inv1", "frozen"]
ACTION_ALIAS = {"step_left": "left", "step_right": "right", "forward": "up", "backward": "down",
                "comsume": "consume"}   # 'comsume' is a typo in the gift env


def channel_names(env_name: str, n_channels: int) -> List[str]:
    mod = importlib.import_module("socialjax.environments." + ENV_MODULES[env_name])
    items = [i.name for i in mod.Items][1:]                       # drop 'empty'
    tail = n_channels - len(items)
    assert tail > 0, (env_name, n_channels, items)
    tail_names = TAIL10 if tail == 10 else [f"{env_name}:tail{k}" for k in range(tail)]
    return items + tail_names


def action_names(env_name: str) -> List[str]:
    mod = importlib.import_module("socialjax.environments." + ENV_MODULES[env_name])
    return [ACTION_ALIAS.get(a.name, a.name) for a in mod.Actions]


class Registry:
    """Ordered name tables: trainable (train-env) names first, then extra (held-out-only) names."""

    def __init__(self, train: Dict[str, int], heldout: Dict[str, int]):
        """train / heldout: env name -> number of observation channels."""
        self.ch, self.act = {}, {}
        def build(get, envs_train, envs_held):
            names = []
            for e in envs_train:
                names += [n for n in get(e) if n not in names]
            n_train = len(names)
            for e in envs_held:
                names += [n for n in get(e) if n not in names]
            return names, n_train
        self.ch_names, self.n_ch_train = build(lambda e: channel_names(e, {**train, **heldout}[e]), train, heldout)
        self.act_names, self.n_act_train = build(action_names, train, heldout)
        self.chan_idx = {e: np.array([self.ch_names.index(n) for n in channel_names(e, c)], np.int32)
                         for e, c in {**train, **heldout}.items()}
        self.act_idx = {e: np.array([self.act_names.index(n) for n in action_names(e)], np.int32)
                        for e in {**train, **heldout}}

    @property
    def n_ch(self): return len(self.ch_names)
    @property
    def n_act(self): return len(self.act_names)

    def describe(self) -> str:
        return (f"{self.n_ch_train} trainable + {self.n_ch - self.n_ch_train} extra channel names "
                f"({self.ch_names[self.n_ch_train:]}); {self.n_act_train} trainable + "
                f"{self.n_act - self.n_act_train} extra actions ({self.act_names[self.n_act_train:]})")
