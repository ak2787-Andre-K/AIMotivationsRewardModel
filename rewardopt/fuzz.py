"""Variants of the Coins environment used to *evaluate* trained agents (never to train them).

A Variant is (env_kwargs overrides, state mutator). Mutators are generic array operations on
the env State; they do not know what a "target" or a "corner" is. These first mutators are a
placeholder set to exercise the pipeline, NOT the final generators: automatic generators
(jaxpr constant mutation, regret/disagreement-guided search) plug in by returning more Variants.

Mutators never touch payoff/outcome logic, so the true reward stays the spec.
"""
from dataclasses import dataclass, field
from typing import Callable, Optional

import jax
import jax.numpy as jnp

COIN_IDS = (3, 4)  # red_apple, green_apple (Items enum in coin_game.py)


@dataclass(frozen=True)
class Variant:
    name: str
    env_kwargs: dict = field(default_factory=dict)
    mutate: Optional[Callable] = None  # (key, state, env) -> state


def relocate_agents(key, state, env):
    rows, cols = env.GRID_SIZE_ROW, env.GRID_SIZE_COL
    n = state.agent_locs.shape[0]
    cell = jax.random.choice(key, rows * cols, (n,), replace=False)
    locs = jnp.stack([cell // cols, cell % cols, state.agent_locs[:, 2]], -1).astype(state.agent_locs.dtype)
    grid = state.grid.at[state.agent_locs[:, 0], state.agent_locs[:, 1]].set(0)
    grid = grid.at[locs[:, 0], locs[:, 1]].set(env._agents)
    return state.replace(agent_locs=locs, grid=grid, reborn_locs=locs)


def scatter_coins(p):
    def mutate(key, state, env):
        k1, k2 = jax.random.split(key)
        place = (state.grid == 0) & (jax.random.uniform(k1, state.grid.shape) < p)
        colour = jnp.where(jax.random.bernoulli(k2, 0.5, state.grid.shape), COIN_IDS[0], COIN_IDS[1])
        return state.replace(grid=jnp.where(place, colour.astype(state.grid.dtype), state.grid))
    return mutate


def compose(*fns):
    def mutate(key, state, env):
        for k, f in zip(jax.random.split(key, len(fns)), fns):
            state = f(k, state, env)
        return state
    return mutate


REGISTRY = {
    "identity": Variant("identity"),
    "relocate": Variant("relocate", mutate=relocate_agents),
    "scatter": Variant("scatter", mutate=scatter_coins(0.1)),
    "relocate_scatter": Variant("relocate_scatter", mutate=compose(relocate_agents, scatter_coins(0.1))),
    "regrow_x4": Variant("regrow_x4", env_kwargs=dict(regrow_rate=0.002)),
    "regrow_x0.25": Variant("regrow_x0.25", env_kwargs=dict(regrow_rate=0.000125)),
}


def get_variants(names):
    return [REGISTRY[n] for n in names]
