"""Shared local actor and centralized critic, trained on completed game rounds.

Actor collection never calls the critic. A round's joint log probability sums
all participating bot log probabilities, including their MultiDiscrete heads.
The critic for round r concatenates the bot views from round r-1 in fixed
identity order, with presence flags. Round 1 uses an empty input. This joins
observed information without including consequences of the actions scored.
Optional separate shaping returns use their own discount and value estimator;
the actor uses the sum of environment and shaping advantages. Both value
estimators use the same delayed views, only after collection.
Gem mode instead trains a single value estimator on banked-gem changes capped
at the winning score plus one, ignoring win/loss reward and potential shaping.
With symmetric_gem_reward=True it subtracts identically capped opponent gains.
See ppo.md and starter_vs_starter_ppo.py for the collection API.
"""
from dataclasses import dataclass
import copy
import math
import weakref
import numpy as np
import torch
from torch import nn, optim
from torch.distributions import Categorical, kl_divergence
from gymnasium import spaces
from learning_diagnostics import GradientNoiseAccumulator, explained_variance


def symlog(value):
    negative = value < 0
    magnitude = torch.where(negative, -value, value).log1p()
    return torch.where(negative, -magnitude, magnitude)


class MLP(nn.Module):
    def __init__(self, in_dim, hidden, out):
        super().__init__()
        self.layers = nn.Sequential(nn.Linear(in_dim, hidden), nn.Tanh(),
                                    nn.Linear(hidden, hidden), nn.Tanh(),
                                    nn.Linear(hidden, out))

    def forward(self, x):
        return self.layers(x)

    def export_actor_architecture(self):
        from opponentPolicies.ppo.network import describe_actor
        return describe_actor(self.layers, state_prefix="actor.layers.")


def _macro_ids(values):
    values = tuple(values)
    if not values or any(not isinstance(value, str) or not value for value in values):
        raise ValueError("macro IDs must be nonempty strings")
    if len(set(values)) != len(values):
        raise ValueError("macro IDs must be unique")
    return values


def _replace_optimizer_parameter(optimizer, old, new, transform):
    """Keep Adam's step and existing moments; new rows start with zero moments."""
    if optimizer is None:
        return
    for group in optimizer.param_groups:
        group["params"] = [new if parameter is old else parameter for parameter in group["params"]]
    state = optimizer.state.pop(old, None)
    if state is not None:
        optimizer.state[new] = {key: transform(value) if isinstance(value, torch.Tensor) and value.shape == old.shape
                                else value.clone() if isinstance(value, torch.Tensor) else value
                                for key, value in state.items()}


class OutputEmbeddingProjector(nn.Module):
    """Stable macro rows plus fixed parameter-head rows, sharing a latent vector.

    IDs describe execution components; their strings are not semantic embeddings.
    Use PPOAgent.add_macro during training to enforce rollout boundaries.
    """
    def __init__(self, initial_macros, dimensionality, *, parameter_logits=0, bias=False):
        super().__init__()
        self._macro_map = _macro_ids(initial_macros)
        self.dimensionality = int(dimensionality)
        if self.dimensionality < 1 or parameter_logits < 0:
            raise ValueError("embedding dimension must be positive and parameter logits nonnegative")
        self.embedding_matrix = nn.Embedding(len(self._macro_map), self.dimensionality)
        self.parameter_weight = (nn.Parameter(torch.empty(parameter_logits, self.dimensionality))
                                 if parameter_logits else None)
        self.bias = nn.Parameter(torch.empty(len(self._macro_map) + parameter_logits)) if bias else None
        bound = 1 / math.sqrt(self.dimensionality)
        nn.init.uniform_(self.embedding_matrix.weight, -bound, bound)
        if self.parameter_weight is not None:
            nn.init.uniform_(self.parameter_weight, -bound, bound)
        if self.bias is not None:
            nn.init.uniform_(self.bias, -bound, bound)

    @property
    def macro_map(self):
        return self._macro_map  # Immutable; row indices never change.

    def calculate_scores(self, x):
        scores = x @ self.embedding_matrix.weight.T
        if self.parameter_weight is not None:
            scores = torch.cat((scores, x @ self.parameter_weight.T), dim=-1)
        return scores + self.bias if self.bias is not None else scores

    forward = calculate_scores

    def add_macro(self, macropath, *, optimizer=None, embedding=None, bias=0.0):
        _macro_ids((*self._macro_map, macropath))
        old_weight = self.embedding_matrix.weight
        row = torch.empty((1, self.dimensionality), device=old_weight.device, dtype=old_weight.dtype)
        if embedding is None:
            nn.init.uniform_(row, -1 / math.sqrt(self.dimensionality), 1 / math.sqrt(self.dimensionality))
        else:
            value = torch.as_tensor(embedding, device=row.device, dtype=row.dtype)
            if value.shape != (self.dimensionality,) or not torch.isfinite(value).all():
                raise ValueError("new macro embedding must be a finite latent-width vector")
            row.copy_(value)
        if not math.isfinite(bias):
            raise ValueError("new macro bias must be finite")
        weight = nn.Parameter(torch.cat((old_weight.detach(), row), dim=0), requires_grad=old_weight.requires_grad)
        index = len(self._macro_map)
        self.embedding_matrix.weight = weight
        self.embedding_matrix.num_embeddings = index + 1
        _replace_optimizer_parameter(optimizer, old_weight, weight,
                                     lambda value: torch.cat((value, torch.zeros_like(row)), dim=0))
        if self.bias is not None:
            old_bias = self.bias
            self.bias = nn.Parameter(torch.cat((old_bias.detach()[:index], old_bias.new_tensor([bias]),
                                               old_bias.detach()[index:])), requires_grad=old_bias.requires_grad)
            _replace_optimizer_parameter(optimizer, old_bias, self.bias,
                lambda value: torch.cat((value[:index], value.new_zeros(1), value[index:])))
        self._macro_map += (macropath,)
        return index


# Compatibility with the sketch's spelling.
output_embedding_projector = OutputEmbeddingProjector


class InputEmbeddingProjector(nn.Module):
    """Normalize named scalar channels and project into a fixed backbone width.

    Statistics change only through update_normalization, never during forward.
    Use the agent APIs during PPO training to enforce collection boundaries.
    """
    def __init__(self, initial_feature_extractors, output_dimensionality, embedding_dim,
                 *, active_features=None, projection_epsilon=1.0, normalization_min_std=1e-6,
                 input_gating=True, input_symlog=False, normalization_half_life=None):
        super().__init__()
        self._feature_map = _macro_ids(initial_feature_extractors)
        self.output_dimensionality, self.embedding_dim = int(output_dimensionality), int(embedding_dim)
        if min(self.output_dimensionality, self.embedding_dim) < 1:
            raise ValueError("input projection dimensions must be positive")
        if not math.isfinite(projection_epsilon) or projection_epsilon <= 0:
            raise ValueError("projection epsilon must be finite and positive")
        if not math.isfinite(normalization_min_std) or normalization_min_std <= 0:
            raise ValueError("normalization minimum std must be finite and positive")
        self.projection_epsilon, self.normalization_min_std = float(projection_epsilon), float(normalization_min_std)
        if normalization_half_life is not None and (not math.isfinite(normalization_half_life) or normalization_half_life <= 0):
            raise ValueError('normalization half-life must be positive and finite')
        self.input_symlog = bool(input_symlog)
        self.normalization_half_life = normalization_half_life
        self.query_matrix = nn.Parameter(torch.randn(self.output_dimensionality, self.embedding_dim) / math.sqrt(self.embedding_dim))
        self.embedding_matrix = nn.Embedding(len(self._feature_map), self.embedding_dim)
        nn.init.normal_(self.embedding_matrix.weight, std=1 / math.sqrt(self.embedding_dim))
        self.register_buffer("count", torch.zeros(len(self._feature_map), dtype=torch.long))
        self.register_buffer("mean", torch.zeros(len(self._feature_map)))
        self.register_buffer("m2", torch.zeros(len(self._feature_map)))
        self.register_parameter("query_matrix_gate", None)
        self.register_parameter("gate_bias", None)
        self.register_buffer("gate_offsets", None)
        if input_gating:
            self.enable_gating()
        self.set_active_features(self._feature_map if active_features is None else active_features)

    @property
    def feature_map(self):
        return self._feature_map

    @property
    def active_features(self):
        return self._active_features

    def set_active_features(self, feature_ids):
        ids = _macro_ids(feature_ids)
        if not set(ids) <= set(self.feature_map):
            raise ValueError("active feature IDs must belong to the registry")
        self._active_features = ids  # Input columns follow this explicit order.

    def _indices(self, active_features=None):
        ids = self.active_features if active_features is None else _macro_ids(active_features)
        if not set(ids) <= set(self.feature_map):
            raise ValueError("active feature IDs must belong to the registry")
        return torch.tensor([self.feature_map.index(value) for value in ids], dtype=torch.long, device=self.mean.device)

    def normalization(self, active_features=None):
        indices = self._indices(active_features)
        variance = self.m2[indices] / self.count[indices].clamp_min(1).to(self.mean.dtype)
        # Unseen/single-sample/constant channels have no measured scale. Keep
        # unit scale so a previously constant flag does not become a huge input.
        minimum_count = 0 if self.normalization_half_life is not None else 1
        std = torch.where((self.count[indices] > minimum_count) & (variance > 0),
                          variance.clamp_min(0).sqrt().clamp_min(self.normalization_min_std),
                          torch.ones_like(variance))
        return self.mean[indices], std

    @property
    def input_gating(self):
        return self.query_matrix_gate is not None

    def enable_gating(self):
        if self.input_gating:
            raise ValueError("input gating is already enabled")
        self.query_matrix_gate = nn.Parameter(torch.zeros_like(self.query_matrix))
        self.gate_bias = nn.Parameter(self.query_matrix.new_zeros(self.output_dimensionality))
        self.gate_offsets = self.query_matrix.new_zeros(len(self.feature_map), self.output_dimensionality)

    def _gate_logits(self, indices):
        embeddings = self.embedding_matrix(indices)
        return self.query_matrix_gate @ embeddings.T + self.gate_bias[:, None] + self.gate_offsets[indices].T

    def make_feature_projection(self, active_features=None, feature_mask=None):
        indices = self._indices(active_features)
        embeddings = self.embedding_matrix(indices)
        weights = torch.tanh(self.query_matrix @ embeddings.T)
        if self.input_gating:
            gates = torch.sigmoid(self._gate_logits(indices))
            if feature_mask is not None:
                mask = torch.as_tensor(feature_mask, device=gates.device, dtype=torch.bool)
                if mask.ndim < 1 or mask.shape[-1] != len(indices):
                    raise ValueError("feature-mask columns must match active feature IDs")
                gates = gates * mask.unsqueeze(-2)
            gated_weights = weights * gates
            projection = gated_weights / (gated_weights.abs().sum(-1, keepdim=True) + self.projection_epsilon)
            # amax shares gradients between ties and ignores masked gates.
            return projection * gates.amax(-1, keepdim=True)
        return weights / (weights.abs().sum(dim=-1, keepdim=True) + self.projection_epsilon)

    def encode_features(self, x, feature_mask=None, active_features=None):
        mean, std = self.normalization(active_features)
        x = torch.as_tensor(x, device=mean.device, dtype=mean.dtype)
        if x.ndim < 1 or x.shape[-1] != len(mean):
            raise ValueError("input columns must match the ordered active feature IDs")
        mask = torch.ones_like(x, dtype=torch.bool) if feature_mask is None else torch.broadcast_to(
            torch.as_tensor(feature_mask, device=x.device, dtype=torch.bool), x.shape)
        if not torch.isfinite(x[mask]).all():
            raise ValueError("present features must be finite")
        normalized = (torch.where(mask, x, mean) - mean) / std
        if self.input_symlog:
            normalized = symlog(normalized)
        if self.input_gating and feature_mask is not None:
            # Share a projection between equal availability patterns. Materializing
            # [samples, queries, features] is especially expensive for the joined
            # critic and unnecessary when many bots have the same presence mask.
            if bool(mask.all()):
                return normalized @ self.make_feature_projection(active_features).T
            flat = normalized.reshape(-1, normalized.shape[-1])
            patterns, inverse = torch.unique(mask.reshape(-1, mask.shape[-1]), dim=0, return_inverse=True)
            result = normalized.new_zeros(len(flat), self.output_dimensionality)
            # Bound intermediate projection memory even for arbitrary masks.
            for start in range(0, len(patterns), 16):
                projections = self.make_feature_projection(active_features, patterns[start:start + 16])
                for offset, projection in enumerate(projections):
                    rows = (inverse == start + offset).nonzero(as_tuple=True)[0]
                    result = result.index_copy(0, rows, flat[rows] @ projection.T)
            return result.reshape(*normalized.shape[:-1], self.output_dimensionality)
        return normalized @ self.make_feature_projection(active_features).T

    forward = encode_features

    @torch.no_grad()
    def update_normalization(self, x, feature_mask=None):
        """Update raw moments, excluding missing data; EMA uses an observation half-life.

        Exponentially weighted samples make adaptation independent of how the
        collector partitions its observations into chunks. The variance update
        includes the between-mean term, not just an average of batch variances.
        """
        x = torch.as_tensor(x, dtype=torch.float64, device="cpu")
        if x.ndim < 1 or x.shape[-1] != len(self.active_features):
            raise ValueError("normalization samples must match the active features")
        mask = torch.ones_like(x, dtype=torch.bool) if feature_mask is None else torch.broadcast_to(
            torch.as_tensor(feature_mask, dtype=torch.bool, device="cpu"), x.shape)
        if not torch.isfinite(x[mask]).all():
            raise ValueError("present normalization samples must be finite")
        x, mask = x.reshape(-1, x.shape[-1]), mask.reshape(-1, x.shape[-1])
        # Calculate moments in CPU float64, then store float32 buffers, which
        # also supports MPS. A call changes no parameters or optimizer state.
        old_scales = self.normalization()[1].cpu().double() if self.normalization_half_life is not None else None
        for column, index in enumerate(self._indices().cpu().tolist()):
            values = x[:, column][mask[:, column]]
            if not len(values):
                continue
            old_n, n = int(self.count[index]), len(values)
            if self.normalization_half_life is not None:
                decay = math.log(2) / self.normalization_half_life
                alpha = -math.expm1(-decay * n)
                weights = torch.exp(-decay * torch.arange(n - 1, -1, -1, dtype=torch.float64))
                weights /= weights.sum()
                batch_mean = (weights * values).sum().item()
                batch_variance = (weights * (values - batch_mean).square()).sum().item()
                delta = batch_mean - self.mean[index].item()
                variance = ((1 - alpha) * old_scales[column].item() ** 2 + alpha * batch_variance
                            + alpha * (1 - alpha) * delta * delta)
                self.mean[index] += alpha * delta
                self.m2[index] = variance * (old_n + n)
                self.count[index] += n
                continue
            batch_mean = values.mean().item()
            batch_m2 = (values - batch_mean).square().sum().item()
            delta = batch_mean - self.mean[index].item()
            self.mean[index] += delta * n / (old_n + n)
            self.m2[index] += batch_m2 + delta * delta * old_n * n / (old_n + n)
            self.count[index] += n

    def add_feature(self, featurepath, *, optimizer=None, embedding=None):
        _macro_ids((*self.feature_map, featurepath))
        old = self.embedding_matrix.weight
        row = old.new_empty(1, self.embedding_dim)
        if embedding is None:
            # A new channel initially contributes no weight or denominator
            # mass. Its embedding still receives gradients through the queries.
            nn.init.zeros_(row)
        else:
            value = torch.as_tensor(embedding, device=row.device, dtype=row.dtype)
            if value.shape != (self.embedding_dim,) or not torch.isfinite(value).all():
                raise ValueError("new feature embedding must be a finite embedding-width vector")
            row.copy_(value)
        gate_offset = None
        if self.input_gating:
            with torch.no_grad():
                # New zero rows must not increase max(g) and reopen an output
                # despite contributing no signed weight. Fixed admission
                # offsets cap their initial gate at the current maximum.
                maximum = self._gate_logits(self._indices()).amax(-1)
                new_logits = (self.query_matrix_gate @ row.T).squeeze(-1) + self.gate_bias
                gate_offset = (maximum - new_logits).clamp_max(0).unsqueeze(0)
        weight = nn.Parameter(torch.cat((old.detach(), row)), requires_grad=old.requires_grad)
        self.embedding_matrix.weight = weight
        self.embedding_matrix.num_embeddings += 1
        _replace_optimizer_parameter(optimizer, old, weight, lambda value: torch.cat((value, torch.zeros_like(row))))
        for name in ("count", "mean", "m2"):
            buffer = getattr(self, name)
            setattr(self, name, torch.cat((buffer, buffer.new_zeros(1))))
        if gate_offset is not None:
            self.gate_offsets = torch.cat((self.gate_offsets, gate_offset))
        self._feature_map += (featurepath,)
        self._active_features += (featurepath,)
        return len(self.feature_map) - 1


input_embedding_projector = InputEmbeddingProjector


class ProjectedCritic(MLP):
    """The actor's input adapter, applied to labeled previous-round team views."""
    def __init__(self, feature_ids, hidden, width, embedding_dim, *, num_bots, local_dim,
                 registry=None, projection_epsilon=1.0, normalization_min_std=1e-6,
                 input_gating=True, input_symlog=False, normalization_half_life=None):
        super().__init__(width, hidden, 1)
        self.num_bots, self.local_dim = num_bots, local_dim
        self.input_projector = InputEmbeddingProjector(
            feature_ids if registry is None else registry, width, embedding_dim,
            active_features=feature_ids, projection_epsilon=projection_epsilon,
            normalization_min_std=normalization_min_std, input_gating=input_gating,
            input_symlog=input_symlog, normalization_half_life=normalization_half_life)

    def feature_mask(self, x):
        start = self.num_bots * self.local_dim
        present = x[..., start:start + self.num_bots] > 0.5
        return torch.cat((present.repeat_interleave(self.local_dim, dim=-1),
                          torch.ones_like(x[..., start:], dtype=torch.bool)), dim=-1)

    def forward(self, x):
        return self.layers(self.input_projector(x, self.feature_mask(x)))

    @torch.no_grad()
    def calibrate(self, x):
        adapter = self.input_projector
        if adapter.normalization_half_life is not None:
            return  # Adaptive moments change only after all PPO epochs.
        unseen = adapter.count[adapter._indices()] == 0
        if bool(unseen.any()):
            adapter.update_normalization(x, self.feature_mask(x) & unseen)

    def set_features(self, ids, local_dim, optimizer):
        adapter = self.input_projector
        for name in ids:
            if name not in adapter.feature_map:
                adapter.add_feature(name, optimizer=optimizer)
        adapter.set_active_features(ids)
        self.local_dim = local_dim


class MacroActor(nn.Module):
    def __init__(self, obs_dim, hidden_dim, embedding_dim, macro_ids, parameter_logits,
                 *, input_projector=None):
        super().__init__()
        modules = [nn.Linear(obs_dim, hidden_dim), nn.Tanh(), nn.Linear(hidden_dim, hidden_dim), nn.Tanh()]
        if embedding_dim != hidden_dim:
            modules += [nn.Linear(hidden_dim, embedding_dim), nn.Tanh()]
        modules.append(OutputEmbeddingProjector(macro_ids, embedding_dim, parameter_logits=parameter_logits, bias=True))
        self.layers = nn.Sequential(*modules)
        self.input_projector = input_projector
        self.register_buffer("_inference_mean", None, persistent=False)
        self.register_buffer("_inference_std", None, persistent=False)
        self.register_buffer("_inference_projection", None, persistent=False)

    @torch.no_grad()
    def cache_inference_projection(self):
        """Precompute identity-only projection for an immutable actor snapshot."""
        if self.training or any(parameter.requires_grad for parameter in self.parameters()):
            raise ValueError("projection caching requires a frozen evaluation actor")
        if self.input_projector is not None:
            self._inference_mean, self._inference_std = self.input_projector.normalization()
            self._inference_projection = self.input_projector.make_feature_projection()

    def _clear_inference_projection(self):
        self._inference_mean = self._inference_std = self._inference_projection = None

    def train(self, mode=True):
        if mode:
            self._clear_inference_projection()
        return super().train(mode)

    def _load_from_state_dict(self, *args, **kwargs):
        self._clear_inference_projection()
        return super()._load_from_state_dict(*args, **kwargs)

    @property
    def projector(self):
        return self.layers[-1]

    def forward(self, x, feature_mask=None):
        if self._inference_projection is not None and feature_mask is None:
            if not torch.isfinite(x).all():
                raise ValueError("present features must be finite")
            x = (x - self._inference_mean) / self._inference_std
            if self.input_projector.input_symlog:
                x = symlog(x)
            x = x @ self._inference_projection.T
        elif self.input_projector is not None:
            x = self.input_projector(x, feature_mask)
        elif feature_mask is not None and not torch.as_tensor(feature_mask).all():
            raise ValueError("missing feature masks require the input projector")
        return self.layers(x)

    def export_actor_architecture(self):
        from opponentPolicies.ppo.network import describe_actor
        spec = describe_actor(nn.Sequential(*list(self.layers.children())[:-1]), state_prefix="actor.layers.")
        if self.input_projector is not None:
            spec["layers"].insert(0, dict(type="feature_projection", prefix="actor.input_projector.",
                active_indices=[self.input_projector.feature_map.index(value) for value in self.input_projector.active_features],
                projection_epsilon=self.input_projector.projection_epsilon,
                normalization_min_std=self.input_projector.normalization_min_std,
                input_symlog=self.input_projector.input_symlog,
                normalization_half_life=self.input_projector.normalization_half_life,
                input_gating=self.input_projector.input_gating))
        prefix = f"actor.layers.{len(self.layers) - 1}."
        weights = [prefix + "embedding_matrix.weight"]
        if self.projector.parameter_weight is not None:
            weights.append(prefix + "parameter_weight")
        spec["layers"].append(dict(type="linear", weight=weights, bias=prefix + "bias"))
        return spec


def merge_observations(states, present):
    """[T,bots,D] -> [T,bots*D+bots], including presence indicators."""
    states = np.asarray(states, dtype=np.float32)
    present = np.asarray(present, dtype=bool)
    if states.ndim != 3 or present.shape != states.shape[:2]:
        raise ValueError("expected states [rounds,bots,features] and present [rounds,bots]")
    states = np.where(present[..., None], states, 0)
    return np.concatenate((states.reshape(len(states), -1), present.astype(np.float32)), axis=-1)


def capped_gem_changes(before, changes, winning_gems):
    """Credit banked score only up to the winning threshold plus one gem."""
    before = np.asarray(before, dtype=np.float64)
    changes = np.asarray(changes, dtype=np.float64)
    limit = winning_gems + 1
    return np.minimum(before + changes, limit) - np.minimum(before, limit)


@dataclass
class Episode:
    bot_ids: tuple
    rounds: np.ndarray
    states: np.ndarray
    critic_observations: np.ndarray
    actions: np.ndarray
    present: np.ndarray
    action_masks: np.ndarray
    log_probs: np.ndarray
    rewards: np.ndarray
    critic_states: np.ndarray
    terminated: bool
    truncated: bool
    bootstrap_state: np.ndarray | None
    environment_rewards: np.ndarray
    shaping_rewards: np.ndarray
    state_potentials: np.ndarray
    bootstrap_potential: float
    reward_mode: str = "win-loss-shaping"
    gem_rewards: np.ndarray | None = None  # Raw banked-gem changes, before scaling.
    banked_gems: np.ndarray | None = None  # Last genuine pre-action score per round.
    feature_masks: np.ndarray | None = None
    starting_banked_gems: np.ndarray | None = None  # First actual score in each round.
    symmetric_gem_reward: bool = False
    opponent_gem_rewards: np.ndarray | None = None
    opponent_banked_gems: np.ndarray | None = None
    starting_opponent_banked_gems: np.ndarray | None = None

    @property
    def joint_log_probs(self):
        return np.where(self.present, self.log_probs, 0).sum(axis=-1)


class RolloutBuffer:
    """Sealed episodes or bootstrapped round chunks are eligible for training.

    Identity is (team,bot_id), sorted once rather than relying on scheduling
    order. append takes round/team/bot_id/state/action/log_prob/reward and an
    optional action_mask (concatenated categorical head masks) and critic_state
    (a separate local critic extractor's vector). No values are computed or
    stored during collection. Truncations drop an unfinished final round and
    bootstrap solely from the final retained round's critic extractor views.
    """
    def __init__(self, bot_ids, obs_dim, action_dim, logits_dim, *, critic_obs_dim=None,
                 gem_shaping_scale=0.0, gamma=0.9995, num_bots=None,
                 reward_mode="win-loss-shaping", gem_reward_scale=0.001, winning_gems=1000,
                 macro_ids=None, action_revision=None, feature_ids=None, feature_revision=None,
                 critic_feature_ids=None, symmetric_gem_reward=False):
        self.bot_ids = tuple(sorted(tuple(identity) for identity in bot_ids))
        if not self.bot_ids or len(set(self.bot_ids)) != len(self.bot_ids):
            raise ValueError("bot_ids must be nonempty and unique")
        self.num_bots = len(self.bot_ids) if num_bots is None else int(num_bots)
        if len(self.bot_ids) > self.num_bots:
            raise ValueError(f"roster has {len(self.bot_ids)} bots; buffer capacity is {self.num_bots}")
        if min(obs_dim, action_dim, logits_dim) < 1:
            raise ValueError("dimensions must be positive")
        self.slots = {identity: slot for slot, identity in enumerate(self.bot_ids)}
        self.obs_dim, self.action_dim, self.logits_dim = obs_dim, action_dim, logits_dim
        self.critic_obs_dim = obs_dim if critic_obs_dim is None else int(critic_obs_dim)
        if self.critic_obs_dim < 1:
            raise ValueError("critic observation dimension must be positive")
        if not np.isfinite(gem_shaping_scale) or gem_shaping_scale < 0:
            raise ValueError("gem_shaping_scale must be finite and nonnegative")
        if not 0 < gamma <= 1:
            raise ValueError("gamma must be in (0, 1]")
        if reward_mode not in ("gems", "win-loss-shaping"):
            raise ValueError("reward_mode must be gems or win-loss-shaping")
        if not np.isfinite(gem_reward_scale) or gem_reward_scale <= 0:
            raise ValueError("gem_reward_scale must be finite and positive")
        self.reward_mode, self.gem_reward_scale = reward_mode, float(gem_reward_scale)
        self.symmetric_gem_reward = bool(symmetric_gem_reward)
        if isinstance(winning_gems, bool) or not isinstance(winning_gems, (int, np.integer)) or winning_gems < 1:
            raise ValueError("winning_gems must be a positive integer")
        self.winning_gems = int(winning_gems)
        self.gem_shaping_scale = float(gem_shaping_scale) if reward_mode == "win-loss-shaping" else 0.0
        self.gamma = float(gamma)
        self.episodes = []
        self._rounds = None
        self._stale = False
        self.last_discarded_bot_turns = 0
        self.macro_ids = tuple(macro_ids) if macro_ids is not None else None
        self.action_revision = action_revision
        self.feature_ids = tuple(feature_ids) if feature_ids is not None else None
        self.feature_revision = feature_revision
        self.critic_feature_ids = tuple(critic_feature_ids) if critic_feature_ids is not None else None

    @property
    def schema(self):
        return dict(bot_capacity=self.num_bots, observation_dim=self.obs_dim,
                    action_dim=self.action_dim, logits_dim=self.logits_dim,
                    critic_observation_dim=self.critic_obs_dim,
                    critic_feature_ids=self.critic_feature_ids,
                    gem_shaping_scale=self.gem_shaping_scale,
                    potential_gamma=self.gamma if self.gem_shaping_scale else None,
                    reward_mode=self.reward_mode,
                    gem_reward_scale=self.gem_reward_scale if self.reward_mode == "gems" else None,
                    winning_gems=self.winning_gems if self.reward_mode == "gems" else None,
                    symmetric_gem_reward=self.symmetric_gem_reward if self.reward_mode == "gems" else None)

    def begin_episode(self, bot_ids=None, *, continuation=None):
        if self._stale or self._rounds is not None:
            raise ValueError("buffer is stale or already collecting an episode")
        if bot_ids is not None:
            identities = tuple(sorted(tuple(identity) for identity in bot_ids))
            if not identities or len(set(identities)) != len(identities):
                raise ValueError("bot_ids must be nonempty and unique")
            if len(identities) > self.num_bots:
                raise ValueError(f"roster has {len(identities)} bots; buffer capacity is {self.num_bots}")
            self.bot_ids = identities
            self.slots = {identity: slot for slot, identity in enumerate(identities)}
        self._continuation = None
        if continuation is not None:
            if tuple(continuation['bot_ids']) != self.bot_ids:
                raise ValueError('continuation must use the same bot identities')
            dimension = self.num_bots * (self.critic_obs_dim + 1) + int(
                self.reward_mode == 'gems' or bool(self.gem_shaping_scale))
            self._continuation = dict(continuation,
                critic_state=self._state(continuation['critic_state'], dimension))
        self._last_score_after = continuation['last_score_after'] if continuation is not None else None
        self._last_enemy_score_after = continuation.get('last_enemy_score_after') if continuation is not None else None
        if continuation is not None and self.reward_mode == 'gems' and self.symmetric_gem_reward and self._last_enemy_score_after is None:
            raise ValueError('symmetric gem continuation requires opponent score history')
        self._rounds = {}

    @property
    def collecting(self):
        return self._rounds is not None

    @property
    def at_round_boundary(self):
        return self.collecting and (not self._rounds or
            self._rounds[next(reversed(self._rounds))]['present'][:len(self.bot_ids)].all())

    @property
    def completed_rounds(self):
        return len(self._rounds) - int(not self.at_round_boundary) if self._rounds else 0

    def finish_chunk(self):
        """Pause collection at a full round; do not end or reset the real game."""
        if not self._rounds or not self.at_round_boundary:
            raise ValueError('a rollout chunk must end after a complete round')
        last_score_after = self._last_score_after
        last_enemy_score_after = self._last_enemy_score_after
        episode = self.finish_episode(terminated=False, truncated=True)
        continuation = dict(bot_ids=self.bot_ids, round=int(episode.rounds[-1]),
                            critic_state=episode.bootstrap_state.copy(),
                            potential=episode.bootstrap_potential, last_score_after=last_score_after,
                            last_enemy_score_after=last_enemy_score_after)
        return episode, continuation

    def _state(self, value, dim=None):
        dim = self.obs_dim if dim is None else dim
        value = np.asarray(value, dtype=np.float32)
        if value.shape != (dim,) or not np.isfinite(value).all():
            raise ValueError(f"expected finite observation [{dim}]")
        return value.copy()

    def append(self, experience):
        if self._stale or not self.collecting:
            raise ValueError("call begin_episode on a fresh buffer before append")
        required = {"round", "team", "bot_id", "state", "action", "log_prob", "reward"}
        optional = {"action_mask", "feature_mask", "critic_state", "gems", "ally_score", "next_ally_score",
                    "enemy_score", "next_enemy_score"}
        if not required <= experience.keys() or experience.keys() - required - optional:
            raise KeyError("expected round/team/bot_id/state/action/log_prob/reward; optional action_mask/feature_mask/critic_state/gems/ally_score/next_ally_score/enemy_score/next_enemy_score")
        ally_score = next_score = enemy_score = next_enemy_score = None
        if self.reward_mode == "gems" and not {"ally_score", "next_ally_score"} <= experience.keys():
            raise KeyError("gem rewards require actual ally_score and next_ally_score")
        if self.reward_mode == 'gems' and self.symmetric_gem_reward:
            if not {'enemy_score', 'next_enemy_score'} <= experience.keys():
                raise KeyError('symmetric gem rewards require actual enemy_score and next_enemy_score')
            enemy_score, next_enemy_score = float(experience['enemy_score']), float(experience['next_enemy_score'])
            if not np.isfinite([enemy_score, next_enemy_score]).all() or min(enemy_score, next_enemy_score) < 0:
                raise ValueError('opponent submitted gem counts must be finite and nonnegative')
            if self._last_enemy_score_after is not None and enemy_score != self._last_enemy_score_after:
                raise ValueError('opponent submitted score transitions must be consecutive')
        if "ally_score" in experience:
            ally_score = float(experience["ally_score"])
            if not np.isfinite(ally_score) or ally_score < 0:
                raise ValueError("submitted gem counts must be finite and nonnegative")
        if "next_ally_score" in experience:
            if ally_score is None:
                raise KeyError("next_ally_score requires ally_score")
            next_score = float(experience["next_ally_score"])
            if not np.isfinite(next_score) or next_score < 0:
                raise ValueError("submitted gem counts must be finite and nonnegative")
            if self.reward_mode == "gems" and self._last_score_after is not None and ally_score != self._last_score_after:
                raise ValueError("submitted score transitions must be consecutive; do not repeat or skip score changes")
        if self.gem_shaping_scale:
            if not {"gems", "ally_score"} <= experience.keys():
                raise KeyError("gem shaping requires the acting bot's observed gems and ally_score")
            gems, ally_score = float(experience["gems"]), float(experience["ally_score"])
            if not np.isfinite([gems, ally_score]).all() or min(gems, ally_score) < 0:
                raise ValueError("gem counts must be finite and nonnegative")
        identity = (int(experience["team"]), int(experience["bot_id"]))
        slot = self.slots[identity]
        round_number = int(experience["round"])
        if not self._rounds and self._continuation is not None and round_number != self._continuation['round'] + 1:
            raise ValueError('a continued chunk must start at the next game round')
        if self._rounds and round_number < next(reversed(self._rounds)):
            raise ValueError("rounds must be collected chronologically")
        if self._rounds and round_number > next(reversed(self._rounds)) + 1:
            raise ValueError("cannot skip a game round within an episode")
        feature_mask = np.asarray(experience.get("feature_mask", np.ones(self.obs_dim)), dtype=bool)
        if feature_mask.shape != (self.obs_dim,):
            raise ValueError("wrong feature-mask shape")
        raw_state = np.asarray(experience["state"], dtype=np.float32)
        if raw_state.shape != (self.obs_dim,):
            raise ValueError("wrong observation shape")
        state = self._state(np.where(feature_mask, raw_state, 0))
        critic_state = self._state(experience.get("critic_state", state), self.critic_obs_dim)
        raw_action = np.asarray(experience["action"]).reshape(-1)
        if not np.issubdtype(raw_action.dtype, np.integer):
            raise ValueError("macro actions must be integers")
        action = raw_action.astype(np.int64)
        mask = np.asarray(experience.get("action_mask", np.ones(self.logits_dim)), dtype=bool)
        log_prob, reward = float(experience["log_prob"]), float(experience["reward"])
        if action.shape != (self.action_dim,) or mask.shape != (self.logits_dim,):
            raise ValueError("wrong action or action-mask shape")
        if not np.isfinite([log_prob, reward]).all():
            raise ValueError("log probability and reward must be finite")
        if round_number not in self._rounds:
            n = self.num_bots
            self._rounds[round_number] = {
                "states": np.zeros((n, self.obs_dim), dtype=np.float32),
                "feature_masks": np.zeros((n, self.obs_dim), dtype=bool),
                "critic_observations": np.zeros((n, self.critic_obs_dim), dtype=np.float32),
                "actions": np.zeros((n, self.action_dim), dtype=np.int64),
                "present": np.zeros(n, dtype=bool),
                "action_masks": np.ones((n, self.logits_dim), dtype=bool),
                "log_probs": np.zeros(n, dtype=np.float32), "rewards": 0.0,
                "ally_score": None, "starting_ally_score": None, "gem_rewards": 0.0, "gem_samples": 0,
                "enemy_score": None, "starting_enemy_score": None, "enemy_gem_rewards": 0.0, "enemy_gem_samples": 0,
            }
            if self.gem_shaping_scale:
                self._rounds[round_number].update(gems=np.zeros(n, dtype=np.float64), ally_score=0.0)
        row = self._rounds[round_number]
        if row["present"][slot]:
            raise ValueError(f"duplicate action for bot {identity} in round {round_number}")
        row["states"][slot], row["actions"][slot] = state, action.copy()
        row["feature_masks"][slot] = feature_mask
        row["critic_observations"][slot] = critic_state
        row["action_masks"][slot] = mask.copy()
        row["log_probs"][slot] = log_prob
        row["present"][slot] = True
        row["rewards"] += reward
        if ally_score is not None:
            if row["starting_ally_score"] is None:
                row["starting_ally_score"] = ally_score
            row["ally_score"] = ally_score
        if next_score is not None:
            row["gem_rewards"] += next_score - ally_score
            row["gem_samples"] += 1
            self._last_score_after = next_score
        if enemy_score is not None:
            if row['starting_enemy_score'] is None:
                row['starting_enemy_score'] = enemy_score
            row['enemy_score'] = enemy_score
            row['enemy_gem_rewards'] += next_enemy_score - enemy_score
            row['enemy_gem_samples'] += 1
            self._last_enemy_score_after = next_enemy_score
        if self.gem_shaping_scale:
            row["gems"][slot] = gems
            row["ally_score"] = ally_score  # Latest genuine score snapshot in scheduling order.

    def finish_episode(self, *, terminated, truncated):
        """Seal an episode; return None if truncation retained no full rounds.

        Actor samples stay in round r; critic inputs are shifted by one round.
        A true terminal round may be partial. An incomplete truncated round is
        excluded, and its observations never enter the bootstrap state.
        """
        if not self.collecting or not self._rounds:
            raise ValueError("cannot finish an empty or closed episode")
        if not (terminated or truncated):
            raise ValueError("only completed episodes can be sealed")
        rows = list(self._rounds.values())
        rounds = list(self._rounds)
        active_count = len(self.bot_ids)
        if any(not row["present"][:active_count].all() for row in rows[:-1]):
            raise ValueError("a non-final game round is missing bot turns")
        self.last_discarded_bot_turns = 0
        if truncated and not terminated:
            if not rows[-1]["present"][:active_count].all():
                self.last_discarded_bot_turns = int(rows[-1]["present"].sum())
                rows.pop()
                rounds.pop()
            if not rows:
                self._rounds = None
                return None
        fields = ("states", "feature_masks", "critic_observations", "actions", "present", "action_masks", "log_probs", "rewards")
        data = {key: np.asarray([row[key] for row in rows]) for key in fields}
        joined = merge_observations(data["critic_observations"], data["present"])
        # No current-round observations or current-round participation flags
        # enter that round's value baseline. The first baseline has no history.
        critic_states = np.zeros_like(joined)
        critic_states[1:] = joined[:-1]
        bootstrap_state = joined[-1].copy() if truncated and not terminated else None
        environment_rewards = data["rewards"].copy()
        shaping_rewards = np.zeros(len(rows), dtype=np.float64)
        state_potentials = np.zeros(len(rows), dtype=np.float64)
        bootstrap_potential = 0.0
        banked_gems = (np.asarray([row["ally_score"] for row in rows], dtype=np.float64)
                       if all(row["ally_score"] is not None for row in rows) else None)
        gem_rewards = (np.asarray([row["gem_rewards"] for row in rows], dtype=np.float64)
                       if all(row["gem_samples"] == int(row["present"].sum()) for row in rows) else None)
        starting_banked_gems = (np.asarray([row["starting_ally_score"] for row in rows], dtype=np.float64)
                               if all(row["starting_ally_score"] is not None for row in rows) else None)
        opponent_banked_gems = (np.asarray([row['enemy_score'] for row in rows], dtype=np.float64)
                               if all(row['enemy_score'] is not None for row in rows) else None)
        opponent_gem_rewards = (np.asarray([row['enemy_gem_rewards'] for row in rows], dtype=np.float64)
                                if all(row['enemy_gem_samples'] == int(row['present'].sum()) for row in rows) else None)
        starting_opponent_banked_gems = (np.asarray([row['starting_enemy_score'] for row in rows], dtype=np.float64)
                                        if all(row['starting_enemy_score'] is not None for row in rows) else None)
        if self.reward_mode == "gems":
            if gem_rewards is None or banked_gems is None:
                raise ValueError("missing actual gem score transitions")
            data["rewards"] = self.gem_reward_scale * capped_gem_changes(starting_banked_gems, gem_rewards, self.winning_gems)
            if self.symmetric_gem_reward:
                if opponent_gem_rewards is None or starting_opponent_banked_gems is None:
                    raise ValueError('missing actual opponent gem score transitions')
                data['rewards'] -= self.gem_reward_scale * capped_gem_changes(
                    starting_opponent_banked_gems, opponent_gem_rewards, self.winning_gems)
            # Score context has the same previous-round lag as the joined views.
            # It never enters the actor, and is not a potential shaping reward.
            score_context = np.zeros(len(rows), dtype=np.float32)
            score_context[1:] = self.gem_reward_scale * banked_gems[:-1]
            critic_states = np.concatenate((critic_states, score_context[:, None]), axis=-1)
            if bootstrap_state is not None:
                bootstrap_state = np.append(bootstrap_state, np.float32(self.gem_reward_scale * banked_gems[-1])).astype(np.float32)
        elif self.gem_shaping_scale:
            observed = self.gem_shaping_scale * np.asarray([
                row["ally_score"] + row["gems"].sum() for row in rows], dtype=np.float64)
            # Phi at a round's start uses the same previous-round history as V.
            # Terminal Phi is zero. Truncation is an ordinary bootstrap boundary.
            state_potentials[1:] = observed[:-1]
            if self._continuation is not None:
                state_potentials[0] = self._continuation['potential']
            next_potentials = observed.copy()
            if terminated:
                next_potentials[-1] = 0.0
            else:
                bootstrap_potential = float(observed[-1])
            shaping_rewards = self.gamma * next_potentials - state_potentials
            data["rewards"] = environment_rewards + shaping_rewards
            # Expose Phi to the critic so it can estimate the shaped return;
            # the actor's nine-field input is unchanged.
            critic_states = np.concatenate((critic_states, state_potentials[:, None].astype(np.float32)), axis=-1)
            if bootstrap_state is not None:
                bootstrap_state = np.append(bootstrap_state, np.float32(bootstrap_potential)).astype(np.float32)
        if self._continuation is not None:
            critic_states[0] = self._continuation['critic_state']
        episode = Episode(
            bot_ids=self.bot_ids,
            rounds=np.asarray(rounds, dtype=np.int64), **data,
            critic_states=critic_states,
            terminated=bool(terminated), truncated=bool(truncated),
            bootstrap_state=bootstrap_state,
            environment_rewards=environment_rewards, shaping_rewards=shaping_rewards,
            state_potentials=state_potentials, bootstrap_potential=bootstrap_potential,
            reward_mode=self.reward_mode, gem_rewards=gem_rewards, banked_gems=banked_gems,
            starting_banked_gems=starting_banked_gems,
            symmetric_gem_reward=self.symmetric_gem_reward,
            opponent_gem_rewards=opponent_gem_rewards, opponent_banked_gems=opponent_banked_gems,
            starting_opponent_banked_gems=starting_opponent_banked_gems,
        )
        self.episodes.append(episode)
        self._rounds = None
        return episode

    def __len__(self):
        return sum(len(episode.rounds) for episode in self.episodes)


def compute_gaes(rewards, values, next_values, terminated, truncated,
                 gamma=0.9995, gae_lambda=0.9995):
    """Bootstrap at truncation, but stop GAE traces at every episode boundary."""
    advantages = torch.zeros_like(rewards)
    gae = torch.zeros_like(rewards[0])
    for t in reversed(range(len(rewards))):
        bootstrap = (~terminated[t].bool()).to(rewards.dtype)
        continuation = (~(terminated[t].bool() | truncated[t].bool())).to(rewards.dtype)
        delta = rewards[t] + gamma * next_values[t] * bootstrap - values[t]
        gae = delta + gamma * gae_lambda * continuation * gae
        advantages[t] = gae
    return advantages, advantages + values


@dataclass
class TrainStepResult:
    succeeded: bool
    actor_loss: float | None = None
    critic_loss: float | None = None
    entropy: float | None = None
    gradient_snr: float | None = None
    gradient_snr_debiased: float | None = None
    gradient_noise_norm: float | None = None
    gradient_segments: int = 0
    actor_grad_norm: float | None = None
    joint_kl: float | None = None
    post_normalization_joint_kl: float | None = None
    clip_fraction: float | None = None
    value_explained_variance: float | None = None
    value_bias: float | None = None
    actor_steps: int = 0
    actor_backtracks: int = 0
    actor_rank_loss: float | None = None
    critic_rank_loss: float | None = None
    actor_projected_entropy_rank: float | None = None
    actor_hidden_entropy_rank: float | None = None
    critic_projected_entropy_rank: float | None = None
    critic_hidden_entropy_rank: float | None = None
    normalization_update_fraction: float = 0.0
    episodes: int = 0
    critic_steps: int = 0


class ActorPolicy(nn.Module):
    """Shared categorical inference for the trainer and its frozen actor copy."""

    def forward(self, x, feature_mask=None):
        """Actor only; never evaluates the critic."""
        x = torch.as_tensor(x, dtype=torch.float32, device=self.device)
        if x.shape[-1] != self.obs_dim:
            raise ValueError("actor requires a single bot's local feature vector")
        return self.actor(x, feature_mask)

    def active_action_mask(self, device=None):
        active = [value in self.active_macro_ids for value in self.macro_ids] + [True] * sum(self.nvec[1:])
        return torch.tensor(active, dtype=torch.bool, device=self.device if device is None else device)

    def action_distribution(self, actor_output, action_mask=None):
        if action_mask is None:
            mask = torch.ones_like(actor_output, dtype=torch.bool)
        else:
            mask = torch.as_tensor(action_mask, dtype=torch.bool, device=self.device)
            mask = torch.broadcast_to(mask, actor_output.shape)
        mask = mask & self.active_action_mask(actor_output.device)
        heads = []
        for logits, eligible in zip(actor_output.split(self.nvec, dim=-1), mask.split(self.nvec, dim=-1)):
            if not eligible.any(dim=-1).all():
                raise ValueError("each categorical head needs an eligible action")
            heads.append(Categorical(logits=logits.masked_fill(~eligible, -torch.inf)))
        return heads

    def _sample(self, logits, action_mask=None, deterministic=False):
        heads = self.action_distribution(logits, action_mask)
        indices = torch.stack([head.logits.argmax(-1) if deterministic else head.sample()
                               for head in heads], dim=-1)
        log_probs = torch.stack([head.log_prob(indices[..., i]) for i, head in enumerate(heads)], -1).sum(-1)
        actions = indices + self.action_starts
        if self.is_discrete:
            actions = actions.squeeze(-1)
        else:
            actions = actions.reshape(*actions.shape[:-1], *self.action_space.shape)
        return actions, log_probs

    @torch.no_grad()
    def take_action(self, x, action_mask=None, feature_mask=None):
        """Returns (action, log_prob), with one actor forward and no values."""
        return self._sample(self(x, feature_mask), action_mask)

    @torch.no_grad()
    def predict(self, obs, deterministic=True, action_mask=None, feature_mask=None):
        actions, _ = self._sample(self(obs, feature_mask), action_mask, deterministic)
        return actions.cpu().numpy(), None


class PPOAgent(ActorPolicy):
    def __init__(self, obs_dim, hidden_dim, out, device, actor_lr=3e-4,
                 critic_lr=1e-3, lr_decay=1.0, n_steps=None, epochs=8,
                 batch_size=64, eps=0.2, ent_coeff=0.0, policy_kl_coeff=0.0,
                 reference_actor=None, clipnorm=1, gamma=0.9995, gae_lambda=0.9995,
                 sequential=False, action_space=None, initial_log_std=-0.5,
                 *, num_bots=1, critic_obs_dim=None, gem_shaping_scale=0.0,
                 shaping_gamma=None, reward_mode="win-loss-shaping", gem_reward_scale=0.001, winning_gems=1000,
                 macro_ids=None, embedding_dim=None, active_macro_ids=None, action_revision=0,
                 input_projector=True, feature_ids=None, active_feature_ids=None,
                 backbone_input_dim=None, input_embedding_dim=None, projection_epsilon=1.0,
                 normalization_min_std=1e-6, feature_revision=0, input_gating=True,
                 min_lr_factor=0.1, normalization_frozen=True, critic_feature_ids=None,
                 critic_input_projector=True, critic_backbone_input_dim=48,
                 critic_input_embedding_dim=None, critic_input_feature_ids=None, critic_input_gating=None,
                 input_symlog=False, normalization_half_life=None, critic_normalization_half_life=None,
                 actor_full_batch=None, target_kl=0.01, actor_batches=None,
                 actor_rank_coeff=0.0, critic_rank_coeff=0.0, symmetric_gem_reward=False,
                 n_episodes=None, minibatch_episodes=16, microbatch_episodes=1):
        super().__init__()
        if sequential:
            raise ValueError("this implementation accepts flat feature vectors")
        if action_space is None:
            action_space = spaces.Discrete(out)
        if isinstance(action_space, spaces.Discrete):
            nvec, starts = [action_space.n], [action_space.start]
            self.is_discrete = True
        elif isinstance(action_space, spaces.MultiDiscrete):
            nvec = action_space.nvec.reshape(-1).tolist()
            starts = action_space.start.reshape(-1).tolist()
            self.is_discrete = False
        else:
            raise ValueError("round PPO requires Discrete or MultiDiscrete macro actions")
        if out != sum(nvec):
            raise ValueError(f"out must be sum(nvec)={sum(nvec)} categorical logits")
        from episode_batches import validate_episode_counts
        validate_episode_counts(minibatch_episodes, microbatch_episodes)
        # Explicit n_steps retains the legacy round-based API/checkpoints.
        if n_steps is None and n_episodes is None:
            n_episodes = 64
        if n_episodes is not None and (not isinstance(n_episodes, (int, np.integer)) or n_episodes < 1):
            raise ValueError('n_episodes must be a positive integer or None')
        self.n_episodes = n_episodes
        self.minibatch_episodes, self.microbatch_episodes = minibatch_episodes, microbatch_episodes
        n_steps = 8192 if n_steps is None else n_steps
        if min(obs_dim, num_bots, n_steps, epochs, batch_size) < 1:
            raise ValueError("dimensions and training counts must be positive")
        self.obs_dim, self.num_bots = int(obs_dim), int(num_bots)
        self.critic_obs_dim = self.obs_dim if critic_obs_dim is None else int(critic_obs_dim)
        if self.critic_obs_dim < 1:
            raise ValueError("critic observation dimension must be positive")
        self.critic_feature_ids = None if critic_feature_ids is None else _macro_ids(critic_feature_ids)
        if self.critic_feature_ids is not None and len(self.critic_feature_ids) != self.critic_obs_dim:
            raise ValueError("critic feature IDs must match the critic observation dimension")
        if not 0 < lr_decay <= 1 or not 0 < min_lr_factor <= 1:
            raise ValueError("learning-rate decay and minimum factor must be in (0, 1]")
        if any(not math.isfinite(rate) or rate <= 0 for rate in (actor_lr, critic_lr)):
            raise ValueError("learning rates must be finite and positive")
        self.min_lr_factor = float(min_lr_factor)
        self.normalization_frozen = bool(normalization_frozen)
        if target_kl is not None and (not math.isfinite(target_kl) or target_kl <= 0):
            raise ValueError('target_kl must be positive and finite, or None')
        # New agents use four balanced actor batches. Preserve explicit legacy
        # full/minibatch settings when restoring checkpoints predating this knob.
        if actor_batches is None:
            actor_batches = 4 if actor_full_batch is None else (1 if actor_full_batch else 0)
        if not isinstance(actor_batches, (int, np.integer)) or actor_batches < 0:
            raise ValueError('actor_batches must be a nonnegative integer')
        self.actor_batches, self.target_kl = int(actor_batches), target_kl
        if any(not math.isfinite(value) or value < 0 for value in (actor_rank_coeff, critic_rank_coeff)):
            raise ValueError('rank regularization coefficients must be finite and nonnegative')
        self.actor_rank_coeff, self.critic_rank_coeff = float(actor_rank_coeff), float(critic_rank_coeff)
        self.input_symlog = bool(input_symlog)
        self.normalization_half_life = normalization_half_life
        self.critic_normalization_half_life = (normalization_half_life if critic_normalization_half_life is None
                                               else critic_normalization_half_life)
        if not np.isfinite(gem_shaping_scale) or gem_shaping_scale < 0:
            raise ValueError("gem_shaping_scale must be finite and nonnegative")
        self.gem_shaping_scale = float(gem_shaping_scale)
        if reward_mode not in ("gems", "win-loss-shaping"):
            raise ValueError("reward_mode must be gems or win-loss-shaping")
        if not np.isfinite(gem_reward_scale) or gem_reward_scale <= 0:
            raise ValueError("gem_reward_scale must be finite and positive")
        self.reward_mode, self.gem_reward_scale = reward_mode, float(gem_reward_scale)
        self.symmetric_gem_reward = bool(symmetric_gem_reward)
        if isinstance(winning_gems, bool) or not isinstance(winning_gems, (int, np.integer)) or winning_gems < 1:
            raise ValueError("winning_gems must be a positive integer")
        self.winning_gems = int(winning_gems)
        effective_shaping = self.gem_shaping_scale if reward_mode == "win-loss-shaping" else 0.0
        if shaping_gamma is not None and not 0 < shaping_gamma <= 1:
            raise ValueError("shaping_gamma must be in (0, 1] or None for shared returns")
        self.shaping_gamma = float(shaping_gamma) if shaping_gamma is not None else None
        self.critic_dim = self.num_bots * (self.critic_obs_dim + 1) + int(reward_mode == "gems" or effective_shaping > 0)
        self.nvec = tuple(int(n) for n in nvec)
        self.action_space = action_space
        self.register_buffer("action_starts", torch.tensor(starts, dtype=torch.long))
        self.embedding_dim = int(hidden_dim if embedding_dim is None else embedding_dim)
        ids = _macro_ids(macro_ids if macro_ids is not None else [f"macro:{i}" for i in range(self.nvec[0])])
        if len(ids) != self.nvec[0]:
            raise ValueError("macro_ids must match the first categorical head")
        self.use_input_projector = bool(input_projector)
        self.input_gating = self.use_input_projector and bool(input_gating)
        self.backbone_input_dim = int(self.obs_dim if backbone_input_dim is None else backbone_input_dim)
        self.input_embedding_dim = int(hidden_dim if input_embedding_dim is None else input_embedding_dim)
        self.critic_input_projector = bool(critic_input_projector)
        self.critic_backbone_input_dim = int(critic_backbone_input_dim)
        self.critic_input_embedding_dim = int(hidden_dim if critic_input_embedding_dim is None else critic_input_embedding_dim)
        self.critic_input_gating = bool(input_gating if critic_input_gating is None else critic_input_gating)
        if min(self.critic_backbone_input_dim, self.critic_input_embedding_dim) < 1:
            raise ValueError("critic projection dimensions must be positive")
        self.projection_epsilon, self.normalization_min_std = float(projection_epsilon), float(normalization_min_std)
        features = _macro_ids(feature_ids if feature_ids is not None else [f"feature:{i}" for i in range(self.obs_dim)])
        active_features = features if active_feature_ids is None else _macro_ids(active_feature_ids)
        if len(active_features) != self.obs_dim or not set(active_features) <= set(features):
            raise ValueError("observation dimension/order must match the active feature registry")
        self._legacy_feature_ids = features
        if not self.use_input_projector and (active_features != features or self.backbone_input_dim != self.obs_dim):
            raise ValueError("feature selection/projection dimensions require the input projector")
        input_adapter = InputEmbeddingProjector(features, self.backbone_input_dim, self.input_embedding_dim,
            active_features=active_features, projection_epsilon=self.projection_epsilon,
            normalization_min_std=self.normalization_min_std, input_gating=self.input_gating,
            input_symlog=self.input_symlog, normalization_half_life=self.normalization_half_life) if self.use_input_projector else None
        self.actor = MacroActor(self.backbone_input_dim, hidden_dim, self.embedding_dim, ids, sum(self.nvec[1:]),
                                input_projector=input_adapter)
        self.feature_revision = int(feature_revision)
        active = ids if active_macro_ids is None else _macro_ids(active_macro_ids)
        if not set(active) <= set(ids):
            raise ValueError("active macro IDs must belong to the registry")
        self._active_macro_ids = tuple(value for value in ids if value in active)
        self.action_revision = int(action_revision)
        self._rollout_buffers = weakref.WeakSet()
        def value_network():
            if not self.critic_input_projector:
                return MLP(self.critic_dim, hidden_dim, 1)
            return ProjectedCritic(self.critic_scalar_feature_ids, hidden_dim,
                self.critic_backbone_input_dim, self.critic_input_embedding_dim,
                num_bots=self.num_bots, local_dim=self.critic_obs_dim,
                registry=critic_input_feature_ids, projection_epsilon=self.projection_epsilon,
                normalization_min_std=self.normalization_min_std, input_gating=self.critic_input_gating,
                input_symlog=self.input_symlog, normalization_half_life=self.critic_normalization_half_life)
        self.critic = value_network()
        self.shaping_critic = None
        if reward_mode == "gems":
            nn.init.zeros_(self.critic.layers[-1].weight)
            nn.init.zeros_(self.critic.layers[-1].bias)
        if effective_shaping and self.shaping_gamma is not None:
            self.shaping_critic = value_network()
            # Newly introduced value stream starts at zero, including upgrades
            # from checkpoints that contain only the original critic.
            nn.init.zeros_(self.shaping_critic.layers[-1].weight)
            nn.init.zeros_(self.shaping_critic.layers[-1].bias)
        self.device = torch.device(device)
        self.to(self.device)
        self.actor_optim = optim.Adam(self.actor.parameters(), lr=actor_lr)
        self.critic_optim = optim.Adam(self.critic.parameters(), lr=critic_lr)
        self.actor_lr_scheduler = optim.lr_scheduler.ExponentialLR(self.actor_optim, gamma=lr_decay)
        self.critic_lr_scheduler = optim.lr_scheduler.ExponentialLR(self.critic_optim, gamma=lr_decay)
        self.shaping_critic_optim = self.shaping_lr_scheduler = None
        if self.shaping_critic is not None:
            self.shaping_critic_optim = optim.Adam(self.shaping_critic.parameters(), lr=critic_lr)
            self.shaping_lr_scheduler = optim.lr_scheduler.ExponentialLR(self.shaping_critic_optim, gamma=lr_decay)
        self.n_steps, self.epochs, self.batch_size = n_steps, epochs, batch_size
        self.eps, self.ent_coeff, self.policy_kl_coeff = eps, ent_coeff, policy_kl_coeff
        self.reference_actor = reference_actor
        if reference_actor is not None:
            reference_actor.to(self.device).eval()
        self.clipnorm, self.gamma, self.gae_lambda = clipnorm, gamma, gae_lambda

    def create_inference_policy(self, device="cpu"):
        """Copy only the actor for rollout collection; refresh between PPO updates."""
        return InferencePolicy(self, device)

    @property
    def macro_ids(self):
        return self.actor.projector.macro_map

    @property
    def actor_full_batch(self):
        """Compatibility alias; actor_batches controls effective batch size."""
        return self.actor_batches == 1

    @actor_full_batch.setter
    def actor_full_batch(self, value):
        self.actor_batches = 1 if value else 0

    @property
    def active_macro_ids(self):
        return self._active_macro_ids

    def macro_action(self, macro_id):
        """Environment label for a stable macro ID in the first head."""
        return self.macro_ids.index(macro_id) + int(self.action_starts[0])

    @property
    def feature_ids(self):
        adapter = self.actor.input_projector
        return adapter.feature_map if adapter is not None else self._legacy_feature_ids

    @property
    def active_feature_ids(self):
        adapter = self.actor.input_projector
        return adapter.active_features if adapter is not None else self._legacy_feature_ids

    def _require_feature_boundary(self):
        if not self.use_input_projector:
            raise ValueError("feature changes require an agent constructed with input_projector=True")
        if any(not buffer._stale and (buffer.collecting or buffer.episodes) for buffer in self._rollout_buffers):
            raise ValueError("change features/statistics only after consuming all pending rollouts, between episodes")
        if self.reference_actor is not None:
            raise ValueError("replace/clear the reference actor before changing its input features/statistics")

    def _changed_features(self):
        self.feature_revision += 1
        self.obs_dim = len(self.active_feature_ids)
        for buffer in self._rollout_buffers:
            buffer._stale = True

    def add_feature(self, featurepath, *, embedding=None):
        """Add a scalar channel, preserving backbone, queries and Adam moments."""
        self._require_feature_boundary()
        index = self.actor.input_projector.add_feature(featurepath, optimizer=self.actor_optim, embedding=embedding)
        self._changed_features()
        return index

    def set_active_features(self, feature_ids):
        ids = _macro_ids(feature_ids)
        if ids == self.active_feature_ids:
            return
        self._require_feature_boundary()
        self.actor.input_projector.set_active_features(ids)
        self._changed_features()

    def update_input_normalization(self, samples, feature_mask=None):
        """Explicit calibration between rollouts; frozen statistics stay fixed in PPO."""
        self._require_feature_boundary()
        self.actor.input_projector.update_normalization(samples, feature_mask)
        self._changed_features()

    def widen_input_projector(self, width):
        """Add adapter outputs with zero backbone connections; keep the old policy."""
        self._require_feature_boundary()
        if not isinstance(width, int) or width < self.backbone_input_dim:
            raise ValueError("projection width must be an integer at least its current width")
        if width == self.backbone_input_dim:
            return
        adapter, old_width = self.actor.input_projector, self.backbone_input_dim
        extra = width - old_width
        for name in ("query_matrix", "query_matrix_gate", "gate_bias"):
            old = getattr(adapter, name)
            if old is None:
                continue
            shape = (extra, *old.shape[1:])
            rows = old.new_zeros(shape)
            if name == "query_matrix":
                nn.init.normal_(rows, std=1 / math.sqrt(adapter.embedding_dim))
            new = nn.Parameter(torch.cat((old.detach(), rows)), requires_grad=old.requires_grad)
            setattr(adapter, name, new)
            _replace_optimizer_parameter(self.actor_optim, old, new,
                lambda value, rows=rows: torch.cat((value, torch.zeros_like(rows))))
        if adapter.gate_offsets is not None:
            adapter.gate_offsets = torch.cat((adapter.gate_offsets, adapter.gate_offsets.new_zeros(len(adapter.feature_map), extra)), -1)
        layer = self.actor.layers[0]
        old = layer.weight
        new = nn.Parameter(torch.cat((old.detach(), old.new_zeros(layer.out_features, extra)), -1),
                           requires_grad=old.requires_grad)
        layer.weight, layer.in_features = new, width
        _replace_optimizer_parameter(self.actor_optim, old, new,
            lambda value: torch.cat((value, value.new_zeros(layer.out_features, extra)), -1))
        adapter.output_dimensionality = self.backbone_input_dim = width
        self.actor._clear_inference_projection()
        self._changed_features()

    def set_critic_features(self, feature_ids):
        """Remap each bot's first-layer columns by name; new columns start at zero."""
        ids = _macro_ids(feature_ids)
        if ids == self.critic_feature_ids:
            return
        self._require_macro_boundary()
        if self.critic_feature_ids is None:
            raise ValueError("name the existing critic features before changing their layout")
        old_ids, old_dim = self.critic_feature_ids, self.critic_obs_dim
        columns = [(bot * old_dim + old_ids.index(name), bot * len(ids) + index)
                   for bot in range(self.num_bots) for index, name in enumerate(ids) if name in old_ids]
        old_tail, new_tail = self.num_bots * old_dim, self.num_bots * len(ids)
        columns += [(index, new_tail + index - old_tail) for index in range(old_tail, self.critic_dim)]
        new_dim = self.critic_dim + self.num_bots * (len(ids) - old_dim)
        if self.critic_input_projector:
            self.critic_obs_dim, self.critic_dim, self.critic_feature_ids = len(ids), new_dim, ids
            for network, optimizer in ((self.critic, self.critic_optim), (self.shaping_critic, self.shaping_critic_optim)):
                if network is not None:
                    network.set_features(self.critic_scalar_feature_ids, len(ids), optimizer)
            for buffer in self._rollout_buffers:
                buffer._stale = True
            return
        def remap(value):
            result = value.new_zeros(value.shape[0], new_dim)
            for source, destination in columns:
                result[:, destination] = value[:, source]
            return result
        for network, optimizer in ((self.critic, self.critic_optim), (self.shaping_critic, self.shaping_critic_optim)):
            if network is None:
                continue
            layer, old = network.layers[0], network.layers[0].weight
            new = nn.Parameter(remap(old.detach()), requires_grad=old.requires_grad)
            layer.weight, layer.in_features = new, new_dim
            _replace_optimizer_parameter(optimizer, old, new, remap)
        self.critic_obs_dim, self.critic_dim, self.critic_feature_ids = len(ids), new_dim, ids
        for buffer in self._rollout_buffers:
            buffer._stale = True

    @property
    def critic_scalar_feature_ids(self):
        local = self.critic_feature_ids or tuple(f"feature:{i}" for i in range(self.critic_obs_dim))
        ids = tuple(f"observation:{slot}:{name}" for slot in range(self.num_bots) for name in local)
        ids += tuple(f"presence:{slot}" for slot in range(self.num_bots))
        if self.reward_mode == "gems":
            ids += ("context:banked_score",)
        elif self.gem_shaping_scale:
            ids += ("context:potential",)
        return ids

    def enable_critic_input_projector(self):
        """Upgrade a raw value MLP; preserve the actor and its optimizer exactly."""
        if self.critic_input_projector:
            return False
        if any(not buffer._stale and buffer.collecting for buffer in self._rollout_buffers):
            raise ValueError("upgrade critic between episodes")
        hidden = self.critic.layers[0].out_features
        for name in ("critic", "shaping_critic"):
            old = getattr(self, name)
            if old is None:
                continue
            optimizer_name = name + "_optim"
            scheduler_name = "critic_lr_scheduler" if name == "critic" else "shaping_lr_scheduler"
            old_optimizer, old_scheduler = getattr(self, optimizer_name), getattr(self, scheduler_name)
            network = ProjectedCritic(self.critic_scalar_feature_ids, hidden,
                self.critic_backbone_input_dim, self.critic_input_embedding_dim,
                num_bots=self.num_bots, local_dim=self.critic_obs_dim,
                projection_epsilon=self.projection_epsilon,
                normalization_min_std=self.normalization_min_std, input_gating=self.critic_input_gating,
                input_symlog=self.input_symlog, normalization_half_life=self.critic_normalization_half_life).to(self.device)
            nn.init.zeros_(network.layers[-1].weight)
            nn.init.zeros_(network.layers[-1].bias)
            optimizer = optim.Adam(network.parameters(), lr=old_optimizer.param_groups[0]["lr"])
            optimizer.param_groups[0]["initial_lr"] = old_scheduler.base_lrs[0]
            scheduler = optim.lr_scheduler.ExponentialLR(optimizer, gamma=old_scheduler.gamma)
            scheduler.load_state_dict(old_scheduler.state_dict())
            setattr(self, name, network)
            setattr(self, optimizer_name, optimizer)
            setattr(self, scheduler_name, scheduler)
        self.critic_input_projector = True
        return True

    def enable_input_projector(self, *, input_embedding_dim=None, projection_epsilon=1.0, normalization_min_std=1e-6,
                               input_gating=True):
        """Explicitly attach an adapter to a legacy actor for subsequent retraining."""
        if self.use_input_projector:
            raise ValueError("input projector is already enabled")
        self._require_macro_boundary()
        width = self.input_embedding_dim if input_embedding_dim is None else int(input_embedding_dim)
        adapter = InputEmbeddingProjector(self.feature_ids, self.actor.layers[0].in_features, width,
                                         projection_epsilon=projection_epsilon, normalization_min_std=normalization_min_std,
                                         input_gating=input_gating, input_symlog=self.input_symlog,
                                         normalization_half_life=self.normalization_half_life).to(self.device)
        self.actor.input_projector = adapter
        self.actor_optim.param_groups[0]["params"].extend(adapter.parameters())
        self.use_input_projector = True
        self.input_gating = adapter.input_gating
        self.input_embedding_dim, self.backbone_input_dim = width, adapter.output_dimensionality
        self.projection_epsilon, self.normalization_min_std = adapter.projection_epsilon, adapter.normalization_min_std
        self._changed_features()

    def enable_input_gating(self):
        """Enable gates on an older adapter for retraining, keeping existing Adam state."""
        self._require_feature_boundary()
        if len(self.actor_optim.param_groups) != 1:
            raise ValueError("gating upgrade requires the original single actor optimizer group")
        self.actor.input_projector.enable_gating()
        self.input_gating = True
        # Parent gate parameters precede the embedding child in named_parameters.
        # Match constructor order for checkpoint loading while retaining state
        # keyed by the original Parameter objects.
        self.actor_optim.param_groups[0]["params"] = list(self.actor.parameters())
        self._changed_features()

    def _require_macro_boundary(self):
        if any(not buffer._stale and (buffer.collecting or buffer.episodes) for buffer in self._rollout_buffers):
            raise ValueError("change macros only after consuming all pending rollouts, between episodes")
        if self.reference_actor is not None:
            raise ValueError("replace/clear the reference actor before changing its macro vocabulary")

    def _changed_macros(self):
        self.action_revision += 1
        for buffer in self._rollout_buffers:
            buffer._stale = True

    def add_macro(self, macropath, *, embedding=None, bias=0.0):
        """Append a macro without resetting the backbone, fixed heads or Adam."""
        self._require_macro_boundary()
        index = self.actor.projector.add_macro(macropath, optimizer=self.actor_optim, embedding=embedding, bias=bias)
        self.nvec = (self.nvec[0] + 1, *self.nvec[1:])
        if self.is_discrete:
            self.action_space = spaces.Discrete(self.nvec[0], start=int(self.action_starts[0]))
        else:
            shape = self.action_space.shape
            self.action_space = spaces.MultiDiscrete(np.asarray(self.nvec).reshape(shape),
                                                     start=self.action_starts.cpu().numpy().reshape(shape))
        self._active_macro_ids += (macropath,)
        self._changed_macros()
        return index + int(self.action_starts[0])

    def set_active_macros(self, macro_ids):
        """Disable/reactivate choices without removing rows or changing IDs."""
        active = _macro_ids(macro_ids)
        if not set(active) <= set(self.macro_ids):
            raise ValueError("active macro IDs must belong to the registry")
        ordered = tuple(value for value in self.macro_ids if value in active)
        if ordered == self.active_macro_ids:
            return
        self._require_macro_boundary()
        self._active_macro_ids = ordered
        self._changed_macros()

    def validate_buffer_schema(self, buffer):
        if buffer.feature_revision is not None and buffer.feature_revision != self.feature_revision:
            raise ValueError("rollout feature/normalization revision does not match agent")
        if buffer.feature_ids is not None and buffer.feature_ids != self.active_feature_ids:
            raise ValueError("rollout feature IDs/order do not match agent")
        if buffer.feature_revision is None and self.feature_revision:
            raise ValueError("use create_rollout_buffer after changing features/normalization")
        if buffer.action_revision is not None and buffer.action_revision != self.action_revision:
            raise ValueError("rollout macro vocabulary/activation revision does not match agent")
        if buffer.macro_ids is not None and buffer.macro_ids != self.macro_ids:
            raise ValueError("rollout macro IDs/order do not match agent")
        if buffer.action_revision is None and self.action_revision:
            raise ValueError("use create_rollout_buffer after changing the macro vocabulary")
        effective_shaping = self.gem_shaping_scale if self.reward_mode == "win-loss-shaping" else 0.0
        expected = dict(bot_capacity=self.num_bots, observation_dim=self.obs_dim,
                        action_dim=len(self.nvec), logits_dim=sum(self.nvec),
                        critic_observation_dim=self.critic_obs_dim,
                        critic_feature_ids=self.critic_feature_ids,
                        gem_shaping_scale=effective_shaping,
                        potential_gamma=self.gamma if effective_shaping else None,
                        reward_mode=self.reward_mode,
                        gem_reward_scale=self.gem_reward_scale if self.reward_mode == "gems" else None,
                        winning_gems=self.winning_gems if self.reward_mode == "gems" else None,
                        symmetric_gem_reward=self.symmetric_gem_reward if self.reward_mode == "gems" else None)
        differences = [f"{key}: buffer={buffer.schema[key]!r}, agent={value!r}"
                       for key, value in expected.items() if buffer.schema[key] != value]
        if differences:
            raise ValueError("buffer schema does not match agent: " + "; ".join(differences))

    def create_rollout_buffer(self, bot_ids):
        """Build every fresh buffer from this agent's schema, and validate early."""
        buffer = RolloutBuffer(bot_ids, self.obs_dim, len(self.nvec), sum(self.nvec),
                               critic_obs_dim=self.critic_obs_dim,
                               gem_shaping_scale=self.gem_shaping_scale, gamma=self.gamma,
                               num_bots=self.num_bots, reward_mode=self.reward_mode,
                               gem_reward_scale=self.gem_reward_scale, winning_gems=self.winning_gems, macro_ids=self.macro_ids,
                               symmetric_gem_reward=self.symmetric_gem_reward,
                               action_revision=self.action_revision, feature_ids=self.active_feature_ids,
                               feature_revision=self.feature_revision, critic_feature_ids=self.critic_feature_ids)
        self._rollout_buffers.add(buffer)
        self.validate_buffer_schema(buffer)
        return buffer

    def joint_action_statistics(self, states, actions, present, action_masks, feature_masks=None):
        """Evaluate participating bots locally, then sum statistics by round."""
        round_indices = present.nonzero(as_tuple=True)[0]
        heads = self.action_distribution(self(states[present], feature_masks[present] if feature_masks is not None else None), action_masks[present])
        indices = actions[present] - self.action_starts
        local_logs = torch.stack([head.log_prob(indices[:, i]) for i, head in enumerate(heads)], -1).sum(-1)
        local_entropy = torch.stack([head.entropy() for head in heads], -1).sum(-1)
        logs = torch.zeros(len(states), device=self.device).index_add(0, round_indices, local_logs)
        entropy = torch.zeros_like(logs).index_add(0, round_indices, local_entropy)
        joint_kl = torch.zeros_like(logs)
        if self.reference_actor is not None and self.policy_kl_coeff > 0:
            with torch.no_grad():
                reference_masks = feature_masks[present] if feature_masks is not None else None
                if reference_masks is not None and not bool(reference_masks.all()):
                    reference_logits = self.reference_actor(states[present], feature_mask=reference_masks)
                else:
                    reference_logits = self.reference_actor(states[present])
                reference = self.action_distribution(reference_logits, action_masks[present])
            local_kl = torch.stack([kl_divergence(head, ref) for head, ref in zip(heads, reference)], -1).sum(-1)
            joint_kl = joint_kl.index_add(0, round_indices, local_kl)
        return logs, entropy, joint_kl

    @torch.no_grad()
    def prepare_rollout(self, buffer):
        """Batch-evaluate centralized baselines AFTER collection; fix GAE targets."""
        if buffer._stale or buffer.collecting or not buffer.episodes:
            raise ValueError("need a fresh buffer containing completed episodes or sealed rollout chunks")
        self.validate_buffer_schema(buffer)
        for episode in buffer.episodes:
            if episode.reward_mode != self.reward_mode:
                raise ValueError("episode reward mode does not match agent; start a fresh rollout when switching objectives")
            if self.reward_mode == 'gems' and episode.symmetric_gem_reward != self.symmetric_gem_reward:
                raise ValueError('episode gem reward symmetry does not match agent; collect a fresh rollout')
            if episode.critic_states.shape != (len(episode.rounds), self.critic_dim):
                raise ValueError(f"critic input shape {episode.critic_states.shape} does not match "
                                 f"({len(episode.rounds)}, {self.critic_dim})")
        arrays = {key: np.concatenate([getattr(ep, key) for ep in buffer.episodes])
                  for key in ("states", "actions", "present", "action_masks", "critic_states", "rewards",
                              "environment_rewards", "shaping_rewards")}
        data = {key: torch.as_tensor(value, device=self.device) for key, value in arrays.items()}
        data["feature_masks"] = torch.as_tensor(np.concatenate([
            ep.feature_masks if ep.feature_masks is not None else np.ones_like(ep.states, dtype=bool)
            for ep in buffer.episodes]), device=self.device)
        data["rewards"] = data["rewards"].float()
        data["old_log_probs"] = torch.as_tensor(np.concatenate([ep.joint_log_probs for ep in buffer.episodes]), device=self.device)
        bootstraps = [ep.bootstrap_state for ep in buffer.episodes if ep.bootstrap_state is not None]
        critic_inputs = data["critic_states"]
        if bootstraps:
            critic_inputs = torch.cat((critic_inputs, torch.as_tensor(np.stack(bootstraps), device=self.device)))
        for network in (self.critic, self.shaping_critic):
            calibrate = getattr(network, "calibrate", None)
            if callable(calibrate):
                calibrate(critic_inputs)
        def evaluate(network):
            return torch.cat([network(part).squeeze(-1) for part in critic_inputs.split(256)])
        all_values = evaluate(self.critic)
        values = all_values[:len(buffer)]
        next_values = torch.zeros_like(values)
        shaping_values = next_shaping_values = all_shaping_values = None
        if self.shaping_critic is not None:
            all_shaping_values = evaluate(self.shaping_critic)
            shaping_values = all_shaping_values[:len(buffer)]
            next_shaping_values = torch.zeros_like(shaping_values)
        terminated = torch.zeros(len(buffer), dtype=torch.bool, device=self.device)
        truncated = torch.zeros_like(terminated)
        offset, bootstrap_offset = 0, len(buffer)
        for episode in buffer.episodes:
            end = offset + len(episode.rounds)
            next_values[offset:end - 1] = values[offset + 1:end]
            if shaping_values is not None:
                next_shaping_values[offset:end - 1] = shaping_values[offset + 1:end]
            terminated[end - 1], truncated[end - 1] = episode.terminated, episode.truncated
            if episode.bootstrap_state is not None:
                next_values[end - 1] = all_values[bootstrap_offset]
                if shaping_values is not None:
                    next_shaping_values[end - 1] = all_shaping_values[bootstrap_offset]
                bootstrap_offset += 1
            offset = end
        if shaping_values is not None:
            environment_advantages, environment_returns = compute_gaes(
                data["environment_rewards"].float(), values, next_values, terminated, truncated,
                self.gamma, self.gae_lambda)
            shaping_advantages, shaping_returns = compute_gaes(
                data["shaping_rewards"].float(), shaping_values, next_shaping_values, terminated, truncated,
                self.shaping_gamma, self.gae_lambda)
            data.update(environment_values=values, shaping_values=shaping_values,
                        environment_next_values=next_values, shaping_next_values=next_shaping_values,
                        environment_advantages=environment_advantages, shaping_advantages=shaping_advantages,
                        environment_returns=environment_returns, shaping_returns=shaping_returns)
            advantages = environment_advantages + shaping_advantages
            returns = environment_returns + shaping_returns
            values, next_values = values + shaping_values, next_values + next_shaping_values
        else:
            advantages, returns = compute_gaes(data["rewards"], values, next_values, terminated, truncated,
                                              self.gamma, self.gae_lambda)
        data.update(values=values, advantages=advantages, returns=returns,
                    next_values=next_values, terminated=terminated, truncated=truncated)
        return data

    @torch.no_grad()
    def rollout_policy_logits(self, data):
        """Bound forward memory while retaining the exact old masked policy."""
        output = []
        for start in range(0, len(data['states']), 128):
            sl = slice(start, start + 128)
            present = data['present'][sl]
            output.append(self(data['states'][sl][present], data['feature_masks'][sl][present]).detach())
        return torch.cat(output)

    @torch.no_grad()
    def policy_change(self, data, old_logits):
        total_kl, clipped, offset = 0.0, 0, 0
        rounds = len(data['states'])
        for start in range(0, rounds, 128):
            sl = slice(start, start + 128)
            present = data['present'][sl]
            n = int(present.sum())
            masks = data['action_masks'][sl][present]
            old = self.action_distribution(old_logits[offset:offset + n], masks)
            new = self.action_distribution(self(data['states'][sl][present], data['feature_masks'][sl][present]), masks)
            total_kl += float(sum(kl_divergence(p, q).sum() for p, q in zip(old, new)))
            actions = data['actions'][sl][present] - self.action_starts
            local_logs = sum(head.log_prob(actions[:, i]) for i, head in enumerate(new))
            logs = local_logs.new_zeros(len(present)).index_add_(0, present.nonzero(as_tuple=True)[0], local_logs)
            ratio = (logs - data['old_log_probs'][sl]).exp()
            clipped += int(((ratio < 1 - self.eps) | (ratio > 1 + self.eps)).sum())
            offset += n
        return dict(joint_kl=max(0.0, total_kl / rounds), clip_fraction=clipped / rounds)

    def _guarded_actor_step(self, data, old_logits):
        """Backtrack Adam proposals against a joint KL budget, keeping moments.

        Rejected proposals restore parameters AND Adam state, including step
        counters. Every retry uses the same gradient and temporarily scales LR.
        """
        if self.target_kl is None:
            self.actor_optim.step()
            return True, 0
        parameters = [p for p in self.actor.parameters()]
        saved = [p.detach().clone() for p in parameters]
        state = copy.deepcopy(self.actor_optim.state_dict())
        rates = [group['lr'] for group in self.actor_optim.param_groups]
        try:
            for attempt in range(9):
                if attempt:
                    with torch.no_grad():
                        for parameter, value in zip(parameters, saved):
                            parameter.copy_(value)
                    self.actor_optim.load_state_dict(copy.deepcopy(state))
                for group, rate in zip(self.actor_optim.param_groups, rates):
                    group['lr'] = rate * 0.5 ** attempt
                self.actor_optim.step()
                if any(not bool(torch.isfinite(p).all()) for p in parameters):
                    continue
                change = self.policy_change(data, old_logits)['joint_kl']
                if math.isfinite(change) and change <= self.target_kl:
                    return True, attempt
            with torch.no_grad():
                for parameter, value in zip(parameters, saved):
                    parameter.copy_(value)
            self.actor_optim.load_state_dict(state)
            return False, 9
        except BaseException:
            with torch.no_grad():
                for parameter, value in zip(parameters, saved):
                    parameter.copy_(value)
            self.actor_optim.load_state_dict(state)
            raise
        finally:
            for group, rate in zip(self.actor_optim.param_groups, rates):
                group['lr'] = rate

    @torch.no_grad()
    def _guarded_actor_normalization(self, data, old_logits):
        """Include preprocessing changes in the collection-policy KL budget.

        Interpolate distributions of raw observations (including between-mean
        variance), rather than their count-weighted m2 buffers. Counts record
        observations seen when any fraction of the proposed update is accepted.
        A rejected update restores all moments, without changing Adam state.
        """
        adapter = self.actor.input_projector
        saved = {name: getattr(adapter, name).clone() for name in ('mean', 'm2', 'count')}
        old_variance = adapter.normalization(adapter.feature_map)[1].square()
        try:
            adapter.update_normalization(data['states'][data['present']],
                                         data['feature_masks'][data['present']])
            if self.target_kl is None:
                return 1.0
            proposed = {name: getattr(adapter, name).clone() for name in saved}
            new_variance = adapter.normalization(adapter.feature_map)[1].square()
            delta = proposed['mean'] - saved['mean']
            changed = proposed['count'] != saved['count']
            for attempt in range(9):
                fraction = 0.5 ** attempt
                if attempt:
                    mean = saved['mean'] + fraction * delta
                    variance = ((1 - fraction) * old_variance + fraction * new_variance
                                + fraction * (1 - fraction) * delta.square())
                    adapter.mean.copy_(torch.where(changed, mean, saved['mean']))
                    adapter.m2.copy_(torch.where(changed, variance * proposed['count'], saved['m2']))
                change = self.policy_change(data, old_logits)['joint_kl']
                if math.isfinite(change) and change <= self.target_kl:
                    return fraction
        except BaseException:
            for name, value in saved.items():
                getattr(adapter, name).copy_(value)
            raise
        for name, value in saved.items():
            getattr(adapter, name).copy_(value)
        return 0.0

    def rollout_ready(self, rollout_buffer):
        return (len(rollout_buffer.episodes) >= self.n_episodes if self.n_episodes is not None
                else len(rollout_buffer) >= self.n_steps)

    def train_step(self, rollout_buffer, *, force=False):
        if rollout_buffer._stale or rollout_buffer.collecting:
            raise ValueError("cannot train on a stale buffer or an unfinished rollout")
        self.validate_buffer_schema(rollout_buffer)
        if self.n_episodes is not None and any(not (ep.terminated or ep.truncated)
                                             for ep in rollout_buffer.episodes):
            raise ValueError('episode batching requires complete episodes, not rollout chunks')
        if not force and not self.rollout_ready(rollout_buffer):
            return TrainStepResult(False)
        if self.use_input_projector:
            included = {id(episode) for episode in rollout_buffer.episodes}
            if any(not buffer._stale and (buffer.collecting or any(id(ep) not in included for ep in buffer.episodes))
                   for buffer in self._rollout_buffers if buffer is not rollout_buffer):
                raise ValueError("consume all outstanding episodes together before updating normalization")
        data = self.prepare_rollout(rollout_buffer)
        advantages = data["advantages"]
        if len(advantages) > 1:
            advantages = (advantages - advantages.mean()) / advantages.std(unbiased=False).clamp_min(1e-4)
        old_logits = self.rollout_policy_logits(data)
        actor_parameters = [p for p in self.actor.parameters() if p.requires_grad]
        gradient_noise = GradientNoiseAccumulator(len(rollout_buffer))
        actor_metrics, critic_metrics = [], []
        rank_metrics = {'actor': [], 'critic': []}
        actor_steps = critic_steps = backtracks = 0
        actor_norm = None
        actor_stopped = not actor_parameters
        rounds = len(rollout_buffer)

        def actor_objective(batch):
            logs, entropy, kl = self.joint_action_statistics(
                data['states'][batch], data['actions'][batch], data['present'][batch],
                data['action_masks'][batch], data['feature_masks'][batch])
            ratio = (logs - data['old_log_probs'][batch]).exp()
            policy = -torch.minimum(ratio * advantages[batch],
                                    ratio.clamp(1 - self.eps, 1 + self.eps) * advantages[batch]).mean()
            return policy, policy - self.ent_coeff * entropy.mean() + self.policy_kl_coeff * kl.mean(), entropy.mean()

        # Estimate gradient noise at one fixed parameter vector, before any
        # quarter-batch steps. Mixing gradients from different policies would
        # confound sampling noise with optimizer movement.
        if actor_parameters:
            offset = 0
            for episode in rollout_buffer.episodes:
                end = offset + len(episode.rounds)
                contribution = None
                for start in range(offset, end, 128):
                    batch = slice(start, min(start + 128, end))
                    policy, _, _ = actor_objective(batch)
                    grads = torch.autograd.grad(policy * ((batch.stop - batch.start) / rounds),
                                                actor_parameters, allow_unused=True)
                    vector = torch.cat([(torch.zeros_like(p) if g is None else g).detach().reshape(-1)
                                        for g, p in zip(grads, actor_parameters)]).cpu()
                    contribution = vector if contribution is None else contribution + vector
                gradient_noise.add(contribution, end - offset)
                offset = end

        for epoch in range(self.epochs):
            episode_groups = None
            if self.n_episodes is not None:
                from episode_batches import episode_minibatches
                episode_groups = list(episode_minibatches(
                    [len(ep.rounds) for ep in rollout_buffer.episodes],
                    self.minibatch_episodes, self.microbatch_episodes, device=self.device))
            if not actor_stopped:
                if episode_groups is None:
                    indices = (torch.arange(rounds, device=self.device) if self.actor_batches == 1
                               else torch.randperm(rounds, device=self.device))
                    groups = (torch.tensor_split(indices, min(self.actor_batches, rounds)) if self.actor_batches
                              else indices.split(self.batch_size))
                    groups = [(group, group.split(self.batch_size)) for group in groups]
                else:
                    groups = episode_groups
                for group, microbatches in groups:
                    self.actor_optim.zero_grad()
                    for batch in microbatches:
                        policy, loss, entropy = actor_objective(batch)
                        # Memory minibatches contribute a sample-weighted mean
                        # over this effective actor batch, not the full rollout.
                        (loss * (len(batch) / len(group))).backward()
                        actor_metrics.append((float(policy.detach()), float(entropy.detach()), len(batch) / rounds))
                    if self.actor_rank_coeff:
                        from rank_regularization import actor_rank_batch, representation_penalty
                        states, masks = actor_rank_batch(data, group, nvec=self.nvec,
                                                        enabled_logits=self.active_action_mask())
                        if len(states) >= 2:
                            rank_loss, ranks = representation_penalty(self.actor, states, masks)
                            if rank_loss.requires_grad:
                                (self.actor_rank_coeff * rank_loss).backward()
                            rank_metrics['actor'].append((float(rank_loss.detach()), ranks, len(states)))
                    actor_norm = float(nn.utils.clip_grad_norm_(actor_parameters, self.clipnorm))
                    accepted, tries = self._guarded_actor_step(data, old_logits)
                    actor_steps += int(accepted)
                    backtracks += tries
                    if not accepted:
                        actor_stopped = True
                        break
            # Continue fitting value targets even when the actor exhausts its
            # KL budget. Value gradients never enter the shared actor.
            critic_groups = (episode_groups if episode_groups is not None else
                             [(batch, [batch]) for batch in torch.randperm(rounds, device=self.device).split(self.batch_size)])
            for group, microbatches in critic_groups:
                self.critic_optim.zero_grad()
                if self.shaping_critic_optim is not None:
                    self.shaping_critic_optim.zero_grad()
                for batch in microbatches:
                    new_values = self.critic(data["critic_states"][batch]).squeeze(-1)
                    critic_target = data["environment_returns"] if self.shaping_critic is not None else data["returns"]
                    critic_loss = (new_values - critic_target[batch]).square().mean()
                    rank_loss = critic_loss.new_zeros(())
                    if self.critic_rank_coeff:
                        from rank_regularization import critic_rank_batch, representation_penalty
                        rank_states = critic_rank_batch(self.critic, data['critic_states'][batch])
                        if len(rank_states) >= 2:
                            penalty, ranks = representation_penalty(self.critic, rank_states)
                            rank_loss = rank_loss + self.critic_rank_coeff * penalty
                            rank_metrics['critic'].append((float(penalty.detach()), ranks, len(rank_states)))
                    if self.shaping_critic is not None:
                        new_shaping_values = self.shaping_critic(data["critic_states"][batch]).squeeze(-1)
                        critic_loss = critic_loss + (new_shaping_values - data["shaping_returns"][batch]).square().mean()
                        if self.critic_rank_coeff:
                            rank_states = critic_rank_batch(self.shaping_critic, data['critic_states'][batch])
                            if len(rank_states) >= 2:
                                penalty, _ = representation_penalty(self.shaping_critic, rank_states)
                                rank_loss = rank_loss + self.critic_rank_coeff * penalty
                    ((0.5 * critic_loss + rank_loss) * (len(batch) / len(group))).backward()
                    critic_metrics.append((float(critic_loss.detach()), len(batch) / rounds))
                nn.utils.clip_grad_norm_(self.critic.parameters(), self.clipnorm)
                if self.shaping_critic is not None:
                    nn.utils.clip_grad_norm_(self.shaping_critic.parameters(), self.clipnorm)
                self.critic_optim.step()
                critic_steps += 1
                if self.shaping_critic_optim is not None:
                    self.shaping_critic_optim.step()
        policy_metrics = self.policy_change(data, old_logits)
        rollout_buffer._stale = True
        # Vector collectors may keep per-game buffers alongside a merged buffer.
        # Those sealed episodes have also been consumed, including during warmup
        # when normalization (and its usual invalidation) stays frozen.
        consumed = {id(episode) for episode in rollout_buffer.episodes}
        for other in self._rollout_buffers:
            if not other.collecting and other.episodes and all(id(episode) in consumed for episode in other.episodes):
                other._stale = True
        self.actor_lr_scheduler.step()
        self.critic_lr_scheduler.step()
        if self.shaping_lr_scheduler is not None:
            self.shaping_lr_scheduler.step()
        for optimizer, scheduler in ((self.actor_optim, self.actor_lr_scheduler),
                                     (self.critic_optim, self.critic_lr_scheduler),
                                     (self.shaping_critic_optim, self.shaping_lr_scheduler)):
            if optimizer is not None:
                for group, base in zip(optimizer.param_groups, scheduler.base_lrs):
                    group["lr"] = max(group["lr"], base * self.min_lr_factor)
                scheduler._last_lr = [group["lr"] for group in optimizer.param_groups]
        normalization_fraction = 0.0
        if self.use_input_projector:
            if not self.normalization_frozen and (self.normalization_half_life is not None or
                                                  not getattr(self, "freeze_input_normalization", False)):
                normalization_fraction = self._guarded_actor_normalization(data, old_logits)
            self._changed_features()
        if not self.normalization_frozen and self.normalization_half_life is not None:
            for network in (self.critic, self.shaping_critic):
                if isinstance(network, ProjectedCritic):
                    network.input_projector.update_normalization(data['critic_states'], network.feature_mask(data['critic_states']))
        post_normalization = self.policy_change(data, old_logits)
        weight = sum(row[2] for row in actor_metrics)
        rank_summary = {}
        for network, rows in rank_metrics.items():
            count = sum(row[2] for row in rows)
            rank_summary[network + '_rank_loss'] = sum(row[0] * row[2] for row in rows) / count if count else None
            for layer in ('projected', 'hidden'):
                available = [(ranks[layer], n) for _, ranks, n in rows if layer in ranks]
                total = sum(n for _, n in available)
                rank_summary[network + '_' + layer + '_entropy_rank'] = (sum(value * n for value, n in available) / total
                                                                         if total else None)
        return TrainStepResult(True,
            actor_loss=sum(row[0] * row[2] for row in actor_metrics) / weight if weight else 0.0,
            entropy=sum(row[1] * row[2] for row in actor_metrics) / weight if weight else 0.0,
            critic_loss=sum(value * weight for value, weight in critic_metrics) / self.epochs,
            **gradient_noise.summary(), gradient_segments=gradient_noise.groups,
            actor_grad_norm=actor_norm, **policy_metrics,
            post_normalization_joint_kl=post_normalization['joint_kl'],
            value_explained_variance=explained_variance(data['values'], data['returns']),
            value_bias=float((data['values'] - data['returns']).mean()),
            actor_steps=actor_steps, actor_backtracks=backtracks,
            normalization_update_fraction=normalization_fraction, episodes=len(rollout_buffer.episodes),
            critic_steps=critic_steps, **rank_summary)


class InferencePolicy(ActorPolicy):
    """Frozen actor snapshot with the trainer's exact masking and sampling logic.

    Copy parameters, normalization buffers and feature/macro registries together.
    This module owns no critic or optimizer, and never consumes initialization
    randomness. Collection log probabilities belong to this frozen snapshot.
    """

    def __init__(self, agent, device="cpu"):
        super().__init__()
        self.device = torch.device(device)
        self.register_buffer("action_starts", torch.empty(0, dtype=torch.long, device=self.device))
        self.sync_from(agent)

    def sync_from(self, agent):
        """Refresh only after every old-policy rollout fragment has been consumed."""
        self.actor = copy.deepcopy(agent.actor).to(self.device).eval().requires_grad_(False)
        cache = getattr(self.actor, "cache_inference_projection", None)
        if cache is not None:
            cache()
        self.action_starts = agent.action_starts.detach().to(self.device).clone()
        self.obs_dim, self.nvec = agent.obs_dim, agent.nvec
        self.is_discrete = agent.is_discrete
        self.action_space = copy.deepcopy(agent.action_space)
        self.macro_ids = agent.macro_ids
        self.active_macro_ids = agent.active_macro_ids
        self.action_revision, self.feature_revision = agent.action_revision, agent.feature_revision
        self.eval()
