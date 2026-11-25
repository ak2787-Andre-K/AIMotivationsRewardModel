"""Portable snapshot of BattleCode's legacy input/output embedding adapters.

Extracted without changing the implementations from GYM/PPO copy.py.
See README.md for safe training integration and COPY_MANIFEST.json for provenance.
"""
import math
import torch
from torch import nn


def symlog(value):
    negative = value < 0
    magnitude = torch.where(negative, -value, value).log1p()
    return torch.where(negative, -magnitude, magnitude)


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


output_embedding_projector = OutputEmbeddingProjector
input_embedding_projector = InputEmbeddingProjector
