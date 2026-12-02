"""JAX port of PolicyHotswapping (adapters, Adam-state migration, row-only warmup).

Functional style: a frozen *spec* (name registries + options), a *params* pytree (trainable) and
a *buffers* pytree (normalization statistics, gate offsets). Every operation that changes the
schema returns new (spec, params, buffers[, opt_state]); nothing is mutated.

Faithful to the PyTorch original (golden-tested against it in tests/test_jaxhotswap.py):
signed gated projection, per-feature normalization (cumulative or EMA, updated only on request),
zero-initialised new features with gate admission offsets, appendable macro rows with fixed
parameter heads, optimizer-moment migration, and row-only warmup that also protects Adam moments.
Differences: optimizers are optax (Adam/AdamW moments live in params-shaped trees); the original's
finiteness checks on inputs are not done (not possible under jit); MacroWarmup's agent/hook plumbing
is replaced by the `row_only` optax wrapper.
"""
import dataclasses
import math
from typing import Dict, Optional, Sequence, Tuple

import jax
import jax.numpy as jnp
import numpy as np
import optax


def symlog(v):
    return jnp.sign(v) * jnp.log1p(jnp.abs(v))


def _ids(values):
    values = tuple(values)
    if not values or any(not isinstance(v, str) or not v for v in values):
        raise ValueError("IDs must be nonempty strings")
    if len(set(values)) != len(values):
        raise ValueError("IDs must be unique")
    return values


def _get(tree, path):
    for k in path:
        tree = tree[k]
    return tree


def _put(tree, path, value):
    return value if not path else {**tree, path[0]: _put(tree[path[0]], path[1:], value)}


def _walk(state, keys, fn):
    """Apply fn to every dict inside an optax state whose keys equal `keys` (the params mirrors)."""
    if isinstance(state, dict) and set(state) == keys:
        return fn(state)
    if isinstance(state, tuple) and hasattr(state, "_fields"):
        return type(state)(*[_walk(s, keys, fn) for s in state])
    if isinstance(state, (tuple, list)):
        return type(state)(_walk(s, keys, fn) for s in state)
    return state


def _walk2(old, new, keys, fn):
    if isinstance(new, dict) and set(new) == keys:
        return fn(old, new)
    if isinstance(new, tuple) and hasattr(new, "_fields"):
        return type(new)(*[_walk2(o, n, keys, fn) for o, n in zip(old, new)])
    if isinstance(new, (tuple, list)):
        return type(new)(_walk2(o, n, keys, fn) for o, n in zip(old, new))
    return new


def migrate_opt_state(opt_state, params, tree_fn):
    """Rewrite every params-shaped tree inside `opt_state` (Adam mu/nu, ...) with tree_fn; counts stay."""
    return opt_state if opt_state is None else _walk(opt_state, set(params), tree_fn)


# ----------------------------------------------------------------------------- input adapter
@dataclasses.dataclass(frozen=True)
class InputSpec:
    features: Tuple[str, ...]            # append-only registry
    active: Tuple[str, ...]              # incoming column order
    out_dim: int
    emb_dim: int
    gating: bool = True
    symlog: bool = False
    eps: float = 1.0
    min_std: float = 1e-6
    half_life: Optional[float] = None    # None: cumulative statistics; positive: EMA


def init_input(key, features, out_dim, emb_dim, *, active=None, gating=True, symlog=False,
               eps=1.0, min_std=1e-6, half_life=None):
    features = _ids(features)
    if min(out_dim, emb_dim) < 1 or not (math.isfinite(eps) and eps > 0):
        raise ValueError("bad projector dimensions or epsilon")
    if half_life is not None and not (math.isfinite(half_life) and half_life > 0):
        raise ValueError("normalization half-life must be positive and finite")
    kq, ke = jax.random.split(key)
    params = dict(Q=jax.random.normal(kq, (out_dim, emb_dim)) / math.sqrt(emb_dim),
                  E=jax.random.normal(ke, (len(features), emb_dim)) / math.sqrt(emb_dim))
    if gating:
        params.update(Qg=jnp.zeros((out_dim, emb_dim)), gb=jnp.zeros((out_dim,)))
    n = len(features)
    buffers = dict(count=jnp.zeros(n, jnp.int32), mean=jnp.zeros(n), m2=jnp.zeros(n),
                   offsets=jnp.zeros((n, out_dim)))
    spec = InputSpec(features, _ids(active) if active else features, out_dim, emb_dim, gating, symlog,
                     eps, min_std, half_life)
    return spec, params, buffers


def _indices(spec, active=None):
    ids = spec.active if active is None else _ids(active)
    if not set(ids) <= set(spec.features):
        raise ValueError("active feature IDs must belong to the registry")
    return np.array([spec.features.index(v) for v in ids], np.int32)


def set_active_features(spec, feature_ids):
    ids = _ids(feature_ids)
    if not set(ids) <= set(spec.features):
        raise ValueError("active feature IDs must belong to the registry")
    return dataclasses.replace(spec, active=ids)


def normalization(spec, buffers, active=None):
    idx = _indices(spec, active)
    count = buffers["count"][idx]
    var = buffers["m2"][idx] / jnp.maximum(count, 1).astype(buffers["mean"].dtype)
    min_count = 0 if spec.half_life is not None else 1
    std = jnp.where((count > min_count) & (var > 0),
                    jnp.maximum(jnp.sqrt(jnp.maximum(var, 0)), spec.min_std), 1.0)
    return buffers["mean"][idx], std


def feature_projection(spec, params, buffers, active=None, feature_mask=None):
    """(out, F) projection, or (..., out, F) when a boolean feature_mask (..., F) is given."""
    idx = _indices(spec, active)
    e = params["E"][idx]
    w = jnp.tanh(params["Q"] @ e.T)
    if not spec.gating:
        return w / (jnp.abs(w).sum(-1, keepdims=True) + spec.eps)
    g = jax.nn.sigmoid(params["Qg"] @ e.T + params["gb"][:, None] + buffers["offsets"][idx].T)
    if feature_mask is not None:
        g = g * jnp.asarray(feature_mask, bool)[..., None, :]
    gw = w * g
    return gw / (jnp.abs(gw).sum(-1, keepdims=True) + spec.eps) * g.max(-1, keepdims=True)


def encode(spec, params, buffers, x, feature_mask=None, active=None):
    mean, std = normalization(spec, buffers, active)
    x = jnp.asarray(x, mean.dtype)
    if x.shape[-1] != len(mean):
        raise ValueError("input columns must match the ordered active feature IDs")
    mask = jnp.ones(x.shape, bool) if feature_mask is None else jnp.broadcast_to(jnp.asarray(feature_mask, bool), x.shape)
    n = (jnp.where(mask, x, mean) - mean) / std
    if spec.symlog:
        n = symlog(n)
    if spec.gating and feature_mask is not None:
        flat, fm = n.reshape(-1, n.shape[-1]), mask.reshape(-1, mask.shape[-1])
        proj = jax.vmap(lambda m: feature_projection(spec, params, buffers, active, m))(fm)
        return jnp.einsum("nf,nof->no", flat, proj).reshape(*n.shape[:-1], spec.out_dim)
    return n @ feature_projection(spec, params, buffers, active).T


def update_normalization(spec, buffers, x, feature_mask=None):
    """Explicit statistics update (host-side float64, like the original). Returns new buffers."""
    x = np.asarray(x, np.float64)
    if x.ndim < 1 or x.shape[-1] != len(spec.active):
        raise ValueError("normalization samples must match the active features")
    mask = np.ones(x.shape, bool) if feature_mask is None else np.broadcast_to(np.asarray(feature_mask, bool), x.shape)
    if not np.isfinite(x[mask]).all():
        raise ValueError("present normalization samples must be finite")
    x, mask = x.reshape(-1, x.shape[-1]), mask.reshape(-1, x.shape[-1])
    count, mean, m2 = (np.array(buffers[k]) for k in ("count", "mean", "m2"))
    mean, m2 = mean.astype(np.float64), m2.astype(np.float64)
    old_scales = np.asarray(normalization(spec, buffers)[1], np.float64) if spec.half_life is not None else None
    for col, index in enumerate(_indices(spec)):
        values = x[:, col][mask[:, col]]
        if not len(values):
            continue
        old_n, n = int(count[index]), len(values)
        if spec.half_life is not None:
            decay = math.log(2) / spec.half_life
            alpha = -math.expm1(-decay * n)
            w = np.exp(-decay * np.arange(n - 1, -1, -1, dtype=np.float64))
            w /= w.sum()
            bm = float((w * values).sum())
            bv = float((w * (values - bm) ** 2).sum())
            delta = bm - mean[index]
            var = (1 - alpha) * old_scales[col] ** 2 + alpha * bv + alpha * (1 - alpha) * delta * delta
            mean[index] += alpha * delta
            m2[index] = var * (old_n + n)
            count[index] += n
            continue
        bm = values.mean()
        bm2 = ((values - bm) ** 2).sum()
        delta = bm - mean[index]
        mean[index] += delta * n / (old_n + n)
        m2[index] += bm2 + delta * delta * old_n * n / (old_n + n)
        count[index] += n
    return {**buffers, "count": jnp.asarray(count, buffers["count"].dtype),
            "mean": jnp.asarray(mean, jnp.float32), "m2": jnp.asarray(m2, jnp.float32)}


def add_feature(spec, params, buffers, name, *, opt_state=None, embedding=None, path=()):
    """Append a feature. Zero embedding by default, so existing outputs are preserved exactly."""
    _ids((*spec.features, name))
    P = _get(params, path)
    row = jnp.zeros((1, spec.emb_dim)) if embedding is None else jnp.asarray(embedding, jnp.float32)[None]
    if row.shape != (1, spec.emb_dim) or not bool(jnp.isfinite(row).all()):
        raise ValueError("new feature embedding must be a finite embedding-width vector")
    offset = jnp.zeros((1, spec.out_dim))
    if spec.gating:
        idx = _indices(spec)
        maximum = (P["Qg"] @ P["E"][idx].T + P["gb"][:, None] + buffers["offsets"][idx].T).max(-1)
        new_logits = (P["Qg"] @ row.T).squeeze(-1) + P["gb"]
        offset = jnp.minimum(maximum - new_logits, 0.0)[None]     # cap the new gate at the current max
    new_params = _put(params, path, {**P, "E": jnp.concatenate([P["E"], row])})
    new_buffers = dict(count=jnp.concatenate([buffers["count"], jnp.zeros(1, buffers["count"].dtype)]),
                       mean=jnp.concatenate([buffers["mean"], jnp.zeros(1)]),
                       m2=jnp.concatenate([buffers["m2"], jnp.zeros(1)]),
                       offsets=jnp.concatenate([buffers["offsets"], offset]))
    grow = lambda t: _put(t, path, {**_get(t, path), "E": jnp.concatenate([_get(t, path)["E"], jnp.zeros_like(row)])})
    new_spec = dataclasses.replace(spec, features=spec.features + (name,), active=spec.active + (name,))
    return new_spec, new_params, new_buffers, migrate_opt_state(opt_state, params, grow)


# ----------------------------------------------------------------------------- output adapter
@dataclasses.dataclass(frozen=True)
class OutputSpec:
    macros: Tuple[str, ...]
    dim: int
    parameter_logits: int = 0
    bias: bool = False


def init_output(key, macros, dim, *, parameter_logits=0, bias=False):
    macros = _ids(macros)
    if dim < 1 or parameter_logits < 0:
        raise ValueError("embedding dimension must be positive and parameter logits nonnegative")
    bound = 1 / math.sqrt(dim)
    km, kw, kb = jax.random.split(key, 3)
    u = lambda k, shape: jax.random.uniform(k, shape, minval=-bound, maxval=bound)
    params = dict(M=u(km, (len(macros), dim)))
    if parameter_logits:
        params["W"] = u(kw, (parameter_logits, dim))
    if bias:
        params["b"] = u(kb, (len(macros) + parameter_logits,))
    return OutputSpec(macros, dim, parameter_logits, bias), params


def scores(spec, params, x):
    s = x @ params["M"].T
    if "W" in params:
        s = jnp.concatenate([s, x @ params["W"].T], -1)
    return s + params["b"] if "b" in params else s


def add_macro(spec, params, name, *, opt_state=None, embedding=None, bias=0.0, path=()):
    """Append a macro row; its logit goes before the fixed parameter logits. Returns (..., index)."""
    _ids((*spec.macros, name))
    if not math.isfinite(bias):
        raise ValueError("new macro bias must be finite")
    P = _get(params, path)
    index = len(spec.macros)
    if embedding is None:
        bound = 1 / math.sqrt(spec.dim)
        row = jax.random.uniform(jax.random.PRNGKey(index), (1, spec.dim), minval=-bound, maxval=bound)
    else:
        row = jnp.asarray(embedding, jnp.float32)[None]
    if row.shape != (1, spec.dim) or not bool(jnp.isfinite(row).all()):
        raise ValueError("new macro embedding must be a finite latent-width vector")
    new = {**P, "M": jnp.concatenate([P["M"], row])}
    ins = lambda b, v: jnp.concatenate([b[:index], jnp.full((1,), v, b.dtype), b[index:]])
    if "b" in P:
        new["b"] = ins(P["b"], bias)

    def grow(t):
        s = _get(t, path)
        s = {**s, "M": jnp.concatenate([s["M"], jnp.zeros_like(row)])}
        if "b" in s:
            s["b"] = ins(s["b"], 0.0)
        return _put(t, path, s)
    return (dataclasses.replace(spec, macros=spec.macros + (name,)), _put(params, path, new),
            migrate_opt_state(opt_state, params, grow), index)


# ----------------------------------------------------------------------------- row-only warmup
def protect_mask(params, trainable_rows: Dict[Tuple[str, ...], Sequence[int]]):
    """Bool tree, True = protected. Leaves named in `trainable_rows` (path -> row indices) are
    protected except those rows; every other leaf is fully protected."""
    def build(path, leaf):
        m = np.ones(np.shape(leaf), bool)
        if path in trainable_rows:
            m[list(trainable_rows[path])] = False
        return jnp.asarray(m)
    def rec(tree, path):
        return {k: rec(v, path + (k,)) for k, v in tree.items()} if isinstance(tree, dict) else build(path, tree)
    return rec(params, ())


def row_only(inner: optax.GradientTransformation, protected) -> optax.GradientTransformation:
    """Train only unprotected rows. Zeroing gradients is not enough (momentum still moves rows),
    so updates on protected rows are zeroed and their Adam moments restored after every step."""
    keys = set(protected)
    where_p = lambda a, b: jax.tree.map(lambda x, y, m: jnp.where(m, x, y), a, b, protected)

    def update(grads, state, params=None):
        grads = jax.tree.map(lambda g, m: jnp.where(m, 0.0, g), grads, protected)
        updates, new_state = inner.update(grads, state, params)
        updates = jax.tree.map(lambda u, m: jnp.where(m, 0.0, u), updates, protected)
        new_state = _walk2(state, new_state, keys, lambda old, new: where_p(old, new))
        return updates, new_state
    return optax.GradientTransformation(inner.init, update)


@dataclasses.dataclass
class Warmup:
    """Countdown for a warmup phase measured in complete PPO updates (see README of the original)."""
    remaining: int
    protected: object = None

    def transform(self, inner):
        return row_only(inner, self.protected) if self.remaining > 0 else inner

    def after_update(self) -> bool:
        self.remaining = max(0, self.remaining - 1)
        return self.remaining == 0     # True: rebuild the train step with the plain optimizer

    def state_dict(self):
        return dict(remaining=self.remaining)
