# Input/output policy hotswapping

This folder is a copy of the **legacy macro PPO** input/output hotswapping implementation, extracted on 2026-10-21. The reusable adapters need only PyTorch. The original game/trainer integration is included under `reference/`.

**The current whole-game token/intent policy uses a different, fixed interface.** These adapters do not automatically give that policy dynamic heads or feature swapping. Nothing in the running trainer imports this copy; editing this folder will not change training.

## Try it

From the repository root:

```sh
.venv/bin/python -m PolicyHotswapping.example
.venv/bin/python -m unittest discover -s PolicyHotswapping/Tests -v
```

To reuse elsewhere, copy this entire folder beside your own code, install `requirements.txt`, and import:

```python
from PolicyHotswapping import InputEmbeddingProjector, OutputEmbeddingProjector, MacroWarmup
```

The runnable example trains one Adam step, appends an input, appends an output, and reorders input columns. It asserts that the appropriate existing logits remain equal.

## What is included

| File | Purpose |
| --- | --- |
| `projectors.py` | Unmodified extracted adapter classes and their helper functions. |
| `macro_warmup.py` | Exact copy of the optional row-only training warmup. |
| `example.py` | Small Tanh policy showing both adapters and optimizer migration. |
| `Tests/test_hotswapping.py` | Preservation, Adam migration, missing data, checkpoint, and warmup checks. |
| `reference/` | Exact snapshots of the original PPO agent, component planning/build workflow, swap CLI, trainer, checkpoint support, configuration, and guide. |
| `COPY_MANIFEST.json` | Source paths, extraction line ranges, and source SHA-256 hashes. |

`reference/` is integration reading material. Its Python files depend on the rest of BattleCode, NumPy, Gymnasium, native game components, registries and build tools. They are not a standalone trainer. Relative links in its copied `hotswapping.md` retain their original locations; use the [live original guide](../GYM/hotswapping.md) for those links. The portable modules above have no game dependencies.

## Architecture

```mermaid
flowchart LR
    A[Named scalar features + availability mask] --> B[Per-feature normalization / optional symlog]
    B --> C[Learned feature embeddings + queries + gates]
    C --> D[Fixed-width projected observation]
    D --> E[Tanh policy backbone]
    E --> F[Latent vector]
    F --> G[Appendable macro embedding rows]
    F --> H[Fixed parameter-head weights]
    G --> I[Macro logits]
    H --> J[Parameter logits]
```

Feature and macro IDs are stable string identifiers. Their names carry no pretrained semantic meaning. The input adapter makes a variable set of scalar inputs fit a fixed backbone width. The output adapter turns a fixed latent vector into an expandable vocabulary of macro logits, followed by optional fixed parameter logits.

## Input adapter

```python
inputs = InputEmbeddingProjector(
    ["health", "gems"],
    output_dimensionality=48,  # Fixed width consumed by your backbone.
    embedding_dim=16,
    input_gating=True,
    input_symlog=False,
    normalization_half_life=None,  # Cumulative statistics; positive value selects EMA.
)
projected = inputs(observations)  # [..., active feature count] -> [..., 48]
```

`feature_map` is the append-only registry. `active_features` determines the incoming column order. Add an input with `inputs.add_feature("enemy_distance", optimizer=optimizer)`, then supply the extra column. Reorder or deactivate registered channels with `inputs.set_active_features([...])`. Deactivation retains the row and its learned state; at least one feature must stay active. Dropping an informative input can change behavior.

New feature embeddings default to zero, so they initially contribute neither signed projection weight nor denominator mass. With the full active feature set present, adding one preserves the previous projection while allowing gradients to learn the new row. Gates get an admission offset to avoid reopening the projection. Supplying a custom nonzero embedding can change behavior immediately. For per-sample missingness, admitting a newly available feature can also change the maximum gate relative to the previously available subset; do not assume exact preservation for every availability pattern.

For query matrix `Q`, feature embeddings `E`, and learned gates `g`, the signed weights are `tanh(Q @ E.T)`. With gating enabled, each query's projection is:

```text
w = tanh(Q @ E.T) * g
P = w / (sum(abs(w)) + epsilon) * max(g)
projected = normalized_inputs @ P.T
```

The default epsilon is 1. Without gating, omit `g` and the final maximum. Availability masks zero missing inputs; gated projections also exclude those features from gate normalization. Use a boolean `feature_mask` broadcastable to the observation shape. Masked NaNs are permitted; present values must be finite.

### Normalization

`inputs.update_normalization(samples, feature_mask=mask)` explicitly updates per-ID mean and variance. Forward calls never update statistics. Unseen/constant channels use unit scale. EMA half-life is measured in valid observations per feature, rather than batches; statistics use CPU float64 arithmetic and float32 storage by default. Optional symlog applies after standardization.

This copied legacy adapter does **not** rebase backbone weights when statistics change. Updating statistics can therefore change predictions. The current whole-game normalization/PopArt machinery is separate. In PPO, keep normalization fixed during collection and all optimization epochs on the collected batch; update only after consuming that batch.

## Output adapter

```python
outputs = OutputEmbeddingProjector(
    ["wait", "farm"], dimensionality=64, parameter_logits=3, bias=True)
logits = outputs(latent)  # [..., 64] -> [..., 2 + 3]
row = outputs.add_macro("bank", optimizer=optimizer)  # Returns 2.
```

Each macro logit is the latent vector dotted with its embedding, plus optional bias. Default new output rows use random uniform initialization; pass `embedding=[...]` and `bias=...` to override it.

Old macro rows keep their indices. Fixed parameter-head weights stay intact, but their positions in the concatenated logit tensor shift right when macros are appended:

```text
before: [wait, farm,       parameter0, parameter1, parameter2]
after:  [wait, farm, bank, parameter0, parameter1, parameter2]
```

Existing **logits** are preserved, including the relocated parameter logits. Macro **probabilities** generally change because softmax now includes another choice. The adapter returns raw logits, not probabilities or sampled actions; callers must split fixed parameter heads into their intended distributions.

There is no low-level `set_active_macros` on this class. The original PPO agent disables macros through its eligibility mask while retaining their rows. Execution code for a new action must also exist in the environment; adding a neural output row does not implement the action.

## Optimizer and PPO integration

Always pass the existing optimizer when appending a feature or macro. A shape change replaces a `Parameter` object. The helper replaces that parameter in optimizer groups, preserves existing Adam moment rows and scalar step, and initializes new moment rows to zero. Bias moments move with their logits. Without `optimizer=...`, your optimizer still references the old parameter. The implementation targets ordinary, same-shape Adam/AdamW moment tensors; sharded/factored optimizers, compiled graphs and distributed wrappers require separate handling.

The portable adapters deliberately do not own rollout buffers. A trainer must apply a swap in this order:

1. Finish collection under the old schema and consume all pending old-schema rollouts.
2. End any existing row-only warmup and clear or replace reference actors that assume the old schema.
3. Append rows with the optimizer, select active IDs, and update observation extraction, action execution, eligibility masks, action-space sizes and logit slicing together.
4. Invalidate cached inference projections and increment schema revisions so old buffers cannot be reused.
5. Optionally start row-only warmup, checkpoint the new schema, then collect fresh episodes.

The original `PPOAgent.add_feature`, `add_macro`, `set_active_features`, `set_active_macros`, `update_input_normalization`, and `widen_input_projector` implement boundary checks and schema invalidation. Its `validate_buffer_schema` rejects stale experience. Read [the copied agent](reference/PPO%20copy.py) and [component application](reference/component_workflow.py) for the full integration. Low-level calls alone do not enforce these protections.

The legacy trainer's live request loop additionally builds/validates native components, consumes partial pending batches before changing schemas, replaces its runtime and inference actor, and saves request results. Its original CLI is [GYM/swap_policy.py](../GYM/swap_policy.py); this snapshot is not wired into the current whole-game trainer.

## Optional row-only warmup

`MacroWarmup(agent, macro_ids=[...], feature_ids=[...], remaining=2)` temporarily trains only selected new/replaced rows. It freezes the shared actor backbone, queries, gates, old rows and fixed parameter heads. Gradient masks and optimizer pre/post hooks protect old row values **and their Adam moments**; zeroing gradients alone would let existing momentum move them. A separately optimized critic can continue training.

The small `agent` protocol it expects is:

- `actor`: module with `projector` and `input_projector` attributes.
- `macro_ids` and `feature_ids`: registry tuples matching the adapters.
- `actor_optim`: the actor optimizer.
- `freeze_input_normalization`: flag the trainer must honor; the helper cannot stop direct normalization calls.

Call `warmup.after_update()` after each **successful complete PPO update**, rather than after every minibatch or optimizer step. `finish()` removes hooks and restores the original `requires_grad` settings. Serialize `warmup.state_dict()` if resuming mid-warmup and recreate the helper after restoring model/optimizer state. Do not append more rows while its hooks still refer to old parameter objects; finish the old warmup first.

## Checkpointing

A bare `state_dict()` stores tensors, including normalization statistics, but does **not** store Python feature IDs, macro IDs, active order or constructor settings. Save those separately, together with backbone dimensions, adapter options, optimizer state, schema revisions and any warmup state.

On restore, construct the same registered rows and architecture, set the saved active order, load model state, create/load the matching optimizer, and finally recreate warmup hooks if needed. Preserve RNG state for exact training continuation. The round-trip test demonstrates external feature metadata; [reference/checkpoints.py](reference/checkpoints.py) shows the complete original trainer format.

This is a snapshot, not a synchronized fork. The manifest records the exact working-tree sources used; `projectors.py` retains the original class/helper bodies, including legacy names and validation messages.
