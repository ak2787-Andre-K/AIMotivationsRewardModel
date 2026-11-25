# Swapping policy components, controlling storage and viewing games

Run these commands from the repository root with the project virtual environment active.

For teammate-assisted clearing and separate camp assignments, see
[cooperative_farming.md](cooperative_farming.md). That port adds two macros
and two opportunity features without replacing existing farming components.
For FBOT's squad skills and per-channel input pruning, see
[fbot_components.md](fbot_components.md).

## Default features and macros

New macro PPO policies read [policy_components.json](policy_components.json).
The default selection uses the expanded interface: **93 actor inputs,
93 critic inputs per bot, and 31 active macros**, including AGROBOT, FBOT,
champion/map context, ability farming, cooperative farming and shard shopping.
The `bank` and `farm` actions use the original starter implementations;
`attack_enemy` uses AGROBOT's merged implementation.
New networks are created with this complete interface immediately and start
without component-swap warmup. Visualizations derive their input and macro
labels from the resulting checkpoint and metrics.

The JSON file selects registered components:

```json
{
  "schema_version": 1,
  "feature_extractors": ["starter", "shield_context"],
  "critic_feature_extractors": ["auto"],
  "output_macros": ["starter_test"],
  "registry_paths": []
}
```

`feature_extractors` accepts whole ports or individual `PORT:FEATURE` channels.
`output_macros` accepts whole sets or individual `PORT:MACRO` entries; use
one form consistently within the list. The
default file lists individual macros so each name maps to the intended native
implementation. `critic_feature_extractors: ["auto"]` joins the starter fields
and active actor fields; an explicit list chooses independent critic ports.
Extra registry paths are relative to the JSON file. Unknown fields, missing
registries and invalid component names produce startup errors.

Use a different file with:

```sh
python GYM/starter_vs_starter_ppo.py --components-config /path/to/policy.json
```

CLI `--feature-extractors`, `--critic-feature-extractors` and `--output-macros`
override the corresponding JSON fields; `--registry` adds registry files.
The file is read at startup. Editing it does not change an already running
trainer; use the live-swap workflow below for that.

An ordinary `--resume` retains the checkpoint's saved components. To apply a
JSON selection while resuming, pass the file explicitly:

```sh
python GYM/starter_vs_starter_ppo.py --resume GYM/Checkpoints/latest.pt \
  --components-config GYM/policy_components.json
```

This uses the existing component migration and warmup workflow, preserving
registered action labels and learned rows. Checkpoints store the resolved
selection, so a later ordinary resume does not depend on the JSON file's
current contents. These options configure the macro MLP; Camper2's separate
conditional-head interface and the heuristic baseline keep their own schemas.

## Swap a running trainer

First list available executable components:

```sh
python GYM/swap_policy.py list
```

Preview a swap, then submit the same command without `--dry-run`:

```sh
python GYM/swap_policy.py request \
  --checkpoint GYM/Checkpoints/latest.pt \
  --feature-extractors starter shield_context \
  --output-macros starter_test \
  --freeze-updates 5 --dry-run

python GYM/swap_policy.py request \
  --checkpoint GYM/Checkpoints/latest.pt \
  --feature-extractors starter shield_context \
  --output-macros starter_test \
  --freeze-updates 5

python GYM/swap_policy.py status --checkpoint GYM/Checkpoints/latest.pt
```

`starter_test` retains the original seven behaviors and adds `shield_ally`.
`shield_context` adds five scalar observations: shield readiness, self health
fraction, target availability, target health fraction and whether the target
is self. The shield macro selects the reachable eligible ally with the lowest
health fraction, breaking ties by handle; Varg can self-shield.

Omitting either component option preserves the currently selected components.
Feature selectors can name a complete port or one scalar channel, such as
`starter:has_gems`; multiple channel selectors preserve their requested order.
Pass whole macro sets or individual `PORT:MACRO` tokens. For example,
`--output-macros starter:wait starter_test:shield_ally` keeps just those two
choices active. Action labels and retained learned rows never get reordered;
disabled choices remain registered for checkpoint/export compatibility.
Keep `wait` active so every scheduled turn has an eligible action.

The request command validates and builds the selected C++ components before
queuing an atomic request beside the checkpoint. The updated trainer waits
for every game in the current wave to finish, consumes all old-schema pending
rollouts (even below `n_steps`), rebuilds/replaces native components between
games, updates its inference copy and saves the result. It continues the same
training run, samplers and statistics. A failed build leaves the old policy
running and records the error in the status file. An older trainer started
before this workflow was installed needs one restart before it can read
requests. Status displays the updated trainer PID and storage options.

`--freeze-updates N` counts **successful PPO optimizer updates**, not games,
minibatches or epochs. During warmup, new/replaced feature embedding rows and
macro output rows/biases train, along with the critics. The backbone, shared
input queries/gates, unchanged feature and output rows, and their Adam moments
stay fixed. Adaptive normalization continues at rollout boundaries. Normal training resumes after N
updates. Zero disables warmup. The countdown is checkpointed and survives
restarts; ordinary resume preserves an existing countdown.

## Apply a swap while stopped

Prepare a separate checkpoint, then resume it:

```sh
python GYM/swap_policy.py prepare \
  --checkpoint GYM/Checkpoints/latest.pt \
  --output GYM/Checkpoints/swapped.pt \
  --feature-extractors starter shield_context \
  --output-macros starter_test --freeze-updates 3

python GYM/starter_vs_starter_ppo.py \
  --resume GYM/Checkpoints/swapped.pt \
  --checkpoint GYM/Checkpoints/swapped.pt \
  --episodes 1000 --device cuda --inference-device cpu
```

Preparation preserves the source file, consumes any saved pending rollouts
on CPU, and saves the updated model, optimizer/scheduler state and countdown.
The destination must be a new file. It inherits the metrics run ID and counters:
continue one branch at a time when sharing the original metrics CSV.

You can also select components directly on startup/resume using
`--feature-extractors`, `--output-macros`, `--registry` and `--freeze-updates`.
The older `--add-macros shield_ally --freeze-after-swap N` spelling still works.

## Register your own components

The current AGROBOT has ready-to-use feature and macro ports. See
[agrobot_components.md](agrobot_components.md) for the extracted behaviors,
observation channels and swap commands.

[champion_shop.md](champion_shop.md) documents explicit own/teammate champion
features and independent strength, focus, health and altar-lock purchases.

Copy the structure in [shield_context_ports.json](opponentPolicies/ppo/shield_context_ports.json)
or [starter_test_ports.json](opponentPolicies/ppo/starter_test_ports.json), give
your component a distinct port name, and supply its Python module, C++ header,
C++ type, required sources and ordered feature/action IDs. Paths in the JSON
are relative to that JSON file. Python feature modules export
`extract_features(context)`; macro modules export `OUTPUT_MACROS`. Match the
registered scalar order in the C++ feature vector and the registered macro
order in C++ `names()`, `eligibility()` and `execute()`.

Use `--registry path/to/ports.json` with `list`, `request`, `prepare` or the
trainer. The workflow compiles isolated builds and reuses a shared engine
runtime. It supports one zero-based discrete macro head; the critic joins the
previous round's starter fields plus all active actor fields, with fixed bot
capacity and input embedding/Adam rows tracked by feature name and bot slot. New actor feature
channels require the expandable input projector, already enabled in fresh
agents and the current trainer. Arbitrary Python implementations need matching
C++ ports; they are not automatically translated.

The critic has its own signed/gated input projector and frozen per-feature
normalization, using the same implementation as the actor. Its default projector
width is 48. Choose independent critic extractors during training with
`--critic-feature-extractors starter shield_context`, or request the same change
live:

```sh
python GYM/swap_policy.py request --checkpoint GYM/Checkpoints/latest.pt \
  --critic-feature-extractors starter shield_context
```

Use `--critic-feature-extractors auto` to restore the starter-plus-active-actor
pool. Critic-only changes leave the actor's selected features/macros untouched
and do not freeze its parameters for warmup. New critic channels start with
unit-scale priors and adapt after PPO; their data remain eligible for training.

The trainer defaults to a projection width of 48, independent of the active
feature count. Resuming a narrower checkpoint adds outputs with zero backbone
connections, preserving the existing actor function. Newly added features
start with zero-mean/unit-variance priors and gradually update their statistics,
without discarding a calibration chunk. Existing features retain their saved
moments and continue adapting. Actor and critic both symlog their standardized
inputs; see [normalization.md](normalization.md) for the measured half-lives.
See [training defaults and migration](ppo.md#training-design-defaults-and-existing-checkpoints)
for learning-rate and discount changes applied to older checkpoints.

Registered ports are fingerprinted in checkpoints. Replacing a port's source
and requesting it again marks its learned rows for warmup. Assign new feature
IDs when the meaning of a scalar changes; otherwise its old normalization
history remains associated with that ID. Shared query/gate parameters are
kept frozen during the admission period.

See [ppo.md](ppo.md) for the agent APIs and model, and
[opponentPolicies/ppo/README.md](opponentPolicies/ppo/README.md) for frozen exports.

## Bound training storage

The trainer defaults to `--stream-logs --keep-games 0`: observations use named
pipes with zero bytes on disk, and game artifacts are removed after the engine
is reaped. Checkpoints and CSV metrics remain available. Pending rollouts are
bounded by `n_steps` plus completion of the active joint rounds and overwrite the
latest checkpoint rather than accumulating checkpoint files.

Use `--keep-games 5` to retain the newest five finished/truncated games for the
current run. Discarded space-negotiation games do not occupy retention slots.
`--no-stream-logs` restores full observation logs for explicit debugging; those
logs can be large. Existing old artifacts can be audited and pruned with:

```sh
python GYM/artifacts.py --keep 5
python GYM/artifacts.py --keep 5 --apply
```

Cleanup only targets generated `episode-*` directories with GymTest runner
markers. Active games hold file locks, so cleanup protects them even when a
process namespace hides their PIDs. Older artifacts fall back to PID checks.
Cleanup preserves metrics,
checkpoints and separately saved evaluations.

## Play and view a game with the current policy

```sh
python GYM/view_policy.py \
  --checkpoint GYM/Checkpoints/latest.pt \
  --opponent starter --map packs --seed 42 --view
```

Use `--opponent agrobot` or another name from `GYM/opponentPolicies`, or pass
`--opponent-wasm path/to/bot.wasm` for a compiled bot. The learner reads a single
checkpoint snapshot and runs on CPU while training can continue. By default
it samples the policy, matching training; `--deterministic` chooses the most
probable eligible action. `--learner-team 1` changes sides.

The game runs to official termination and saves its replay plus
`evaluation.json` under `GYM/evaluations`. It prints final gems and macro counts.
`--view` starts the official visualizer. Without `--view`, it prints a
`cambc view` command you can run later. The command uses the viewer's default
settings; it does not pass `--port`, which older CamBC releases do not support.
`--output` changes the evaluation folder; `--skip-build` uses an already built
matching interface. Evaluations are retained explicitly and are outside the
training cleanup scope.

## Farming and ability slots

The [farming and ability guide](farm_abilities.md) describes `farm_safe`,
`farm_high_value`, `use_ability_1` and `use_ability_2`, registered through
`opponentPolicies/ppo/farm_ability_ports.json`.

The [map context guide](map_context.md) covers map identity inputs, native
snapshot transport, current policy dimensions and passive-aware SDK permissions.

See [speed.md](speed.md) for measured collection improvements and the isolated
`benchmark_speed.py` utility.
