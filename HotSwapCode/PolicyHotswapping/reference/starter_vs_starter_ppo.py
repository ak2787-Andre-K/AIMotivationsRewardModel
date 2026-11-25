"""Shared whole-game PPO against the configured opponent pool.

    .venv/bin/python GYM/starter_vs_starter_ppo.py --random-maps --episodes 1000
    .venv/bin/python GYM/starter_vs_starter_ppo.py --actor mlp --episodes 1000
    .venv/bin/python GYM/starter_vs_starter_ppo.py --agent heuristic
    .venv/bin/python GYM/starter_vs_starter_ppo.py --resume GYM/Checkpoints/whole_game/latest.pt

Fresh PPO runs default to whole-game tokens and conditional heads. Resume
selects the saved interface. --actor mlp selects the legacy configurable macro
policy; --agent heuristic uses that macro interface too. See
GYM/whole_game/architecture.md for the diagram and feature/action contract.
Both PPO paths collect complete episodes and use team rounds for reward, value,
GAE and joint action likelihood. Reward defaults to our team's banked gem gains.
"""
import argparse
from collections import Counter
import ctypes
import hashlib
import importlib.util
import json
import os
from pathlib import Path
import random
import subprocess
import sys
import time
import uuid

from starter_vs_starter import ROOT, EXAMPLE_DIR
from winrate import WinRateCSV, WinRateTracker, GemViews, GemTracker
from opponents import load_opponents, choose_opponent
from map_selection import map_pool
from vector_env import CamBCVectorEnv, VectorEnvError
from episode_batches import collection_wave_size, validate_episode_counts
from policy_components import DEFAULT_COMPONENTS_CONFIG, resolve_component_selection
from macro_usage import MacroUsageCSV, macro_metrics_path
from learning_diagnostics import UpdateMetricsCSV
from training_design import (DESIGN_VERSION, DEFAULT_PROJECTION_WIDTH, DEFAULT_GEM_GAMMA,
                             configure_learning_rates, upgrade_layout, calibrate_from_rollout,
                             configure_adaptive_normalization, DEFAULT_NORMALIZATION_HALF_LIFE,
                             DEFAULT_CRITIC_NORMALIZATION_HALF_LIFE, normalization_change_request,
                             normalization_status)

MACRO_NAMES = ("recall", "attack_enemy", "attack_camp", "bank", "farm", "wait", "buy_items")
MACROS = {name: index for index, name in enumerate(MACRO_NAMES)}
FEATURE_NAMES = ("skip", "recall", "enemy_target", "camp_target", "has_gems",
                 "bank_available", "bank_target", "farm_available", "farm_target")


def load_ppo():
    # Preserve the filename requested by the user, including its space.
    name = "cambc_centralized_ppo"
    if name not in sys.modules:
        spec = importlib.util.spec_from_file_location(name, EXAMPLE_DIR / "PPO copy.py")
        module = importlib.util.module_from_spec(spec)
        sys.modules[name] = module
        spec.loader.exec_module(module)
    return sys.modules[name]


def plan_changes_agent(agent, plan, previous):
    """Compare macro membership in stable action-ID order, not display order."""
    return (tuple(plan['macro_ids']) != agent.macro_ids
            or tuple(plan['active_features']) != agent.active_feature_ids
            or set(plan['active_macros']) != set(agent.active_macro_ids)
            or previous['config'] != plan['config'])


def requested_macro_components(previous_plan, active_macros, selected, additions):
    """Legacy append flags must not replace a saved, subsequently merged set."""
    if selected is not None or not additions:
        return selected
    pending=[name for name in additions if name not in active_macros]
    if not pending:
        return None
    tokens=[token for name,token in zip(previous_plan['macro_ids'],previous_plan['config']['canonical_macros'])
            if name in active_macros]
    return tokens+[f'starter_test:{name}' for name in pending]


def component_header(probability, macro_names=MACRO_NAMES):
    starter = ROOT / "sdk/templates/cpp/src"
    text = (EXAMPLE_DIR / "starter_macros.hpp").read_text().replace(
        "SDK_STARTER_RANDOM_HEADER", (starter / "random.h").as_posix()).replace(
        "GYM_OPPONENT_POLICY_HEADER", (EXAMPLE_DIR / "opponentPolicies/diluted.hpp").as_posix())
    digest = hashlib.sha256(b"".join(path.read_bytes() for path in (
        *(starter / name for name in ("bot.cpp", "bot.h", "random.h")),
        EXAMPLE_DIR / "opponentPolicies/heuristic.hpp", EXAMPLE_DIR / "opponentPolicies/diluted.hpp"))).hexdigest()
    text = f"#define GYMTEST_OPPONENT_RANDOM_PROB {probability!r}\n" + text
    if "shield_ally" in macro_names:
        text = "#define GYMTEST_LEARNER_SHIELD_ALLY\n" + text
    text += f"\n// SDK starter inputs: {digest}\n"
    return text


def build_example(build_dir, probability=0.0, *, runtime=True, macro_names=MACRO_NAMES):
    starter = ROOT / "sdk/templates/cpp/src"
    build_dir.mkdir(parents=True, exist_ok=True)
    header = build_dir / "starter_components.hpp"
    text = component_header(probability, macro_names)
    if not header.exists() or header.read_text() != text:
        header.write_text(text)
    subprocess.run([
        "cmake", "-S", str(ROOT / "GymTest"), "-B", str(build_dir),
        "-DCMAKE_BUILD_TYPE=Release", "-DBUILD_TESTING=OFF",
        f"-DGYMTEST_COMPONENTS_HEADER={header}",
        f"-DGYMTEST_COMPONENT_SOURCES={starter / 'bot.cpp'}",
    ], check=True)
    targets = ["gymtest", "gymtest_bridge"] if runtime else ["gymtest_bridge"]
    subprocess.run(["cmake", "--build", str(build_dir), "--target", *targets, "-j", "4"], check=True)
    if runtime:
        subprocess.run([sys.executable, str(ROOT / "GymTest/tools/prepare_runtime.py"),
                        str(ROOT / ".venv/bin/cambc"), str(build_dir / "cambc-live"),
                        "--uncapped-cli-log"], check=True)


class HeuristicStarterAgent:
    """Same macro priority rule as opponentPolicies/heuristic.hpp."""
    def act(self, observation, info):
        import numpy as np
        eligible = info["macro_eligibility"]
        if not eligible[MACROS["recall"]]:
            return np.asarray([MACROS["wait"]], dtype=np.int64)
        snapshot = info["raw_observation"]["snapshot"]
        me = snapshot["self"]
        position = me["position"]
        at_spawn = position in snapshot["ally_spawn"]
        priorities = ["buy_items"]
        if not at_spawn and me["health"] < me["max_health"] * 0.35:
            priorities.append("recall")
        priorities += ["attack_enemy", "bank", "attack_camp", "farm", "wait"]
        return np.asarray([next(MACROS[name] for name in priorities if eligible[MACROS[name]])], dtype=np.int64)


def local_features(observation):
    """The numeric live starter-v1 features, with -1 encoding None targets."""
    import numpy as np
    observation = np.asarray(observation, dtype=np.float32)
    if observation.shape != (len(FEATURE_NAMES),) or not np.isfinite(observation).all():
        raise ValueError("expected nine finite starter-v1 features; rebuild without --skip-build")
    return observation.copy()


def critic_features(observation):
    """Use the same compact starter extractor for each critic bot slot."""
    return local_features(observation)


def submitted_score_after_step(info, team, *, required=True, opponent=False):
    """Use a real next-bot view or the official terminal statistics."""
    if "final_submitted_gems" in info:
        return info["final_submitted_gems"][1 - team if opponent else team]
    if "raw_observation" in info and not info.get("terminal_observation_is_last_turn"):
        return info["raw_observation"]["snapshot"]["enemy_score" if opponent else "ally_score"]
    if required:
        raise RuntimeError("final gem totals unavailable; rebuild the environment without --skip-build")
    return None


def main():
    selector = argparse.ArgumentParser(add_help=False)
    selector.add_argument('--actor', choices=('whole-game', 'mlp', 'camper2', 'camper2-mlp'))
    selector.add_argument('--resume', type=Path)
    selector.add_argument('--agent', default='ppo')
    selected, _ = selector.parse_known_args()
    from whole_game.selection import select_actor
    try:
        selected.actor = select_actor(selected.actor, selected.resume, selected.agent)
    except (OSError, ValueError) as error:
        selector.error(str(error))
    if selected.actor == 'whole-game':
        from camper2_train import main as train_conditional
        return train_conditional(default_actor='whole-game')
    if selected.actor in ('camper2', 'camper2-mlp'):
        from camper2_train import main as train_camper2
        return train_camper2(default_actor=selected.actor)
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('--actor', choices=('mlp', 'camper2', 'camper2-mlp'), default='mlp',
                        help='actor architecture; camper2 selects the conditional 15-head trainer')
    parser.add_argument("--map", default="packs", help="fixed local map name or path")
    parser.add_argument("--random-maps", action=argparse.BooleanOptionalAction, default=False,
                        help="choose a map uniformly each episode; default pool: maps/*.map26a")
    parser.add_argument("--maps", nargs="+", help="map names or paths for the random pool; enables --random-maps")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--episodes", type=int, default=64, help="additional episodes in this invocation")
    parser.add_argument("--num-envs", type=int, default=1, help="concurrent real games; actor inference is batched")
    parser.add_argument("--max-steps", type=int, default=0, help="learner bot actions per episode; 0 plays to termination")
    parser.add_argument("--fuel", type=int, default=5_000_000,
                        help="Wasm fuel per bot turn, including observations and macro execution (default: 5000000)")
    parser.add_argument("--learner-team", type=int, choices=(0, 1), default=0)
    parser.add_argument("--agent", choices=("ppo", "heuristic"), default="ppo")
    parser.add_argument("--hidden", type=int, default=64)
    parser.add_argument("--backbone-input-dim", type=int, default=DEFAULT_PROJECTION_WIDTH,
                        help="projection width (default: 48); preserves a saved backbone if it is wider")
    parser.add_argument("--actor-lr", type=float, default=3e-4)
    parser.add_argument("--critic-lr", type=float, default=1e-3)
    parser.add_argument("--lr-decay", type=float, default=1.0,
                        help="learning-rate multiplier per PPO update (default: constant)")
    parser.add_argument("--min-lr-factor", type=float, default=0.1,
                        help="minimum learning rate relative to its configured starting rate")
    parser.add_argument("--max-bots", type=int, default=6)
    parser.add_argument("--epochs", type=int, default=4)
    parser.add_argument('--n-episodes', type=int, default=64, help='completed games per PPO rollout (default: 64)')
    parser.add_argument('--minibatch-episodes', type=int, default=16, help='games per optimizer step (default: 16)')
    parser.add_argument('--microbatch-episodes', type=int, default=1, help='whole games per gradient accumulation pass (default: 1)')
    parser.add_argument("--batch-size", type=int, default=64, help="legacy chunk mode: rounds per memory minibatch")
    parser.add_argument("--n-steps", type=int, default=8192,
                        help="chunk mode only: minimum rounds per PPO update (default: 8192)")
    parser.add_argument('--rollout-mode', choices=('episodes', 'chunks'), default='episodes',
                        help='episodes (default): collect --n-episodes games; chunks: legacy --n-steps collection and round batching')
    parser.add_argument("--reward-mode", choices=("gems", "win-loss-shaping"), default="gems",
                        help="gems (default): discounted change in banked gems; win-loss-shaping: previous objective")
    parser.add_argument("--gamma", type=float,
                        help="discount per round (default: 0.9995; also upgrades legacy gem runs)")
    parser.add_argument("--gem-reward-scale", type=float, default=0.001,
                        help="reward per newly banked gem in gems mode (default: 1/1000)")
    parser.add_argument('--symmetric-gem-reward', action=argparse.BooleanOptionalAction, default=False,
                        help='optionally subtract opponent gem gains; default rewards own banked gems only, including resumes')
    parser.add_argument("--shaping-gamma", type=float, default=0.99,
                        help="discount for separate gem-shaping returns; potential coefficient still uses --gamma")
    parser.add_argument("--gae-lambda", type=float, default=0.9995)
    parser.add_argument("--gem-shaping-scale", type=float, default=0.01)
    parser.add_argument("--ent-coeff", type=float, default=0.01)
    parser.add_argument('--actor-batches', type=int, default=4,
                        help='balanced actor batches per rollout per epoch (default: 4); memory minibatches accumulate within each')
    parser.add_argument('--actor-full-batch', action=argparse.BooleanOptionalAction, default=None,
                        help='legacy alias: enabled means --actor-batches 1; disabled uses memory minibatches as actor steps')
    parser.add_argument('--target-kl', type=float, default=0.0,
                        help='optional joint KL backtracking budget; 0 disables (default, including resumes)')
    parser.add_argument('--actor-rank-coeff', type=float, default=0.0,
                        help='optional actor spectral penalty; disabled by default, including resumes')
    parser.add_argument('--critic-rank-coeff', type=float, default=0.0,
                        help='optional critic spectral penalty; disabled by default, including resumes')
    parser.add_argument('--input-symlog', action=argparse.BooleanOptionalAction, default=True,
                        help='compress standardized features using sign(z)*log1p(abs(z)); new agents default on, resumes retain saved setting')
    parser.add_argument('--normalization-half-life', type=float, default=DEFAULT_NORMALIZATION_HALF_LIFE,
                        help='EMA half-life in valid observations per feature; independent of rollout chunk size')
    parser.add_argument('--critic-normalization-half-life', type=float, default=DEFAULT_CRITIC_NORMALIZATION_HALF_LIFE,
                        help='critic EMA half-life per present bot-slot feature')
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--inference-device", default="cpu",
                        help="actor collection device (default: cpu); training uses --device; 'training' shares its device")
    parser.add_argument("--checkpoint", type=Path, help="save trainer after each completed episode batch; existing directory uses latest.pt")
    parser.add_argument("--resume", type=Path, help="load checkpoint and continue; existing directory uses latest.pt")
    parser.add_argument("--opponent-policy", default="starter", help="fixed policy name from opponentPolicies (default: undiluted)")
    parser.add_argument("--sample-opponents", action=argparse.BooleanOptionalAction, default=False,
                        help="draw a policy each episode with probability strength / sum(strengths)")
    parser.add_argument("--opponents-dir", type=Path, default=EXAMPLE_DIR / "opponentPolicies")
    parser.add_argument("--report-every", type=int, default=100, help="game rounds between progress reports")
    parser.add_argument("--winrate-window", type=int, default=100)
    parser.add_argument("--metrics-file", type=Path)
    parser.add_argument("--skip-build", action="store_true")
    parser.add_argument("--add-macros", nargs="+", choices=("shield_ally",), default=[],
                        help="append supported executable macros while retaining learned rows and optimizer state")
    parser.add_argument("--freeze-updates", "--freeze-after-swap", dest="freeze_after_swap", type=int, default=2,
                        help="successful PPO updates training only swapped/new input and output rows, plus critics")
    parser.add_argument("--feature-extractors", nargs="+", help="registered actor feature ports; starter remains available to the critic")
    parser.add_argument('--components-config', type=Path, default=DEFAULT_COMPONENTS_CONFIG,
                        help='JSON feature/macro selection; defaults to GYM/policy_components.json for new PPO policies; explicit use applies it on resume')
    parser.add_argument("--critic-feature-extractors", nargs="+",
                        help="registered critic feature ports; default auto joins starter and active actor fields")
    parser.add_argument("--output-macros", nargs="+", help="registered macro set or PORT:MACRO selections")
    parser.add_argument("--registry", action="append", type=Path, default=[], help="additional C++ port registry")
    parser.add_argument("--swap-request-file", type=Path, help="queued swap request JSON (default beside checkpoint)")
    parser.add_argument("--keep-games", type=int, default=0, help="retain the newest N completed training games; default 0")
    parser.add_argument("--stream-logs", action=argparse.BooleanOptionalAction, default=True, help="stream observations through pipes instead of large log files")
    args = parser.parse_args()
    if args.freeze_after_swap < 0 or args.keep_games < 0:
        parser.error("freeze-updates and keep-games must be nonnegative")
    macro_names = MACRO_NAMES
    explicit = {argument.split("=")[0] for argument in sys.argv[1:] if argument.startswith("--")}
    explicit |= {"--" + argument[5:] for argument in explicit if argument.startswith("--no-")}
    payload = None
    changed_reward_mode = False
    changed_reward_symmetry = False
    if args.resume:
        from checkpoints import load_checkpoint, restore_agent, checkpoint_path
        payload = load_checkpoint(args.resume)
        macro_names = tuple(payload.get("macro_ids", payload.get("macro_names", MACRO_NAMES)))
        if (tuple(payload.get("macro_names", ())) != macro_names
                or tuple(payload.get("feature_names", ())) != tuple(payload.get("agent_config", {}).get("active_feature_ids", FEATURE_NAMES))
                or list(payload.get("nvec", ())) != [len(macro_names)]
                or tuple(payload.get("macro_ids", macro_names)) != macro_names
                or (payload.get("agent_config", {}).get("critic_obs_dim", len(FEATURE_NAMES)) != len(FEATURE_NAMES)
                    and not payload.get("agent_config", {}).get("critic_feature_ids"))):
            parser.error("checkpoint feature/action schema is incompatible with this starter runner")
        previous_mode = payload.get("agent_config", {}).get("reward_mode", payload.get("reward_mode", "win-loss-shaping"))
        if "--reward-mode" not in explicit:
            args.reward_mode = previous_mode
        changed_reward_mode = args.reward_mode != previous_mode
        if payload.get("checkpoint_version") == 2:
            for key, value in payload["run_config"].items():
                if key == 'symmetric_gem_reward':
                    continue  # The current invocation chooses the reward ablation.
                if (key == 'rollout_mode' and '--rollout-mode' not in explicit
                        and payload.get('rollout_collection') != 'episode-batches-v2'):
                    continue  # Older runs adopt complete-episode quotas.
                if "--" + key.replace("_", "-") not in explicit:
                    setattr(args, key, Path(value) if key == "opponents_dir" else value)
            saved = payload["agent_config"]
            for argument, key in (("hidden", "hidden_dim"), ("max_bots", "num_bots"),
                                  ("gae_lambda", "gae_lambda")):
                if "--" + argument.replace("_", "-") in explicit and getattr(args, argument) != saved[key]:
                    parser.error(f"--{argument.replace('_', '-')} must match the resumed checkpoint ({saved[key]})")
                setattr(args, argument, saved[key])
            if "--gem-shaping-scale" not in explicit:
                args.gem_shaping_scale = saved["gem_shaping_scale"]
            elif not changed_reward_mode and args.reward_mode == "win-loss-shaping" and args.gem_shaping_scale != saved["gem_shaping_scale"]:
                parser.error(f"--gem-shaping-scale must match the resumed potential rewards ({saved['gem_shaping_scale']})")
            if "--gamma" not in explicit and not changed_reward_mode:
                args.gamma = saved["gamma"]
            elif not changed_reward_mode and previous_mode == "win-loss-shaping" and args.gamma != saved["gamma"]:
                parser.error(f"--gamma must match the saved potential rewards ({saved['gamma']})")
            saved_scale = saved.get("gem_reward_scale", 0.001)
            if "--gem-reward-scale" not in explicit:
                args.gem_reward_scale = saved_scale
            elif not changed_reward_mode and previous_mode == "gems" and args.gem_reward_scale != saved_scale:
                parser.error(f"--gem-reward-scale must match the resumed checkpoint ({saved_scale})")
            if args.learner_team != payload["run_config"]["learner_team"]:
                parser.error("resumed learner team must match its saved win-rate statistics")
            if args.winrate_window != payload["run_config"]["winrate_window"]:
                parser.error("resumed winrate-window must match its saved statistics")
        args.checkpoint = args.checkpoint or checkpoint_path(args.resume)
    legacy_design = payload is not None and payload.get("training_design_version", 0) < DESIGN_VERSION
    legacy_schedule = payload is not None and payload.get("training_design_version", 0) < 1
    if args.gamma is None or (legacy_schedule and args.reward_mode == "gems" and "--gamma" not in explicit):
        args.gamma = DEFAULT_GEM_GAMMA
    if "--opponent-policy" in explicit and "--sample-opponents" not in explicit:
        args.sample_opponents = False
    if '--n-steps' in explicit and args.rollout_mode != 'chunks':
        parser.error('--n-steps requires --rollout-mode chunks; use --n-episodes for complete-game PPO')
    if "--maps" in explicit and "--random-maps" not in explicit:
        args.random_maps = True
    elif "--map" in explicit and "--random-maps" not in explicit:
        args.random_maps = False
    if min(args.episodes, args.num_envs, args.hidden, args.backbone_input_dim, args.max_bots, args.epochs, args.batch_size,
           args.n_steps, args.n_episodes, args.report_every, args.winrate_window) < 1 or args.max_steps < 0:
        parser.error("counts must be positive and max-steps nonnegative")
    try:
        validate_episode_counts(args.minibatch_episodes, args.microbatch_episodes)
    except ValueError as error:
        parser.error(str(error))
    if not (0 < args.lr_decay <= 1 and 0 < args.min_lr_factor <= 1
            and 0 < args.actor_lr < float("inf") and 0 < args.critic_lr < float("inf")):
        parser.error("learning rates must be finite and positive; decay and minimum factor must be in (0, 1]")
    if not 1 <= args.fuel <= 1_000_000_000:
        parser.error("fuel must be between 1 and 1000000000")
    if not (0 < args.gamma <= 1 and 0 < args.shaping_gamma <= 1 and 0 < args.gae_lambda <= 1):
        parser.error("gamma, shaping-gamma and gae-lambda must be in (0, 1]")
    if not (0 <= args.gem_shaping_scale < float("inf") and 0 <= args.ent_coeff < float("inf")):
        parser.error("shaping scale and entropy coefficient must be finite and nonnegative")
    if not 0 < args.gem_reward_scale < float("inf"):
        parser.error("gem-reward-scale must be finite and positive")
    if not (0 < args.normalization_half_life < float('inf') and
            0 < args.critic_normalization_half_life < float('inf')):
        parser.error('normalization-half-life must be positive and finite')
    if (args.checkpoint or args.resume) and args.agent != "ppo":
        parser.error("checkpoints require --agent ppo")
    try:
        maps = map_pool(args.map, args.random_maps, args.maps, ROOT / "maps")
    except ValueError as error:
        parser.error(str(error))
    if args.random_maps:
        # Save the resolved pool, so newly added files do not change a resume.
        args.maps = [str(path) for path in maps]
    try:
        all_policies = load_opponents(args.opponents_dir)
        if args.sample_opponents:
            policies = [policy for policy in all_policies if policy.strength > 0]
            choose_opponent(policies, random.Random(0))  # Validate the sum without consuming the training RNG.
        else:
            policies = [policy for policy in all_policies if policy.name == args.opponent_policy]
            if not policies:
                parser.error(f"unknown opponent {args.opponent_policy}; available: {[p.name for p in all_policies]}")
    except (ValueError, KeyError) as error:
        parser.error(str(error))

    sys.path.insert(0, str(ROOT / "GymTest/python"))
    import numpy as np
    from gymtest import CamBCEnv
    agent = buffer = inference_policy = warmup = None
    pre_swap_updates = 0
    if args.agent == "ppo":
        import torch
        from checkpoints import save_checkpoint
        ppo = load_ppo()
        torch.manual_seed(args.seed)
        torch.set_num_threads(1)
        from component_workflow import plan_interface
        try:
            component_selection = resolve_component_selection(
                payload=payload, config_path=args.components_config,
                apply_config='--components-config' in explicit,
                feature_extractors=args.feature_extractors,
                critic_feature_extractors=args.critic_feature_extractors,
                output_macros=args.output_macros, registry_paths=args.registry)
            initial_plan = (plan_interface(None, component_selection['feature_extractors'],
                            component_selection['output_macros'], component_selection['registry_paths'],
                            critic_feature_extractors=component_selection['critic_feature_extractors'])
                            if payload is None else None)
        except (ValueError, KeyError, OSError) as error:
            parser.error(str(error))
        fallback = dict(obs_dim=len(FEATURE_NAMES), hidden_dim=args.hidden, out=len(macro_names),
                        macro_ids=list(macro_names),
                        feature_ids=list(FEATURE_NAMES),
                        critic_feature_ids=list(FEATURE_NAMES),
                        backbone_input_dim=args.backbone_input_dim,
                        actor_lr=args.actor_lr, critic_lr=args.critic_lr,
                        lr_decay=args.lr_decay, min_lr_factor=args.min_lr_factor,
                        num_bots=args.max_bots, n_steps=args.n_steps, epochs=args.epochs,
                        n_episodes=args.n_episodes if args.rollout_mode == 'episodes' else None,
                        minibatch_episodes=args.minibatch_episodes, microbatch_episodes=args.microbatch_episodes,
                        batch_size=args.batch_size, ent_coeff=args.ent_coeff, gamma=args.gamma,
                        gae_lambda=args.gae_lambda, gem_shaping_scale=args.gem_shaping_scale,
                        shaping_gamma=args.shaping_gamma,
                        reward_mode=args.reward_mode, gem_reward_scale=args.gem_reward_scale,
                        critic_obs_dim=len(FEATURE_NAMES), actor_rank_coeff=args.actor_rank_coeff,
                        critic_rank_coeff=args.critic_rank_coeff, symmetric_gem_reward=args.symmetric_gem_reward)
        if initial_plan is not None:
            # Construct a fresh actor/critic with the complete selected interface.
            # Fresh weights need neither a starter-only stage nor swap warmup.
            fallback.update(obs_dim=len(initial_plan['active_features']),
                            out=len(initial_plan['macro_ids']), macro_ids=initial_plan['macro_ids'],
                            active_macro_ids=initial_plan['active_macros'],
                            feature_ids=initial_plan['active_features'],
                            critic_obs_dim=len(initial_plan['critic_features']),
                            critic_feature_ids=initial_plan['critic_features'])
        if payload:
            overrides = {}
            for argument in ("shaping_gamma", "reward_mode", "gamma", "gem_reward_scale", "gem_shaping_scale", "symmetric_gem_reward"):
                if ("--" + argument.replace("_", "-") in explicit or (changed_reward_mode and argument != "shaping_gamma")
                        or (argument == 'symmetric_gem_reward' and args.reward_mode == 'gems')
                        or (legacy_schedule and argument == "gamma" and args.reward_mode == "gems")):
                    overrides[argument] = getattr(args, argument)
            agent, buffer = restore_agent(payload, ppo, args.device, fallback, config_overrides=overrides)
            changed_reward_symmetry = (agent.reward_mode == 'gems' and
                agent.symmetric_gem_reward != payload.get('agent_config', {}).get('symmetric_gem_reward', False))
            if changed_reward_symmetry:
                discarded = sum(len(ep['rounds']) for ep in payload.get('pending_episodes', []))
                print(f'gem reward symmetry changed: symmetric={agent.symmetric_gem_reward}; '
                      f'weights/Adam retained; discarded_old_objective_rounds={discarded}', flush=True)
            if changed_reward_mode:
                discarded = sum(len(ep["rounds"]) for ep in payload.get("pending_episodes", []))
                print(f"objective changed: {previous_mode} -> {agent.reward_mode}; actor state retained, "
                      f"value estimators reset, discarded_old_objective_rounds={discarded}", flush=True)
            if agent.shaping_critic is not None and not any(key.startswith("shaping_critic.") for key in payload["state_dict"]):
                print("added shaping-value critic: fresh value weights/Adam moments; existing model state preserved", flush=True)
            if payload.get("checkpoint_version") == 2:
                for key in ("n_steps", "epochs", "batch_size", "ent_coeff"):
                    if "--" + key.replace("_", "-") in explicit:
                        setattr(agent, key, getattr(args, key))
                print(f"resumed trainer: updates={payload['policy_updates']} pending_rounds={len(buffer) if buffer else 0}", flush=True)
            else:
                print("loaded older weights-only checkpoint: fresh optimizers, statistics and sampler", flush=True)
            args.max_bots = agent.num_bots
        else:
            from gymnasium import spaces
            agent = ppo.PPOAgent(**fallback, device=args.device,
                                 action_space=spaces.MultiDiscrete([fallback['out']]))
        for key in ('n_episodes', 'minibatch_episodes', 'microbatch_episodes'):
            if payload and '--' + key.replace('_', '-') not in explicit:
                setattr(args, key, payload.get('agent_config', {}).get(key) or getattr(args, key))
        try:
            validate_episode_counts(args.minibatch_episodes, args.microbatch_episodes)
        except ValueError as error:
            parser.error(str(error))
        # Old pending chunks are still on-policy. Consume them once under the
        # saved round batching before switching to complete-game batches.
        if args.rollout_mode == 'episodes' and buffer is not None and any(
                not (ep.terminated or ep.truncated) for ep in buffer.episodes):
            agent.n_episodes = None
            result = agent.train_step(buffer, force=True)
            if not result.succeeded:
                parser.error('saved rollout fragments could not be consumed before episode batching')
            pre_swap_updates += 1
            buffer = None
            print('Consumed saved rollout fragments before switching to episode batching', flush=True)
        agent.n_episodes = args.n_episodes if args.rollout_mode == 'episodes' else None
        agent.minibatch_episodes, agent.microbatch_episodes = args.minibatch_episodes, args.microbatch_episodes
        if args.actor_batches < 1:
            parser.error('actor-batches must be positive')
        if '--actor-batches' in explicit:
            if '--actor-full-batch' in explicit or '--no-actor-full-batch' in explicit:
                parser.error('choose actor-batches or the legacy actor-full-batch option, not both')
            agent.actor_batches = args.actor_batches
        elif '--actor-full-batch' in explicit or '--no-actor-full-batch' in explicit:
            agent.actor_full_batch = args.actor_full_batch
        elif not payload:
            agent.actor_batches = args.actor_batches
        agent.target_kl = None if args.target_kl == 0 else args.target_kl
        if agent.target_kl is not None and not 0 < agent.target_kl < float('inf'):
            parser.error('target-kl must be zero (disabled), or positive and finite')
        for name in ('actor_rank_coeff', 'critic_rank_coeff'):
            value = getattr(args, name)
            if not 0 <= value < float('inf'):
                parser.error(name.replace('_', '-') + ' must be finite and nonnegative')
            setattr(agent, name, value)
        if agent.n_episodes is not None:
            print(f'episode PPO: rollout={agent.n_episodes} minibatch={agent.minibatch_episodes} '
                  f'microbatch={agent.microbatch_episodes}; target_joint_kl={agent.target_kl}', flush=True)
        else:
            print(f'legacy chunk PPO: minimum_rounds={agent.n_steps} actor_batches={agent.actor_batches} '
                  f'target_joint_kl={agent.target_kl}', flush=True)
        print(f'spectral entropy regularization: actor={agent.actor_rank_coeff} critic={agent.critic_rank_coeff}', flush=True)
        configure_learning_rates(agent,
            actor_lr=args.actor_lr if "--actor-lr" in explicit else None,
            critic_lr=args.critic_lr if "--critic-lr" in explicit else None,
            decay=args.lr_decay if legacy_schedule or "--lr-decay" in explicit else None,
            min_factor=args.min_lr_factor if legacy_schedule or "--min-lr-factor" in explicit else None,
            reset=legacy_schedule)
        from macro_warmup import MacroWarmup
        from component_workflow import plan_interface, apply_plan, build_interface, select_features, validate_plan
        previous_plan = plan_interface(payload) if payload is not None else initial_plan
        if payload and payload.get('training_interface',{}).get('port_revisions'):
            previous_plan['config']['port_revisions'] = payload['training_interface']['port_revisions']
        try:
            interface_plan = plan_interface(payload, component_selection['feature_extractors'],
                requested_macro_components(previous_plan, agent.active_macro_ids,
                                           component_selection['output_macros'], args.add_macros),
                component_selection['registry_paths'],
                critic_feature_extractors=component_selection['critic_feature_extractors'])
        except (ValueError, KeyError, OSError) as error:
            parser.error(str(error))
        validate_plan(agent, interface_plan, args.freeze_after_swap)
        try:
            library, bridges, opponent_modules, hashes = build_interface(interface_plan, policies, args.skip_build)
        except (ValueError, OSError) as error:
            parser.error(str(error))
        if payload and payload.get("macro_warmup", {}).get("remaining", 0):
            warmup = MacroWarmup(agent, **payload["macro_warmup"])
        changed = payload is not None and plan_changes_agent(agent, interface_plan, previous_plan)
        if changed:
            if buffer is not None and len(buffer):
                result = agent.train_step(buffer, force=True)
                if not result.succeeded: parser.error("pending rollouts could not be consumed")
                if warmup is not None: warmup.after_update()
                pre_swap_updates += 1
                buffer = None
            if warmup is not None: warmup.finish()
            warmup = apply_plan(agent, interface_plan, args.freeze_after_swap, previous_plan)
            print(f"component swap: macros={agent.active_macro_ids} features={agent.active_feature_ids} freeze_updates={warmup.remaining}", flush=True)
        critic_names = tuple(interface_plan["critic_features"])
        buffer, layout_changed = upgrade_layout(agent, buffer, critic_names, args.backbone_input_dim,
                                                old_critic_features=FEATURE_NAMES)
        critic_upgraded = agent.enable_critic_input_projector()
        if critic_upgraded:
            print("critic upgraded: fresh normalized signed/gated value estimator and Adam state; "
                  "actor weights/Adam, pending observations, run ID and counters retained", flush=True)
        if legacy_design or layout_changed:
            print(f"training design upgraded: critic_features={agent.critic_obs_dim} critic_dim={agent.critic_dim} "
                  f"projection_width={agent.backbone_input_dim} gem_gamma={agent.gamma}; "
                  "actor weights/Adam retained; critic migration reported separately", flush=True)
        normalization_request = normalization_change_request(
            agent, resumed=bool(payload), explicit=explicit, symlog=args.input_symlog,
            half_life=args.normalization_half_life, critic_half_life=args.critic_normalization_half_life)
        changed_normalization = normalization_request is not None and (
            agent.input_symlog != normalization_request['symlog'] or
            agent.normalization_half_life != normalization_request['half_life'] or
            agent.critic_normalization_half_life != normalization_request['critic_half_life'] or
            agent.normalization_frozen)
        if changed_normalization and buffer is not None and len(buffer):
            result = agent.train_step(buffer, force=True)
            if not result.succeeded:
                parser.error('pending old-normalization rollouts could not be consumed')
            pre_swap_updates += 1
            if warmup is not None:
                warmup.after_update()
            buffer = None
            print('Consumed pending rollouts with their saved preprocessing before changing normalization', flush=True)
        if normalization_request is not None:
            configure_adaptive_normalization(agent, **normalization_request)
        macro_names = tuple(agent.macro_ids)
        print(f"policy components: {component_selection['source']}; "
              f"actor_features={len(agent.active_feature_ids)} critic_features={agent.critic_obs_dim} "
              f"active_macros={len(agent.active_macro_ids)} registered_macros={len(agent.macro_ids)}", flush=True)
        inference_device = agent.device if args.inference_device == "training" else torch.device(args.inference_device)
        inference_policy = agent if inference_device == agent.device else agent.create_inference_policy(inference_device)
        print(f"training device={agent.device} inference device={inference_policy.device} "
              f"actor batch size<=num_envs={args.num_envs}", flush=True)
        args.reward_mode, args.gamma, args.gem_reward_scale = agent.reward_mode, agent.gamma, agent.gem_reward_scale
        print(f"input projector={'enabled' if agent.use_input_projector else 'legacy direct input'} "
              f"active_features={agent.obs_dim} backbone_input_dim={agent.backbone_input_dim} "
              f"input_gating={agent.use_input_projector and agent.input_gating}", flush=True)
        print(f"learning rates actor={agent.actor_optim.param_groups[0]['lr']:.6g} "
              f"critic={agent.critic_optim.param_groups[0]['lr']:.6g} "
              f"decay={agent.actor_lr_scheduler.gamma} floor_factor={agent.min_lr_factor}; "
              f"normalization={normalization_status(agent)}; "
              f"symlog={agent.input_symlog}; "
              f"{'statistics retained' if agent.normalization_frozen else 'statistics update after PPO'}", flush=True)
        print(f"critic input projector=enabled raw_inputs={agent.critic_dim} "
              f"projection_width={agent.critic_backbone_input_dim} "
              f"normalization=own {normalization_status(agent, critic=True)}; "
              "observations=previous-round team views", flush=True)
        if args.rollout_mode == 'chunks':
            print(f"rollout chunks={agent.n_steps} rounds across games; unfinished episodes bootstrap "
                  "at complete-round boundaries and continue in the same engines", flush=True)
        if agent.reward_mode == "gems":
            print(f"reward mode=gems gamma={agent.gamma} gem_reward_scale={agent.gem_reward_scale} "
                  f"reward_score_cap={agent.winning_gems + 1} symmetric={agent.symmetric_gem_reward}", flush=True)
        else:
            print(f"reward mode=win-loss-shaping gamma={agent.gamma} shaping_gamma={agent.shaping_gamma} "
                  f"gem_shaping_scale={agent.gem_shaping_scale}", flush=True)
    else:
        agent = HeuristicStarterAgent()

    if args.agent != "ppo":
        from component_workflow import plan_interface, build_interface, select_features
        interface_plan = plan_interface()
        try:
            library, bridges, opponent_modules, hashes = build_interface(interface_plan, policies, args.skip_build)
        except (ValueError, OSError) as error:
            parser.error(str(error))
    total_strength = sum(p.strength for p in policies)
    for policy in policies:
        probability = policy.strength / total_strength if args.sample_opponents else 1.0
        print(f"opponent={policy.name} kind={policy.kind} random_probability={policy.random_probability} "
              f"strength={policy.strength} episode_probability={probability:.6f}", flush=True)

    full_resume = payload is not None and payload.get("checkpoint_version") == 2
    run_id = payload["metrics_run_id"] if full_resume else uuid.uuid4().hex
    metrics_path = args.metrics_file or (Path(payload["metrics_file"]) if full_resume else
                                       EXAMPLE_DIR / "runs/starter-macro-ppo" / f"winrate-{run_id}.csv")
    winrates = WinRateTracker.from_state_dict(payload["winrates"]) if full_resume else WinRateTracker(args.learner_team, args.winrate_window)
    gem_stats = GemTracker.from_state_dict(payload["gem_stats"]) if full_resume else GemTracker(args.winrate_window)
    per_opponent = {name: WinRateTracker.from_state_dict(state) for name, state in payload["per_opponent"].items()} if full_resume else {}
    policy_updates = payload["policy_updates"] if full_resume else 0
    policy_updates += pre_swap_updates
    completed = payload["completed_episodes"] if full_resume else 0
    next_seed = payload["next_seed"] if full_resume and "--seed" not in explicit else args.seed
    if not 0 <= next_seed <= 2**64 - args.episodes:
        parser.error("episode seeds must fit uint64")
    sampler = random.Random(args.seed)
    if full_resume:
        sampler.setstate(payload["opponent_rng_state"])
    map_sampler = random.Random(f"maps:{args.seed}")
    if full_resume and "map_rng_state" in payload:
        map_sampler.setstate(payload["map_rng_state"])
    print(f"maps={'uniform per episode' if args.random_maps else 'fixed'}: "
          + ", ".join(path.name for path in maps), flush=True)
    elapsed_before = payload["elapsed_seconds"] if full_resume else 0.0
    run_started = time.perf_counter()
    last_swap_request_id = payload.get('last_swap_request_id') if payload else None

    def make_env(env_id, configuration):
        policy_name, map_file = configuration
        return CamBCEnv(engine=ROOT / ".venv/bin/cambc", library=library,
                        bridge=bridges[policy_name], opponent=opponent_modules[policy_name], map=map_file,
                        work_dir=EXAMPLE_DIR / "runs/starter-macro-ppo" / run_id / f"env-{env_id}",
                        learner_team=args.learner_team, max_steps=args.max_steps,
                        fuel=args.fuel,
                        compact_observations=args.agent == "ppo",
                        negotiate_spaces=False,
                        stream_logs=args.stream_logs, keep_artifacts=args.keep_games > 0)

    def persist():
        if not args.checkpoint:
            return
        metadata = dict(macro_names=macro_names, feature_names=tuple(agent.active_feature_ids),
                        training_design_version=DESIGN_VERSION,
                        rollout_collection=('episode-batches-v2' if args.rollout_mode == 'episodes' else 'round-chunks-v1'),
                        training_interface=interface_plan["config"],
                        actor_interface={"feature_extractors": interface_plan["config"]["feature_extractors"],
                                         "output_macros": interface_plan["config"]["canonical_macros"]},
                        last_swap_request_id=last_swap_request_id,
                        feature_schema="starter-v1-handles", critic_observation_lag=1,
                        metrics_file=str(metrics_path.resolve()), metrics_run_id=run_id,
                        policy_updates=policy_updates, completed_episodes=completed, next_seed=next_seed,
                        elapsed_seconds=elapsed_before + time.perf_counter() - run_started,
                        opponent_rng_state=sampler.getstate(), map_rng_state=map_sampler.getstate(),
                        winrates=winrates.state_dict(),
                        gem_stats=gem_stats.state_dict(), per_opponent={k: v.state_dict() for k, v in per_opponent.items()},
                        opponent_policies=[dict(name=p.name, kind=p.kind, random_probability=p.random_probability, strength=p.strength,
                                               bridge_sha256=hashes[p.name]) for p in policies],
                        run_config={key: str(getattr(args, key)) if isinstance(getattr(args, key), Path) else getattr(args, key)
                                    for key in ("map", "random_maps", "maps", "seed", "learner_team", "max_steps", "agent", "winrate_window",
                                                "sample_opponents", "opponent_policy", "opponents_dir", "inference_device", "fuel", "rollout_mode")})
        if warmup is not None:
            metadata["macro_warmup"] = warmup.state_dict()
        save_checkpoint(args.checkpoint, agent, buffer, metadata)

    def update_rollout(*, force=False):
        nonlocal buffer, policy_updates
        if args.agent != 'ppo' or buffer is None or (not agent.rollout_ready(buffer) and not force):
            return False
        calibrated = calibrate_from_rollout(agent, buffer)
        rounds = len(buffer)
        if calibrated:
            print(f"normalization calibrated {len(calibrated)} feature(s); "
                  f"discarded {rounds} calibration rounds and recollecting before PPO", flush=True)
            buffer = None
        else:
            result = agent.train_step(buffer, force=force)
            print(f"PPO: {result} rollout_episodes={len(buffer.episodes)} rollout_rounds={rounds}", flush=True)
            if not result.succeeded:
                return False
            policy_updates += 1
            update_metrics.record(run_id, policy_updates, rounds, result)
            buffer = None
            if warmup is not None and warmup.remaining:
                warmup.after_update()
                print(f"actor warmup updates remaining={warmup.remaining}", flush=True)
        if inference_policy is not agent:
            inference_policy.sync_from(agent)
        return True

    if args.agent == "ppo" and (changed_reward_symmetry or legacy_design or critic_upgraded or layout_changed or changed or changed_normalization or args.add_macros or args.feature_extractors or args.critic_feature_extractors or args.output_macros):
        persist()
    from artifacts import prune_completed
    from checkpoints import checkpoint_path
    request_path = args.swap_request_file or (checkpoint_path(args.checkpoint or args.resume).with_suffix(".swap-request.json") if args.checkpoint or args.resume else None)
    if args.agent == 'ppo' and request_path is not None:
        request_path.parent.mkdir(parents=True,exist_ok=True)
        checkpoint_path(args.checkpoint or args.resume).with_suffix('.trainer.json').write_text(json.dumps(dict(
            pid=os.getpid(),request_file=str(request_path.resolve()),stream_logs=args.stream_logs,keep_games=args.keep_games))+'\n')
        processing=request_path.with_suffix('.processing.json')
        if processing.exists() and not request_path.exists():
            request=json.loads(processing.read_text())
            if request.get('request_id') and request['request_id']==last_swap_request_id:
                request_path.with_suffix('.result.json').write_text(json.dumps(dict(status='applied',request_id=last_swap_request_id,
                    policy_updates=policy_updates,features=list(agent.active_feature_ids),macros=list(agent.macro_ids),
                    freeze_updates=warmup.remaining if warmup else 0, recovered=True),indent=2)+'\n')
                processing.unlink()
            else:
                processing.replace(request_path)
    target = completed + args.episodes
    with (WinRateCSV(metrics_path, run_id=run_id) as metrics,
          MacroUsageCSV(macro_metrics_path(metrics_path)) as macro_metrics,
          UpdateMetricsCSV(metrics_path) as update_metrics,
          CamBCVectorEnv(args.num_envs, make_env) as vector):
        print("metrics CSV:", metrics.path.resolve(), flush=True)
        while completed < target:
            # Consume any saved sealed data before opening new per-game buffers.
            # Episode mode keeps one policy fixed until the whole wave ends.
            update_rollout()
            contexts, requests = {}, {}
            wave_size = collection_wave_size(args.num_envs, target - completed,
                                            len(buffer.episodes) if buffer is not None else 0,
                                            agent.n_episodes if args.agent == 'ppo' else None)
            for env_id in range(wave_size):
                policy = choose_opponent(policies, sampler) if args.sample_opponents else policies[0]
                map_file = map_sampler.choice(maps) if args.random_maps else maps[0]
                contexts[env_id] = dict(episode=completed + env_id + 1, seed=next_seed, policy=policy,
                                        map=map_file,
                                        counts=Counter(), macros=Counter(), gems=GemViews(), reported=None)
                requests[env_id] = (next_seed, (policy.name, str(map_file)))
                next_seed += 1
            resets = vector.reset_at(requests)
            for env_id, (observation, info) in resets.items():
                context, env = contexts[env_id], vector.envs[env_id]
                if env.observation_space.shape != (len(interface_plan["native_features"]),) or list(env.action_space.nvec) != [len(macro_names)]:
                    raise RuntimeError(f"runner requires {len(interface_plan['native_features'])} native features and MultiDiscrete([{len(macro_names)}]); rebuild")
                if info["raw_observation"]["macro_names"] != list(macro_names):
                    raise RuntimeError("native macro labels differ from the checkpoint; rebuild the selected interface")
                bot_ids = tuple(sorted((info["team"], bot) for bot in info["raw_observation"]["snapshot"]["roster"]))
                if len(bot_ids) > args.max_bots:
                    raise ValueError(f"draft has {len(bot_ids)} bots; increase --max-bots={args.max_bots}")
                context.update(observation=observation, info=info, runner_pid=env.runner_pid,
                               starts=env.engine_starts, started=time.perf_counter())
                if args.agent == "ppo":
                    context["buffer"] = agent.create_rollout_buffer(bot_ids)
                    context["buffer"].begin_episode()
                context["gems"].observe(info)
                print(f"episode={context['episode']} env={env_id} seed={context['seed']} "
                      f"map={context['map'].name} opponent={context['policy'].name} "
                      f"bots={bot_ids} runner_pid={env.runner_pid}", flush=True)
            active = set(contexts)
            draining = False
            while active:
                ids = sorted(active)
                if args.agent == 'ppo' and args.rollout_mode == 'chunks':
                    ready_rounds = (len(buffer) if buffer is not None else 0) + sum(
                        contexts[i]['buffer'].completed_rounds for i in active)
                    draining = draining or ready_rounds >= agent.n_steps
                    if draining:
                        # Freeze games already at a boundary; finish only the
                        # remaining joint rounds with the same actor snapshot.
                        ids = [i for i in ids if not contexts[i]['buffer'].at_round_boundary]
                        if not ids:
                            continuations = {}
                            for i in sorted(active):
                                part = contexts[i]['buffer']
                                episode, continuations[i] = part.finish_chunk()
                                if buffer is None:
                                    buffer = agent.create_rollout_buffer(episode.bot_ids)
                                buffer.episodes.append(episode)
                            if not update_rollout():
                                raise RuntimeError('a full rollout chunk could not be consumed')
                            for i, continuation in continuations.items():
                                part = agent.create_rollout_buffer(continuation['bot_ids'])
                                part.begin_episode(continuation=continuation)
                                contexts[i]['buffer'] = part
                            draining = False
                            continue
                states = np.stack([select_features(contexts[i]["observation"], interface_plan, agent.active_feature_ids if args.agent=="ppo" else FEATURE_NAMES) for i in ids])
                masks = np.stack([np.asarray(contexts[i]["info"]["macro_eligibility"], dtype=bool) for i in ids])
                if args.agent == "ppo":
                    action_tensors, log_tensors = inference_policy.take_action(states, masks)
                    actions, logs = action_tensors.cpu().numpy(), log_tensors.cpu().numpy()
                else:
                    actions = np.stack([agent.act(contexts[i]["observation"], contexts[i]["info"]) for i in ids])
                    logs = np.zeros(len(ids))
                try:
                    results = vector.step_at(dict(zip(ids, actions)))
                except VectorEnvError as error:
                    failed = contexts[error.env_id]
                    turn = failed["info"]
                    selected = int(actions[ids.index(error.env_id), 0])
                    hint = ("; --fuel covers observation extraction, eligibility and macro execution; "
                            "resume with a higher budget or reduce component cost"
                            if "exceeded fuel" in str(error) else "")
                    raise RuntimeError(
                        f"step failed env={error.env_id} seed={failed['seed']} map={failed['map'].name} "
                        f"opponent={failed['policy'].name} bot={(turn['team'], turn['bot_id'])} "
                        f"round={turn['round']} macro={macro_names[selected]} fuel={args.fuel}: "
                        f"{error}{hint}") from error
                for batch_index, env_id in enumerate(ids):
                    context, env = contexts[env_id], vector.envs[env_id]
                    info, action = context["info"], actions[batch_index]
                    identity, round_number = (info["team"], info["bot_id"]), info["round"]
                    observation, reward, terminated, truncated, next_info = results[env_id]
                    if env.runner_pid != context["runner_pid"] or env.engine_starts != context["starts"]:
                        raise RuntimeError("engine restarted during an episode")
                    if next_info["action_status"] not in ("ok", "engine_terminal"):
                        raise RuntimeError(f"macro failed env={env_id} bot={identity} round={round_number} "
                                           f"macro={macro_names[int(action[0])]}: {next_info['action_status']}")
                    context["counts"][identity] += 1
                    context["macros"][macro_names[int(action[0])]] += 1
                    if args.agent == "ppo":
                        snapshot = info["raw_observation"]["snapshot"]
                        next_score = submitted_score_after_step(next_info, args.learner_team, required=agent.reward_mode == "gems")
                        extra = {"next_ally_score": next_score} if next_score is not None else {}
                        if agent.reward_mode == 'gems' and agent.symmetric_gem_reward:
                            extra.update(enemy_score=snapshot['enemy_score'],
                                         next_enemy_score=submitted_score_after_step(next_info, args.learner_team, opponent=True))
                        context["buffer"].append(dict(round=round_number, team=identity[0], bot_id=identity[1],
                            state=states[batch_index], action=action, log_prob=float(logs[batch_index]), reward=reward,
                            action_mask=masks[batch_index], critic_state=select_features(context["observation"], interface_plan, agent.critic_feature_ids),
                            gems=snapshot["gems"], ally_score=snapshot["ally_score"], **extra))
                    context["gems"].observe(next_info)
                    if context["reported"] != round_number and (round_number == 1 or round_number % args.report_every == 0):
                        gems = context["gems"].snapshot()
                        print(f"episode={context['episode']} env={env_id} round={round_number} bot={identity} "
                              f"gems={gems['learner_submitted_gems']}:{gems['opponent_submitted_gems']} "
                              f"difference={gems['gem_difference']} macro={macro_names[int(action[0])]}", flush=True)
                        context["reported"] = round_number
                    context.update(observation=observation, info=next_info)
                    if not (terminated or truncated):
                        continue
                    active.remove(env_id)
                    completed += 1
                    policy = context["policy"]
                    stats = winrates.record(terminated=terminated, truncated=truncated, outcome=next_info["outcome"])
                    tracker = per_opponent.setdefault(policy.name, WinRateTracker(args.learner_team, args.winrate_window))
                    opponent_stats = tracker.record(terminated=terminated, truncated=truncated, outcome=next_info["outcome"])
                    gems = context["gems"].snapshot()
                    gem_means = gem_stats.record(gems)
                    metrics.record(stats, elapsed_seconds=elapsed_before + time.perf_counter() - run_started,
                        episode=context["episode"], seed=context["seed"], learner_team=args.learner_team, agent=args.agent,
                        opponent=policy.name, opponent_bridge_sha256=hashes[policy.name], map=str(context["map"]),
                        policy_updates=policy_updates, bot_actions=sum(context["counts"].values()),
                        terminated=terminated, truncated=truncated, outcome=next_info["outcome"], environment_reward=reward,
                        env_id=env_id, opponent_random_probability=policy.random_probability, opponent_strength=policy.strength,
                        opponent_win_rate=opponent_stats["cumulative_win_rate"],
                        opponent_finished_matches=opponent_stats["finished_matches"], **gems, **gem_means)
                    print(f"episode={context['episode']} env={env_id} opponent={policy.name} "
                          f"bot_actions={sum(context['counts'].values())} elapsed={time.perf_counter() - context['started']:.2f}s "
                          f"terminated={terminated} truncated={truncated} outcome={next_info['outcome']} "
                          f"gems={gems['learner_submitted_gems']}:{gems['opponent_submitted_gems']} "
                          f"difference={gems['gem_difference']} "
                          f"rolling_gems={gem_means['rolling_mean_learner_gems']:.2f}:{gem_means['rolling_mean_opponent_gems']:.2f} "
                          f"rolling_gem_difference={gem_means['rolling_mean_gem_difference']:.2f}", flush=True)
                    print(WinRateTracker.report(stats), flush=True)
                    print(f"vs {policy.name}: " + WinRateTracker.report(opponent_stats), flush=True)
                    print("macro selections:", dict(context["macros"]), flush=True)
                    macro_metrics.record(run_id, context["episode"],
                                         {name: context["macros"][name] for name in macro_names},
                                         sum(context["counts"].values()))
                    if args.agent == "ppo":
                        episode_buffer = context["buffer"]
                        episode = episode_buffer.finish_episode(terminated=terminated, truncated=truncated)
                        print(f"final_segment_rounds={len(episode.rounds) if episode else 0} "
                              f"discarded_bot_actions={episode_buffer.last_discarded_bot_turns} critic_dim={agent.critic_dim}", flush=True)
                        if episode is not None:
                            if buffer is None:
                                buffer = agent.create_rollout_buffer(episode.bot_ids)
                            buffer.episodes.append(episode)
                            if agent.reward_mode == "gems":
                                discounted = float((agent.gamma ** np.arange(len(episode.rounds))) @ episode.rewards)
                                print(f"banked_gem_change={episode.gem_rewards.sum():.0f} "
                                      + (f"opponent_banked_gem_change={episode.opponent_gem_rewards.sum():.0f} " if episode.symmetric_gem_reward else '')
                                      + f"rewarded_net_gem_change={episode.rewards.sum() / agent.gem_reward_scale:.0f} "
                                      f"training_reward_sum={episode.rewards.sum():.4f} "
                                      f"discounted_training_reward={discounted:.6g}", flush=True)
                            else:
                                shaping_discount = agent.shaping_gamma if agent.shaping_gamma is not None else agent.gamma
                                shaping_discounted_sum = float((shaping_discount ** np.arange(len(episode.rounds))) @ episode.shaping_rewards)
                                print(f"environment_reward_sum={episode.environment_rewards.sum():.4f} "
                                      f"shaping_reward_sum={episode.shaping_rewards.sum():.4f} "
                                      f"shaping_discounted_reward_sum={shaping_discounted_sum:.4f}", flush=True)
                    if terminated and args.keep_games:
                        print("replay:", env.last_replay_path, flush=True)
            update_rollout(force=request_path is not None and request_path.exists())
            persist()
            if args.agent == "ppo" and request_path is not None and request_path.exists() and buffer is None:
                processing = request_path.with_suffix('.processing.json')
                request_path.replace(processing)
                request = {}
                try:
                    request = json.loads(processing.read_text())
                    replacement = plan_interface({"macro_ids": list(agent.macro_ids), "training_interface": interface_plan["config"]},
                                                 request.get("feature_extractors"), request.get("output_macros"), request.get("registry_paths", []),
                                                 critic_feature_extractors=request.get("critic_feature_extractors"))
                    validate_plan(agent, replacement, request.get("freeze_updates", 2))
                    built = build_interface(replacement, policies)
                    if warmup is not None: warmup.finish()
                    warmup = apply_plan(agent, replacement, request.get("freeze_updates", 2), interface_plan)
                    _, _ = upgrade_layout(agent, None, tuple(replacement["critic_features"]),
                                          args.backbone_input_dim, old_critic_features=FEATURE_NAMES)
                    vector.clear()
                    library, bridges, opponent_modules, hashes = built
                    interface_plan = replacement
                    macro_names = tuple(agent.macro_ids)
                    inference_policy = agent if inference_device == agent.device else agent.create_inference_policy(inference_device)
                    last_swap_request_id=request.get('request_id')
                    persist()
                    status = dict(status="applied", policy_updates=policy_updates, macros=list(agent.macro_ids),
                                  features=list(agent.active_feature_ids), freeze_updates=warmup.remaining)
                    print("component swap applied:", status, flush=True)
                except (ValueError, KeyError, OSError, subprocess.CalledProcessError) as error:
                    status = dict(status="failed", error=str(error))
                    print("component swap rejected:", error, flush=True)
                status['request_id'] = request.get('request_id')
                request_path.with_suffix(".result.json").write_text(json.dumps(status, indent=2)+"\n")
                processing.unlink()
            vector.clear()
            # With zero retention, native handles remove exactly their own game
            # folders. A global sweep is unnecessary and can touch other runs.
            if args.keep_games:
                prune_completed(EXAMPLE_DIR / "runs/starter-macro-ppo" / run_id, keep=args.keep_games, apply=True)
    if args.checkpoint:
        print("checkpoint:", args.checkpoint, flush=True)
    if args.agent == "ppo" and buffer is not None:
        threshold = (f'--n-episodes={agent.n_episodes}' if agent.n_episodes is not None else f'--n-steps={agent.n_steps}')
        print(f"{len(buffer.episodes)} completed episodes ({len(buffer)} rounds) below {threshold}; "
              + ("saved in checkpoint for continuation" if args.checkpoint else "not saved (provide --checkpoint)"), flush=True)


if __name__ == "__main__":
    main()
