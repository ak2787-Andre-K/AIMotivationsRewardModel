"""PPO continuation checkpoints, saved only between complete episode batches."""
from dataclasses import fields
import copy
from pathlib import Path
import numpy as np
import torch
from gymnasium import spaces
from repository_paths import local_metadata, portable_metadata


def checkpoint_path(path):
    path = Path(path).expanduser()
    return path / "latest.pt" if path.is_dir() else path


def agent_config(agent):
    config = {key: getattr(agent, key) for key in (
        "obs_dim", "critic_obs_dim", "n_steps", "n_episodes", "minibatch_episodes", "microbatch_episodes", "epochs", "batch_size", "eps",
        "ent_coeff", "policy_kl_coeff", "clipnorm", "gamma", "shaping_gamma", "gae_lambda", "gem_shaping_scale", "num_bots",
        "reward_mode", "gem_reward_scale", "winning_gems", "symmetric_gem_reward", "min_lr_factor", "normalization_frozen", "critic_feature_ids",
        "input_symlog", "normalization_half_life", "critic_normalization_half_life", "actor_batches", "target_kl",
        "actor_rank_coeff", "critic_rank_coeff",
        "critic_input_projector", "critic_backbone_input_dim", "critic_input_embedding_dim", "critic_input_gating")}
    config["critic_input_feature_ids"] = (list(agent.critic.input_projector.feature_map)
                                          if agent.critic_input_projector else None)
    config.update(hidden_dim=agent.actor.layers[0].out_features, out=sum(agent.nvec),
                  embedding_dim=agent.embedding_dim, macro_ids=list(agent.macro_ids),
                  active_macro_ids=list(agent.active_macro_ids), action_revision=agent.action_revision,
                  input_projector=agent.use_input_projector, feature_ids=list(agent.feature_ids),
                  active_feature_ids=list(agent.active_feature_ids), feature_revision=agent.feature_revision,
                  backbone_input_dim=agent.backbone_input_dim, input_embedding_dim=agent.input_embedding_dim,
                  projection_epsilon=agent.projection_epsilon, normalization_min_std=agent.normalization_min_std,
                  input_gating=agent.input_gating,
                  actor_lr=agent.actor_lr_scheduler.base_lrs[0],
                  critic_lr=agent.critic_lr_scheduler.base_lrs[0], lr_decay=agent.actor_lr_scheduler.gamma)
    return config


def save_checkpoint(path, agent, buffer, metadata):
    if buffer is not None and (buffer.collecting or buffer._stale):
        raise ValueError("checkpoint requires fresh, sealed episodes")
    if buffer is not None:
        agent.validate_buffer_schema(buffer)
    from opponentPolicies.ppo.network import describe_actor
    reference_kind = None
    if agent.reference_actor is not None:
        reference = agent.reference_actor
        if isinstance(reference, type(agent.actor)):
            reference_kind, reference_actor = 'macro_actor', reference
        elif type(reference).__name__ == 'InferencePolicy' and isinstance(reference.actor, type(agent.actor)):
            reference_kind, reference_actor = 'inference_policy', reference.actor
        else:
            raise ValueError('checkpoint reference actor must be a compatible MacroActor or InferencePolicy')
        if describe_actor(reference_actor) != describe_actor(agent.actor):
            raise ValueError('checkpoint reference actor must use the current feature/action architecture')
    episodes = []
    for episode in buffer.episodes if buffer is not None else []:
        episodes.append({field.name: torch.from_numpy(value.copy()) if isinstance(value, np.ndarray) else value
                         for field in fields(episode) for value in [getattr(episode, field.name)]})
    payload = dict(portable_metadata(metadata), checkpoint_version=2, agent_config=agent_config(agent),
                   state_dict=agent.state_dict(), nvec=list(agent.nvec),
                   action_starts=agent.action_starts.cpu(),
                   actor_optim=agent.actor_optim.state_dict(), critic_optim=agent.critic_optim.state_dict(),
                   actor_lr_scheduler=agent.actor_lr_scheduler.state_dict(),
                   critic_lr_scheduler=agent.critic_lr_scheduler.state_dict(),
                   pending_episodes=episodes, torch_rng_state=torch.get_rng_state())
    if reference_kind is not None:
        payload['reference_actor_kind'] = reference_kind
    architecture = describe_actor(agent.actor)
    payload["actor_architecture"] = architecture
    payload["macro_ids"] = list(agent.macro_ids)
    payload["active_macro_ids"] = list(agent.active_macro_ids)
    payload["feature_ids"] = list(agent.feature_ids)
    payload["active_feature_ids"] = list(agent.active_feature_ids)
    if agent.shaping_critic is not None:
        payload["shaping_critic_optim"] = agent.shaping_critic_optim.state_dict()
        payload["shaping_lr_scheduler"] = agent.shaping_lr_scheduler.state_dict()
    if agent.device.type == "cuda":
        payload["cuda_rng_states"] = torch.cuda.get_rng_state_all()
    elif agent.device.type == "mps":
        payload["mps_rng_state"] = torch.mps.get_rng_state()
    path = checkpoint_path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(path.name + ".tmp")
    torch.save(payload, temporary)
    temporary.replace(path)


def load_checkpoint(path):
    return local_metadata(torch.load(checkpoint_path(path), map_location="cpu", weights_only=True))


def _migrate_linear_actor(payload, agent):
    """The old output rows become macro embeddings; preserve Adam row moments."""
    state = dict(payload["state_dict"])
    prefix = "actor.layers.4."
    if prefix + "weight" not in state or any(key.startswith("actor.") and key.endswith("embedding_matrix.weight") for key in state):
        return state, payload.get("actor_optim")
    if agent.embedding_dim != agent.actor.layers[0].out_features:
        raise ValueError("legacy output migration requires the original latent width")
    weight = state.pop(prefix + "weight")
    count = agent.nvec[0]
    state[prefix + "embedding_matrix.weight"] = weight[:count].clone()
    if len(weight) > count:
        state[prefix + "parameter_weight"] = weight[count:].clone()
    old_optimizer = payload.get("actor_optim")
    if old_optimizer is None:
        return state, None
    if len(old_optimizer["param_groups"]) != 1:
        raise ValueError("legacy actor optimizer migration expects the original single Adam group")
    old_names = [f"layers.{index}.{part}" for index in (0, 2, 4) for part in ("weight", "bias")]
    old_ids = old_optimizer["param_groups"][0]["params"]
    if len(old_ids) != len(old_names):
        raise ValueError("legacy actor optimizer does not match the six-parameter MLP")
    by_name = dict(zip(old_names, old_ids))
    migrated = copy.deepcopy(old_optimizer)
    migrated["state"] = {}
    new_ids = agent.actor_optim.state_dict()["param_groups"][0]["params"]
    migrated["param_groups"][0]["params"] = new_ids
    for (name, _), parameter_id in zip(agent.actor.named_parameters(), new_ids):
        selection = None
        old_name = name
        if name == "layers.4.embedding_matrix.weight":
            old_name, selection = "layers.4.weight", slice(None, count)
        elif name == "layers.4.parameter_weight":
            old_name, selection = "layers.4.weight", slice(count, None)
        moments = copy.deepcopy(old_optimizer["state"].get(by_name[old_name], {}))
        if selection is not None:
            moments = {key: value[selection].clone() if isinstance(value, torch.Tensor) and value.shape == weight.shape else value
                       for key, value in moments.items()}
        if moments:
            migrated["state"][parameter_id] = moments
    return state, migrated


def restore_agent(payload, ppo, device, fallback, *, config_overrides=None):
    """Older weights-only files warm-start; version 2 restores the full trainer."""
    if set(config_overrides or {}) - {"shaping_gamma", "reward_mode", "gamma", "gem_reward_scale", "gem_shaping_scale", "winning_gems", "symmetric_gem_reward"}:
        raise ValueError("unsupported reward configuration override")
    full = payload.get("checkpoint_version") == 2
    if full:
        config = dict(payload["agent_config"])
        config.setdefault("shaping_gamma", fallback.get("shaping_gamma"))
        config.setdefault("reward_mode", "win-loss-shaping")
        config.setdefault("gem_reward_scale", fallback.get("gem_reward_scale", 0.001))
    else:
        config = dict(fallback)
        for key in ("obs_dim", "hidden_dim", "critic_obs_dim", "gamma", "shaping_gamma", "gae_lambda", "gem_shaping_scale"):
            if key in payload:
                config[key] = payload[key]
        config["num_bots"] = payload["max_bots"] if "max_bots" in payload else len(payload["bot_ids"])
        config["reward_mode"] = payload.get("reward_mode", "win-loss-shaping")
    config.setdefault("gamma", 0.9995)
    config.setdefault("gem_reward_scale", 0.001)
    config.setdefault("winning_gems", fallback.get("winning_gems", 1000))
    config.setdefault('symmetric_gem_reward', False)
    # Keep learned statistics on old checkpoints, but stop post-update drift.
    # Other layout/schedule upgrades are explicit and logged by the trainer.
    config.setdefault("normalization_frozen", True)
    old_mode = payload.get("agent_config", {}).get("reward_mode", payload.get("reward_mode", "win-loss-shaping"))
    old_gamma = config["gamma"]
    old_scale = config.get("gem_reward_scale", 0.001)
    old_shaping_scale = config.get("gem_shaping_scale", 0.0)
    old_symmetric = config['symmetric_gem_reward']
    config.update(config_overrides or {})
    changed_mode = config["reward_mode"] != old_mode
    changed_symmetry = config['reward_mode'] == 'gems' and config['symmetric_gem_reward'] != old_symmetric
    if changed_mode:
        config.pop("critic_input_feature_ids", None)
    if not changed_mode and old_mode == "win-loss-shaping" and config["gamma"] != old_gamma:
        raise ValueError("legacy gamma must match the checkpoint's potential rewards")
    if not changed_mode and old_mode == "win-loss-shaping" and config.get("gem_shaping_scale", 0.0) != old_shaping_scale:
        raise ValueError("legacy gem_shaping_scale must match the checkpoint")
    if not changed_mode and old_mode == "gems" and config["gem_reward_scale"] != old_scale:
        raise ValueError("gem_reward_scale must match the checkpoint")
    starts = payload.get("action_starts", np.zeros(len(payload["nvec"]), dtype=np.int64))
    action_space = spaces.MultiDiscrete(payload["nvec"], start=np.asarray(starts))
    config["out"] = int(action_space.nvec.sum())
    has_input_projector = any(key.startswith("actor.input_projector.") for key in payload["state_dict"])
    # A normal resume must not insert a random adapter in front of a trained
    # legacy backbone, or reinterpret its pending raw observations.
    config["input_projector"] = has_input_projector
    config["input_gating"] = "actor.input_projector.query_matrix_gate" in payload["state_dict"]
    config["critic_input_projector"] = any(key.startswith("critic.input_projector.") for key in payload["state_dict"])
    if config["critic_input_projector"]:
        config["critic_input_gating"] = "critic.input_projector.query_matrix_gate" in payload["state_dict"]
    if "feature_ids" not in config:
        names = payload.get("feature_ids", payload.get("feature_names", fallback.get("feature_ids")))
        if names is not None and len(names) == config["obs_dim"]:
            config["feature_ids"] = list(names)
    if "macro_ids" not in config:
        names = payload.get("macro_ids", payload.get("macro_names", fallback.get("macro_ids")))
        if names is not None and len(names) == int(action_space.nvec.flat[0]):
            config["macro_ids"] = list(names)
    agent = ppo.PPOAgent(**config, device=device, action_space=action_space)
    state, actor_optimizer = _migrate_linear_actor(payload, agent)
    reference_state = {key.removeprefix('reference_actor.'): value for key, value in state.items()
                       if key.startswith('reference_actor.')}
    if reference_state:
        kind = payload.get('reference_actor_kind', 'macro_actor')
        if kind == 'macro_actor':
            reference = copy.deepcopy(agent.actor).eval().requires_grad_(False)
        elif kind == 'inference_policy':
            reference = agent.create_inference_policy(device)
        else:
            raise ValueError(f'unsupported reference actor checkpoint kind: {kind!r}')
        expected = reference.state_dict()
        if reference_state.keys() != expected.keys() or any(reference_state[key].shape != expected[key].shape for key in expected):
            raise ValueError('reference actor checkpoint architecture does not match the current actor')
        agent.reference_actor = reference
    if changed_mode:
        # Actor observations/actions are unchanged. Value targets and score
        # context differ between objectives, so initialize new value networks.
        state = {key: value for key, value in state.items()
                 if not key.startswith(("critic.", "shaping_critic."))}
    incompatible = agent.load_state_dict(state, strict=False)
    new_shaping_critic = (agent.shaping_critic is not None
                          and not any(key.startswith("shaping_critic.") for key in payload["state_dict"]))
    allowed_missing = {key for key in agent.state_dict() if key.startswith("shaping_critic.")} if new_shaping_critic else set()
    if changed_mode:
        allowed_missing = {key for key in agent.state_dict() if key.startswith(("critic.", "shaping_critic."))}
    if set(incompatible.missing_keys) != allowed_missing or incompatible.unexpected_keys:
        raise ValueError(f"checkpoint model mismatch: missing={incompatible.missing_keys}, unexpected={incompatible.unexpected_keys}")
    buffer = None
    if full:
        keys = ("actor_optim", "actor_lr_scheduler") if changed_mode else (
            "actor_optim", "critic_optim", "actor_lr_scheduler", "critic_lr_scheduler")
        for key in keys:
            # On CPU, PyTorch can retain references to optimizer tensors in the
            # supplied state dict. Independent restores must not share moments
            # or mutate the checkpoint object used by diagnostics/other agents.
            getattr(agent, key).load_state_dict(copy.deepcopy(actor_optimizer if key == "actor_optim" else payload[key]))
        if changed_mode:
            for group in agent.critic_optim.param_groups:
                group["lr"] = payload["critic_optim"]["param_groups"][0]["lr"]
            agent.critic_lr_scheduler.load_state_dict(payload["critic_lr_scheduler"])
        if agent.shaping_critic is not None:
            if not changed_mode and not new_shaping_critic:
                agent.shaping_critic_optim.load_state_dict(copy.deepcopy(payload["shaping_critic_optim"]))
                agent.shaping_lr_scheduler.load_state_dict(copy.deepcopy(payload["shaping_lr_scheduler"]))
            else:
                # Preserve the existing training schedule for the new optimizer;
                # its Adam moments begin fresh because this network is new.
                for group in agent.shaping_critic_optim.param_groups:
                    group["lr"] = agent.critic_optim.param_groups[0]["lr"]
                agent.shaping_lr_scheduler.load_state_dict(agent.critic_lr_scheduler.state_dict())
        if payload["pending_episodes"] and not changed_mode and not changed_symmetry:
            episodes = [ppo.Episode(**{key: value.numpy().copy() if isinstance(value, torch.Tensor) else value
                                      for key, value in episode.items()}) for episode in payload["pending_episodes"]]
            if agent.reward_mode == "gems":
                retained = []
                for episode in episodes:
                    if episode.starting_banked_gems is None:
                        # Complete real games start at zero. With a single bot
                        # or a zero-change first round, the recorded last view
                        # also identifies the initial score without ambiguity.
                        first = float(episode.banked_gems[0])
                        if first != 0 and episode.present[0].sum() != 1 and episode.gem_rewards[0] != 0:
                            print(f"discarded {len(episode.rounds)} legacy gem rounds: initial score unavailable for reward capping", flush=True)
                            continue
                        episode.starting_banked_gems = first + np.concatenate(([0.0], np.cumsum(episode.gem_rewards[:-1])))
                    episode.rewards = agent.gem_reward_scale * ppo.capped_gem_changes(
                        episode.starting_banked_gems, episode.gem_rewards, agent.winning_gems)
                    if agent.symmetric_gem_reward:
                        if not episode.symmetric_gem_reward or episode.opponent_gem_rewards is None or episode.starting_opponent_banked_gems is None:
                            raise ValueError('symmetric gem checkpoint lacks actual opponent score history')
                        episode.rewards -= agent.gem_reward_scale * ppo.capped_gem_changes(
                            episode.starting_opponent_banked_gems, episode.opponent_gem_rewards, agent.winning_gems)
                    retained.append(episode)
                episodes = retained
            if episodes:
                buffer = agent.create_rollout_buffer(episodes[-1].bot_ids)
                buffer.episodes.extend(episodes)
        torch.set_rng_state(payload["torch_rng_state"])
        if agent.device.type == "cuda" and "cuda_rng_states" in payload:
            torch.cuda.set_rng_state_all(payload["cuda_rng_states"])
        elif agent.device.type == "mps" and "mps_rng_state" in payload:
            torch.mps.set_rng_state(payload["mps_rng_state"])
    return agent, buffer
