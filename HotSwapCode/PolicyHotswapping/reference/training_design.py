"""Policy-preserving layout upgrades and one-time feature calibration."""
import numpy as np

DESIGN_VERSION = 2
DEFAULT_PROJECTION_WIDTH = 48
DEFAULT_GEM_GAMMA = 0.9995
DEFAULT_NORMALIZATION_HALF_LIFE = 4194304.0  # Valid observations per scalar; see normalization.md.
DEFAULT_CRITIC_NORMALIZATION_HALF_LIFE = 1048576.0


def normalization_change_request(agent, *, resumed, explicit, symlog,
                                 half_life, critic_half_life):
    """An ordinary resume must not migrate a trained policy's preprocessing.

    Return None to retain even legacy frozen/cumulative settings. An explicit
    normalization option opts into adaptive configuration, retaining saved
    symlog and existing EMA horizons for options the caller did not override.
    New agents use the supplied CLI defaults.
    """
    explicit = set(explicit)
    if '--no-input-symlog' in explicit:
        explicit.add('--input-symlog')
    options = {'--input-symlog', '--normalization-half-life',
               '--critic-normalization-half-life'}
    if resumed:
        if not options & explicit:
            return None
        if '--input-symlog' not in explicit:
            symlog = agent.input_symlog
        if '--normalization-half-life' not in explicit and agent.normalization_half_life is not None:
            half_life = agent.normalization_half_life
        if ('--critic-normalization-half-life' not in explicit and
                agent.critic_normalization_half_life is not None):
            critic_half_life = agent.critic_normalization_half_life
    return dict(symlog=symlog, half_life=half_life, critic_half_life=critic_half_life)


def normalization_status(agent, *, critic=False):
    if agent.normalization_frozen:
        return 'frozen saved statistics'
    half_life = agent.critic_normalization_half_life if critic else agent.normalization_half_life
    return ('cumulative statistics' if half_life is None else
            f'adaptive EMA half_life={half_life:g} valid observations/feature')


def configure_adaptive_normalization(agent, *, symlog=True, half_life=DEFAULT_NORMALIZATION_HALF_LIFE,
                                     critic_half_life=DEFAULT_CRITIC_NORMALIZATION_HALF_LIFE):
    """Change preprocessing only after consuming every old-policy fragment."""
    if any(not np.isfinite(value) or value <= 0 for value in (half_life, critic_half_life)):
        raise ValueError('normalization half-life must be positive and finite')
    changed = (agent.input_symlog != symlog or agent.normalization_half_life != half_life
               or agent.critic_normalization_half_life != critic_half_life
               or agent.normalization_frozen)
    if not changed:
        return False
    agent._require_feature_boundary()
    agent.input_symlog, agent.normalization_half_life = bool(symlog), float(half_life)
    agent.critic_normalization_half_life = float(critic_half_life)
    agent.normalization_frozen = False
    for network in (agent.actor, agent.critic, agent.shaping_critic):
        adapter = getattr(network, 'input_projector', None)
        if adapter is not None:
            adapter.input_symlog = agent.input_symlog
            adapter.normalization_half_life = (agent.normalization_half_life if network is agent.actor
                                                else agent.critic_normalization_half_life)
    agent.actor._clear_inference_projection()
    agent._changed_features()
    return True


def configure_learning_rates(agent, *, actor_lr=None, critic_lr=None, decay=None,
                             min_factor=None, reset=False):
    """Restart an explicitly changed schedule without discarding Adam moments."""
    if min_factor is not None:
        if not 0 < min_factor <= 1:
            raise ValueError("minimum learning-rate factor must be in (0, 1]")
        agent.min_lr_factor = float(min_factor)
    for optimizer, scheduler, requested in (
        (agent.actor_optim, agent.actor_lr_scheduler, actor_lr),
        (agent.critic_optim, agent.critic_lr_scheduler, critic_lr),
        (agent.shaping_critic_optim, agent.shaping_lr_scheduler, critic_lr),
    ):
        if optimizer is None or not (reset or requested is not None or decay is not None):
            continue
        if requested is not None and (not np.isfinite(requested) or requested <= 0):
            raise ValueError("learning rates must be finite and positive")
        next_decay = scheduler.gamma if decay is None else float(decay)
        if not 0 < next_decay <= 1:
            raise ValueError("learning-rate decay must be in (0, 1]")
        bases = [float(requested)] * len(optimizer.param_groups) if requested is not None else list(scheduler.base_lrs)
        for group, base in zip(optimizer.param_groups, bases):
            group["lr"] = group["initial_lr"] = base
        scheduler.base_lrs, scheduler.gamma = bases, next_decay
        scheduler.last_epoch, scheduler._step_count, scheduler._last_lr = 0, 1, list(bases)
    for optimizer, scheduler in ((agent.actor_optim, agent.actor_lr_scheduler),
                                 (agent.critic_optim, agent.critic_lr_scheduler),
                                 (agent.shaping_critic_optim, agent.shaping_lr_scheduler)):
        if optimizer is not None:
            for group, base in zip(optimizer.param_groups, scheduler.base_lrs):
                group["lr"] = max(group["lr"], base * agent.min_lr_factor)
            scheduler._last_lr = [group["lr"] for group in optimizer.param_groups]


def upgrade_layout(agent, buffer, critic_features, width, *, old_critic_features=None):
    """Expand weights/Adam tensors and reconstruct pending delayed critic views.

    A pending episode is retained only when its real stored observations contain
    every requested critic feature. No missing observation is fabricated.
    """
    if buffer is not None and (buffer._stale or buffer.collecting):
        raise ValueError("layout upgrades require a fresh buffer of completed episodes")
    critic_features = tuple(critic_features)
    old_names = agent.critic_feature_ids or tuple(old_critic_features or ())
    if len(old_names) != agent.critic_obs_dim:
        raise ValueError("existing critic feature names do not match its input width")
    agent.critic_feature_ids = old_names
    target_width = max(width, agent.backbone_input_dim)
    critic_changed = old_names != critic_features
    actor_changed = agent.use_input_projector and target_width != agent.backbone_input_dim
    if not critic_changed and not actor_changed:
        if buffer is not None:
            buffer.critic_feature_ids = old_names
        return buffer, False
    if agent.reference_actor is not None:
        raise ValueError("replace/clear the reference actor before upgrading layouts")
    if any(not item._stale and item.collecting for item in agent._rollout_buffers):
        raise ValueError("layout upgrades require completed episodes")
    episodes = list(buffer.episodes) if buffer is not None else []
    included = {id(episode) for episode in episodes}
    if any(not item._stale and any(id(ep) not in included for ep in item.episodes)
           for item in agent._rollout_buffers):
        raise ValueError("include all pending episodes in a layout upgrade")
    actor_names = agent.active_feature_ids
    for item in agent._rollout_buffers:
        item._stale = True
    if actor_changed:
        agent.widen_input_projector(target_width)
    if critic_changed:
        agent.set_critic_features(critic_features)
    retained = []
    from starter_vs_starter_ppo import load_ppo
    for episode in episodes:
        if critic_changed:
            if not set(critic_features) <= set(actor_names) | set(old_names):
                print(f"discarded {len(episode.rounds)} pending rounds: richer critic views unavailable", flush=True)
                continue
            previous = episode.critic_states[0, :agent.num_bots * len(old_names)].reshape(agent.num_bots, len(old_names))
            previous_present = episode.critic_states[0, agent.num_bots * len(old_names):agent.num_bots * (len(old_names) + 1)]
            if previous_present.any() and not set(critic_features) <= set(old_names):
                print(f"discarded {len(episode.rounds)} pending rounds: previous-chunk critic views unavailable", flush=True)
                continue
            columns = [episode.states[..., actor_names.index(name)] if name in actor_names
                       else episode.critic_observations[..., old_names.index(name)] for name in critic_features]
            episode.critic_observations = np.stack(columns, -1).astype(np.float32)
            joined = load_ppo().merge_observations(episode.critic_observations, episode.present)
            shifted = np.zeros_like(joined)
            shifted[1:] = joined[:-1]
            # A sealed fragment can start mid-game. Retain its stored history
            # rather than pretending this is round 1 after a critic-only swap.
            prior_columns = [previous[:, old_names.index(name)] if name in old_names
                             else np.zeros(agent.num_bots, dtype=np.float32) for name in critic_features]
            shifted[0] = np.concatenate((np.stack(prior_columns, -1).ravel(), previous_present))
            # Preserve the existing lagged score/potential context exactly.
            tail = episode.critic_states[:, agent.num_bots * (len(old_names) + 1):]
            episode.critic_states = np.concatenate((shifted, tail), -1)
            if episode.bootstrap_state is not None:
                tail = episode.bootstrap_state[agent.num_bots * (len(old_names) + 1):]
                episode.bootstrap_state = np.concatenate((joined[-1], tail))
        retained.append(episode)
    result = None
    if retained:
        result = agent.create_rollout_buffer(retained[-1].bot_ids)
        result.episodes.extend(retained)
    return result, True


def calibrate_from_rollout(agent, buffer):
    """Calibrate unseen features, discard their calibration data, then recollect.

    Previously calibrated features stay frozen, including after swaps. This
    function never performs PPO on probabilities from before calibration.
    """
    if not agent.use_input_projector or buffer is None or not buffer.episodes:
        return ()
    if agent.normalization_half_life is not None:
        return ()  # Keep collection/PPO statistics fixed; adapt after optimization.
    if buffer._stale or buffer.collecting:
        raise ValueError("calibration needs a fresh buffer of completed episodes")
    adapter = agent.actor.input_projector
    unseen = adapter.count[adapter._indices()].cpu().numpy() == 0
    if not unseen.any():
        return ()
    included = {id(episode) for episode in buffer.episodes}
    if any(not item._stale and (item.collecting or any(id(ep) not in included for ep in item.episodes))
           for item in agent._rollout_buffers if item is not buffer):
        raise ValueError("include all pending episodes before calibration")
    states = np.concatenate([ep.states[ep.present] for ep in buffer.episodes])
    masks = np.concatenate([(ep.feature_masks if ep.feature_masks is not None else np.ones_like(ep.states, dtype=bool))[ep.present]
                            for ep in buffer.episodes])
    masks &= unseen[None, :]
    calibrated = masks.any(0)
    if not calibrated.any():
        return ()
    adapter.update_normalization(states, masks)
    agent._changed_features()
    return tuple(name for name, changed in zip(agent.active_feature_ids, calibrated) if changed)
