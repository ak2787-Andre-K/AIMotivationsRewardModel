"""Train new macro rows while preserving existing actor parameters and Adam rows."""
import torch


class MacroWarmup:
    def __init__(self, agent, macro_ids=(), remaining=2, original_requires_grad=None, feature_ids=()):
        self.agent, self.macro_ids, self.remaining = agent, tuple(macro_ids), int(remaining)
        self.feature_ids = tuple(feature_ids)
        self.original_requires_grad = original_requires_grad or {
            name: parameter.requires_grad for name, parameter in agent.actor.named_parameters()}
        self.handles, self.protected = [], []
        if self.remaining <= 0:
            return
        if not set(self.macro_ids) <= set(agent.macro_ids) or not set(self.feature_ids) <= set(agent.feature_ids):
            raise ValueError("warmup macro IDs must belong to the actor")
        projector = agent.actor.projector
        for parameter in agent.actor.parameters():
            parameter.requires_grad_(False)
        rows = []
        if self.macro_ids:
            rows.extend((parameter, [agent.macro_ids.index(name) for name in self.macro_ids])
                        for parameter in (projector.embedding_matrix.weight, projector.bias) if parameter is not None)
        if self.feature_ids:
            adapter = agent.actor.input_projector
            indices = [agent.feature_ids.index(name) for name in self.feature_ids]
            rows.append((adapter.embedding_matrix.weight, indices))
        for parameter, indices in rows:
            parameter.requires_grad_(True)
            mask = torch.ones(parameter.shape[0], dtype=torch.bool, device=parameter.device)
            mask[indices] = False
            self.protected.append((parameter, mask))
            self.handles.append(parameter.register_hook(
                lambda gradient, mask=mask: gradient.masked_fill(mask.reshape(-1, *([1] * (gradient.ndim - 1))), 0)))
        self.handles.append(agent.actor_optim.register_step_pre_hook(self._before_step))
        self.handles.append(agent.actor_optim.register_step_post_hook(self._after_step))
        # Legacy cumulative normalization stays fixed during warmup. Adaptive
        # EMA still advances only after the complete PPO update is consumed.
        agent.freeze_input_normalization = True

    def _before_step(self, optimizer, args, kwargs):
        self.saved = []
        for parameter, mask in self.protected:
            moments = {name: value[mask].clone() for name, value in optimizer.state.get(parameter, {}).items()
                       if isinstance(value, torch.Tensor) and value.shape == parameter.shape}
            self.saved.append((parameter, mask, parameter.detach()[mask].clone(), moments))

    @torch.no_grad()
    def _after_step(self, optimizer, args, kwargs):
        # Zero gradients alone do not freeze rows: existing Adam momentum moves them.
        for parameter, mask, values, moments in self.saved:
            parameter[mask] = values
            for name, value in optimizer.state.get(parameter, {}).items():
                if isinstance(value, torch.Tensor) and value.shape == parameter.shape:
                    value[mask] = moments[name] if name in moments else 0

    def after_update(self):
        if self.remaining <= 0:
            return
        self.remaining -= 1
        if not self.remaining:
            self.finish()

    def finish(self):
        for handle in self.handles:
            handle.remove()
        self.handles.clear()
        for name, parameter in self.agent.actor.named_parameters():
            parameter.requires_grad_(self.original_requires_grad[name])
        self.agent.freeze_input_normalization = False
        self.remaining = 0

    def state_dict(self):
        return dict(macro_ids=list(self.macro_ids), remaining=self.remaining,
                    feature_ids=list(self.feature_ids),
                    original_requires_grad=self.original_requires_grad)
