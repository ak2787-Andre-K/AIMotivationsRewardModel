"""Run from the repository root: python -m PolicyHotswapping.example."""
import torch
from torch import nn

from . import InputEmbeddingProjector, OutputEmbeddingProjector


class DemoPolicy(nn.Module):
    def __init__(self):
        super().__init__()
        self.input_projector = InputEmbeddingProjector(
            ["health", "gems"], output_dimensionality=8, embedding_dim=4)
        self.backbone = nn.Sequential(nn.Linear(8, 16), nn.Tanh())
        # Two macro logits followed by three fixed parameter-head logits.
        self.projector = OutputEmbeddingProjector(
            ["wait", "farm"], dimensionality=16, parameter_logits=3, bias=True)

    def forward(self, observations, feature_mask=None):
        return self.projector(self.backbone(self.input_projector(observations, feature_mask)))


def main():
    torch.manual_seed(7)
    policy = DemoPolicy()
    optimizer = torch.optim.Adam(policy.parameters(), lr=3e-4)
    observations = torch.tensor([[100., 3.], [40., 12.], [80., 0.]])
    policy.input_projector.update_normalization(observations)

    # Populate Adam's moments before changing any parameter shapes.
    policy(observations).square().mean().backward()
    optimizer.step()
    optimizer.zero_grad(set_to_none=True)

    # In PPO this is where all old-schema rollout data must have been consumed.
    old_logits = policy(observations).detach()
    policy.input_projector.add_feature("enemy_distance", optimizer=optimizer)
    expanded = torch.cat((observations, torch.tensor([[2.], [9.], [50.]])), dim=-1)
    torch.testing.assert_close(policy(expanded), old_logits)
    print("Added input: existing logits preserved by the new zero embedding.")

    policy.projector.add_macro("bank", optimizer=optimizer)
    new_logits = policy(expanded).detach()
    # The three fixed parameter logits moved one position to the right.
    torch.testing.assert_close(new_logits[:, [0, 1, 3, 4, 5]], old_logits)
    print("Added output: old logits and Adam moments retained; action probabilities change.")

    policy.input_projector.set_active_features(["enemy_distance", "health", "gems"])
    torch.testing.assert_close(policy(expanded[:, [2, 0, 1]]), new_logits)
    print("Reordered input columns by ID: predictions preserved.")
    print("Registered inputs:", policy.input_projector.feature_map)
    print("Active input order:", policy.input_projector.active_features)
    print("Macro rows:", policy.projector.macro_map)
    print("Logit shape:", tuple(new_logits.shape))


if __name__ == "__main__":
    main()
