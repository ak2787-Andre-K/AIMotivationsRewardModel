"""Behavioral checks that need only this folder and PyTorch."""
import copy
import io
from types import SimpleNamespace
import unittest

import torch

from PolicyHotswapping import InputEmbeddingProjector, MacroWarmup, OutputEmbeddingProjector
from PolicyHotswapping.example import DemoPolicy


class HotswappingTests(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(42)

    def train_once(self, policy, optimizer, x):
        optimizer.zero_grad(set_to_none=True)
        policy(x).square().mean().backward()
        optimizer.step()
        optimizer.zero_grad(set_to_none=True)

    def test_feature_append_preserves_predictions_and_adam_then_learns(self):
        adapter = InputEmbeddingProjector(["a", "b"], 5, 3)
        optimizer = torch.optim.Adam(adapter.parameters(), lr=.01)
        x = torch.randn(8, 2)
        self.train_once(adapter, optimizer, x)
        before = adapter(x).detach().clone()
        old_parameter = adapter.embedding_matrix.weight
        old_state = copy.deepcopy(optimizer.state[old_parameter])
        adapter.add_feature("c", optimizer=optimizer)
        expanded = torch.cat((x, torch.full((8, 1), 3.)), dim=-1)
        torch.testing.assert_close(adapter(expanded), before)
        new_parameter = adapter.embedding_matrix.weight
        self.assertNotIn(old_parameter, optimizer.state)
        for name in ("exp_avg", "exp_avg_sq"):
            torch.testing.assert_close(optimizer.state[new_parameter][name][:2], old_state[name], rtol=0, atol=0)
            self.assertEqual(optimizer.state[new_parameter][name][2].abs().sum().item(), 0)
        torch.testing.assert_close(optimizer.state[new_parameter]["step"], old_state["step"])
        adapter(expanded).sum().backward()
        self.assertGreater(new_parameter.grad[2].abs().sum().item(), 0)

    def test_output_append_moves_fixed_heads_and_their_bias_moments(self):
        adapter = OutputEmbeddingProjector(["wait", "farm"], 4, parameter_logits=3, bias=True)
        optimizer = torch.optim.Adam(adapter.parameters(), lr=.01)
        x = torch.randn(7, 4)
        self.train_once(adapter, optimizer, x)
        before = adapter(x).detach().clone()
        old_weight_state = copy.deepcopy(optimizer.state[adapter.embedding_matrix.weight])
        old_bias_state = copy.deepcopy(optimizer.state[adapter.bias])
        fixed_weight = adapter.parameter_weight
        self.assertEqual(adapter.add_macro("bank", optimizer=optimizer), 2)
        torch.testing.assert_close(adapter(x)[:, [0, 1, 3, 4, 5]], before)
        self.assertIs(adapter.parameter_weight, fixed_weight)
        for name in ("exp_avg", "exp_avg_sq"):
            torch.testing.assert_close(optimizer.state[adapter.embedding_matrix.weight][name][:2], old_weight_state[name], rtol=0, atol=0)
            torch.testing.assert_close(optimizer.state[adapter.bias][name][[0, 1, 3, 4, 5]], old_bias_state[name], rtol=0, atol=0)
            self.assertEqual(optimizer.state[adapter.bias][name][2].item(), 0)
        optimizer_parameters = [p for group in optimizer.param_groups for p in group["params"]]
        self.assertEqual({id(p) for p in optimizer_parameters}, {id(p) for p in adapter.parameters()})
        self.train_once(adapter, optimizer, x)

    def test_reordering_masked_missing_features_and_normalization(self):
        adapter = InputEmbeddingProjector(["a", "b"], 5, 3)
        x = torch.tensor([[1., float("nan")], [3., 8.]])
        mask = torch.tensor([[True, False], [True, True]])
        adapter.update_normalization(x, mask)
        self.assertEqual(adapter.count.tolist(), [2, 1])
        before = adapter(x, mask).detach()
        stats = {key: value.clone() for key, value in adapter.named_buffers()}
        adapter.set_active_features(["b", "a"])
        torch.testing.assert_close(adapter(x[:, [1, 0]], mask[:, [1, 0]]), before)
        for key, value in adapter.named_buffers():
            torch.testing.assert_close(value, stats[key], rtol=0, atol=0)
        adapter.set_active_features(["a"])
        self.assertEqual(adapter(torch.tensor([[2.]])).shape, (1, 5))

    def test_checkpoint_roundtrip_includes_external_schema(self):
        adapter = InputEmbeddingProjector(["a", "b"], 5, 3, input_symlog=True)
        adapter.add_feature("c")
        adapter.set_active_features(["c", "a"])
        x = torch.randn(9, 2)
        adapter.update_normalization(x)
        stream = io.BytesIO()
        torch.save(dict(state=adapter.state_dict(), registry=list(adapter.feature_map),
                        active=list(adapter.active_features)), stream)
        stream.seek(0)
        payload = torch.load(stream, weights_only=True)
        restored = InputEmbeddingProjector(payload["registry"], 5, 3,
                                           active_features=payload["active"], input_symlog=True)
        restored.load_state_dict(payload["state"])
        torch.testing.assert_close(restored(x), adapter(x), rtol=0, atol=0)

    def test_warmup_protects_old_rows_and_momentum_with_weight_decay(self):
        policy = DemoPolicy()
        optimizer = torch.optim.Adam(policy.parameters(), lr=.01, weight_decay=.1)
        x = torch.randn(8, 2)
        self.train_once(policy, optimizer, x)
        policy.input_projector.add_feature("distance", optimizer=optimizer)
        policy.projector.add_macro("bank", optimizer=optimizer)
        x = torch.cat((x, torch.full((8, 1), 4.)), dim=-1)
        agent = SimpleNamespace(actor=policy, actor_optim=optimizer,
                                macro_ids=policy.projector.macro_map,
                                feature_ids=policy.input_projector.feature_map,
                                freeze_input_normalization=False)
        before = {name: value.clone() for name, value in policy.state_dict().items()}
        parameters = {"projector.embedding_matrix.weight": policy.projector.embedding_matrix.weight,
                      "projector.bias": policy.projector.bias,
                      "input_projector.embedding_matrix.weight": policy.input_projector.embedding_matrix.weight}
        old_states = {name: copy.deepcopy(optimizer.state[p]) for name, p in parameters.items()}
        warmup = MacroWarmup(agent, ["bank"], remaining=1, feature_ids=["distance"])
        self.assertTrue(agent.freeze_input_normalization)
        self.train_once(policy, optimizer, x)
        for name, value in policy.state_dict().items():
            if name in parameters:
                protected = [0, 1, 3, 4, 5] if name == "projector.bias" else [0, 1]
                torch.testing.assert_close(value[protected], before[name][protected], rtol=0, atol=0)
                for key in ("exp_avg", "exp_avg_sq"):
                    torch.testing.assert_close(optimizer.state[parameters[name]][key][protected], old_states[name][key][protected], rtol=0, atol=0)
            else:
                torch.testing.assert_close(value, before[name], rtol=0, atol=0)
        self.assertFalse(torch.equal(policy.projector.embedding_matrix.weight[2], before["projector.embedding_matrix.weight"][2]))
        self.assertFalse(torch.equal(policy.input_projector.embedding_matrix.weight[2], before["input_projector.embedding_matrix.weight"][2]))
        warmup.after_update()
        self.assertEqual(warmup.remaining, 0)
        self.assertTrue(all(p.requires_grad for p in policy.parameters()))
        self.assertFalse(agent.freeze_input_normalization)

    def test_duplicate_ids_are_rejected(self):
        with self.assertRaises(ValueError):
            InputEmbeddingProjector(["a", "a"], 5, 3)
        adapter = OutputEmbeddingProjector(["wait"], 4)
        with self.assertRaises(ValueError):
            adapter.add_macro("wait")


if __name__ == "__main__":
    unittest.main()
