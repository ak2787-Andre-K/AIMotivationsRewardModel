"""JAX port vs the original PyTorch library (golden values in tests/fixtures) + optimizer/warmup checks."""
import os
import sys
import unittest

import jax
import jax.numpy as jnp
import numpy as np
import optax

sys.path.insert(0, ".")
from rewardopt import jaxhotswap as hs

G = np.load(os.path.join(os.path.dirname(__file__), "fixtures", "hotswap_golden.npz"))
close = lambda a, b, tol=1e-5: np.testing.assert_allclose(np.asarray(a), np.asarray(b), rtol=tol, atol=tol)


def from_golden_input(prefix, features, out_dim, emb_dim, **kw):
    spec, params, buffers = hs.init_input(jax.random.PRNGKey(0), features, out_dim, emb_dim, **kw)
    params = {k: jnp.asarray(G[f"{prefix}_{k}"]) for k in params}
    return spec, params, buffers


class GoldenTests(unittest.TestCase):
    def test_gated_symlog_masked_cumulative_stats(self):
        spec, params, buf = from_golden_input("A", ["a", "b", "c"], 5, 3, symlog=True)
        buf = hs.update_normalization(spec, buf, G["A_x1"], G["A_m1"])
        buf = hs.update_normalization(spec, buf, G["A_x2"], G["A_m2"])
        np.testing.assert_array_equal(buf["count"], G["A_count"])
        close(buf["mean"], G["A_mean"]); close(buf["m2"], G["A_m2stat"])
        close(hs.encode(spec, params, buf, G["A_xt"], G["A_mt"]), G["A_y_mask"])
        close(hs.encode(spec, params, buf, np.nan_to_num(G["A_xt"])), hs.encode(spec, params, buf, np.nan_to_num(G["A_xt"])))
        close(hs.encode(spec, params, buf, G["A_xt"] * 0 + np.where(G["A_mt"], G["A_xt"], 0), None).shape, (10, 5))

    def test_add_feature_zero_row_offsets_reorder_and_unmasked_output(self):
        spec, params, buf = from_golden_input("A", ["a", "b", "c"], 5, 3, symlog=True)
        buf = hs.update_normalization(spec, buf, G["A_x1"], G["A_m1"])
        buf = hs.update_normalization(spec, buf, G["A_x2"], G["A_m2"])
        xt = np.where(G["A_mt"], G["A_xt"], 0.0)
        before = hs.encode(spec, params, buf, G["A_xt"])
        close(before, G["A_y_full"])
        spec, params, buf, _ = hs.add_feature(spec, params, buf, "d")
        close(params["E"], G["A2_E"]); close(buf["offsets"], G["A2_offsets"]); np.testing.assert_array_equal(buf["count"], G["A2_count"])
        y = hs.encode(spec, params, buf, G["A2_xe"])
        close(y, G["A2_y"])
        close(y, before)                                   # the preservation guarantee itself
        spec = hs.set_active_features(spec, ["d", "c", "a"])
        close(hs.encode(spec, params, buf, G["A2_xe"][:, [3, 2, 0]]), G["A3_y"])

    def test_add_feature_with_explicit_embedding(self):
        spec, params, buf = from_golden_input("C", ["a", "b"], 4, 3)
        spec, params, buf, _ = hs.add_feature(spec, params, buf, "z", embedding=G["C_emb"])
        close(params["E"], G["C_E2"]); close(buf["offsets"], G["C_offsets"])
        close(hs.encode(spec, params, buf, G["C_x"]), G["C_y"])

    def test_ema_statistics_without_gating(self):
        spec, params, buf = hs.init_input(jax.random.PRNGKey(0), ["a", "b"], 4, 3, gating=False, half_life=5.0)
        params = dict(E=jnp.asarray(G["B_E"]), Q=jnp.asarray(G["B_Q"]))
        buf = hs.update_normalization(spec, buf, G["B_x1"], G["B_m1"])
        buf = hs.update_normalization(spec, buf, G["B_x2"], G["B_m2"])
        np.testing.assert_array_equal(buf["count"], G["B_count"])
        close(buf["mean"], G["B_mean"], 1e-4); close(buf["m2"], G["B_m2stat"], 1e-4)
        close(hs.normalization(spec, buf)[1], G["B_std"], 1e-4)
        close(hs.encode(spec, params, buf, G["B_xt"]), G["B_y"], 1e-4)

    def test_output_add_macro_places_bias_before_parameter_logits(self):
        spec, params = hs.init_output(jax.random.PRNGKey(0), ["wait", "farm"], 4, parameter_logits=3, bias=True)
        params = dict(M=jnp.asarray(G["D_M"]), W=jnp.asarray(G["D_W"]), b=jnp.asarray(G["D_b"]))
        close(hs.scores(spec, params, G["D_x"]), G["D_y0"])
        spec, params, _, idx = hs.add_macro(spec, params, "bank", embedding=G["D_row"], bias=0.5)
        self.assertEqual(idx, int(G["D_idx"]))
        close(params["M"], G["D_M2"]); close(params["b"], G["D_b2"])
        new = hs.scores(spec, params, G["D_x"])
        close(new, G["D_y1"])
        close(new[:, [0, 1, 3, 4, 5]], G["D_y0"])          # old logits preserved, parameter logits shifted


class OptimizerAndWarmupTests(unittest.TestCase):
    def setUp(self):
        self.key = jax.random.PRNGKey(3)

    def _loss(self, params, spec_in, buf, spec_out, x):
        h = jnp.tanh(hs.encode(spec_in, params["in"], buf, x))
        return jnp.square(hs.scores(spec_out, params["out"], h @ params["w"])).mean()

    def _policy(self):
        k1, k2, k3 = jax.random.split(self.key, 3)
        spec_in, p_in, buf = hs.init_input(k1, ["a", "b"], 6, 3)
        spec_out, p_out = hs.init_output(k2, ["wait", "farm"], 5, parameter_logits=3, bias=True)
        params = dict(**{"in": p_in}, out=p_out, w=jax.random.normal(k3, (6, 5)) * 0.3)
        return spec_in, buf, spec_out, params

    def test_adam_moments_migrate_and_new_rows_start_at_zero(self):
        spec_in, buf, spec_out, params = self._policy()
        x = jax.random.normal(self.key, (8, 2))
        tx = optax.adam(1e-2); st = tx.init(params)
        g = jax.grad(self._loss)(params, spec_in, buf, spec_out, x)
        up, st = tx.update(g, st, params); params = optax.apply_updates(params, up)
        old_mu, old_nu, old_count = st[0].mu, st[0].nu, st[0].count
        spec_in, params, buf, st = hs.add_feature(spec_in, params, buf, "c", opt_state=st, path=("in",))
        spec_out, params, st, idx = hs.add_macro(spec_out, params, "bank", opt_state=st, path=("out",))
        self.assertEqual(idx, 2)
        mu = st[0].mu
        close(mu["in"]["E"][:2], old_mu["in"]["E"], 0); self.assertEqual(float(jnp.abs(mu["in"]["E"][2]).sum()), 0)
        close(mu["out"]["M"][:2], old_mu["out"]["M"], 0); self.assertEqual(float(jnp.abs(mu["out"]["M"][2]).sum()), 0)
        close(np.asarray(mu["out"]["b"])[[0, 1, 3, 4, 5]], old_mu["out"]["b"], 0); self.assertEqual(float(mu["out"]["b"][2]), 0)
        close(st[0].nu["in"]["E"][:2], old_nu["in"]["E"], 0)
        self.assertEqual(int(st[0].count), int(old_count))
        # the migrated state is usable and the new rows now receive gradient
        x3 = jnp.concatenate([x, jnp.full((8, 1), 4.0)], -1)
        g = jax.grad(self._loss)(params, spec_in, buf, spec_out, x3)
        self.assertGreater(float(jnp.abs(g["in"]["E"][2]).sum()), 0)
        up, st = tx.update(g, st, params); optax.apply_updates(params, up)

    def test_warmup_protects_old_rows_and_their_momentum_with_weight_decay(self):
        spec_in, buf, spec_out, params = self._policy()
        x = jax.random.normal(self.key, (8, 2))
        tx = optax.adamw(1e-2, weight_decay=0.1); st = tx.init(params)
        g = jax.grad(self._loss)(params, spec_in, buf, spec_out, x)
        up, st = tx.update(g, st, params); params = optax.apply_updates(params, up)
        spec_in, params, buf, st = hs.add_feature(spec_in, params, buf, "c", opt_state=st, path=("in",))
        spec_out, params, st, idx = hs.add_macro(spec_out, params, "bank", opt_state=st, path=("out",))
        protected = hs.protect_mask(params, {("in", "E"): [2], ("out", "M"): [2], ("out", "b"): [2]})
        warm = hs.Warmup(remaining=1, protected=protected)
        wtx = warm.transform(tx)
        x3 = jnp.concatenate([x, jnp.full((8, 1), 4.0)], -1)
        before, before_state = params, st
        g = jax.grad(self._loss)(params, spec_in, buf, spec_out, x3)
        up, st2 = wtx.update(g, st, params); after = optax.apply_updates(params, up)
        keep = lambda tree, path, rows: np.asarray(_get(tree, path))[rows]
        _get = lambda tree, path: (_get(tree[path[0]], path[1:]) if path else tree)
        for path, rows in [(("in", "E"), [0, 1]), (("out", "M"), [0, 1]), (("out", "b"), [0, 1, 3, 4, 5])]:
            np.testing.assert_array_equal(keep(after, path, rows), keep(before, path, rows))
            for moment in ("mu", "nu"):
                np.testing.assert_array_equal(keep(getattr(st2[0], moment), path, rows),
                                              keep(getattr(before_state[0], moment), path, rows))
        for path in [("in", "Q"), ("in", "Qg"), ("w",), ("out", "W")]:          # backbone-like leaves frozen
            np.testing.assert_array_equal(np.asarray(_get(after, path)), np.asarray(_get(before, path)))
        self.assertFalse(np.array_equal(np.asarray(after["in"]["E"][2]), np.asarray(before["in"]["E"][2])))
        self.assertFalse(np.array_equal(np.asarray(after["out"]["M"][2]), np.asarray(before["out"]["M"][2])))
        self.assertTrue(warm.after_update())                                      # countdown finished

    def test_duplicate_ids_rejected(self):
        with self.assertRaises(ValueError):
            hs.init_input(self.key, ["a", "a"], 5, 3)
        spec, params = hs.init_output(self.key, ["wait"], 4)
        with self.assertRaises(ValueError):
            hs.add_macro(spec, params, "wait")


if __name__ == "__main__":
    unittest.main()
