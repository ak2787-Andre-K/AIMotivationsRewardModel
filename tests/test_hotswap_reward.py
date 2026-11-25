import sys
import unittest

import jax
import jax.numpy as jnp
import numpy as np

sys.path.insert(0, ".")
from rewardopt.hotswap_reward import NamedProjector, NamedSeqRewardModel
from rewardopt.registry import Registry

TRAIN = {"coin_game": 14, "harvest_common_open": 15, "mushrooms": 16}
HELD = {"gift": 13}


class HotswapTest(unittest.TestCase):
    def setUp(self):
        self.reg = Registry(TRAIN, HELD)
        r = self.reg
        self.model = NamedSeqRewardModel(r.n_ch_train, r.n_ch - r.n_ch_train, r.n_act_train, r.n_act - r.n_act_train)
        k = jax.random.PRNGKey(0)
        self.params = self.model.init(k, jnp.zeros((1, 6, 11, 11, 14)), jnp.zeros((1, 6), jnp.int32), jnp.zeros((1, 6)),
                                      jnp.asarray(r.chan_idx["coin_game"]), jnp.asarray(r.act_idx["coin_game"]))

    def test_names_shared_and_extra(self):
        r = self.reg
        self.assertIn("coins", r.ch_names[r.n_ch_train:])         # gift-only item channel is extra
        self.assertIn("consume", r.act_names[r.n_act_train:])
        wall = lambda e: r.chan_idx[e][0]
        self.assertEqual(wall("coin_game"), wall("harvest_common_open"))   # shared name -> same row
        self.assertEqual(r.ch_names[wall("gift")], "wall")

    def test_extra_rows_are_not_parameters(self):
        n_E = self.params["params"]["chan"]["E"].shape[0]
        self.assertEqual(n_E, self.reg.n_ch_train)
        self.assertEqual(self.params["params"]["A"].shape[0], self.reg.n_act_train)

    def test_extra_channel_changes_nothing(self):
        r = self.reg
        obs = jax.random.uniform(jax.random.PRNGKey(1), (2, 6, 11, 11, 13)) * 3
        act = jax.random.randint(jax.random.PRNGKey(2), (2, 6), 0, 9)
        rew = jax.random.normal(jax.random.PRNGKey(3), (2, 6))
        ci, ai = jnp.asarray(r.chan_idx["gift"]), jnp.asarray(r.act_idx["gift"])
        coins = r.ch_names[r.chan_idx["gift"]].tolist().index("coins") if hasattr(r.ch_names, "tolist") else \
            [r.ch_names[i] for i in r.chan_idx["gift"]].index("coins")
        full = self.model.apply(self.params, obs, act, rew, ci, ai)
        zeroed = self.model.apply(self.params, obs.at[..., coins].set(0.0), act, rew, ci, ai)
        np.testing.assert_allclose(full, zeroed, atol=1e-6)

    def test_adding_extra_feature_preserves_projection_and_gates(self):
        """Port of the adapter's guarantee: new zero row + admission offset leaves existing outputs unchanged."""
        k = jax.random.PRNGKey(5)
        base = NamedProjector(6, 4, n_train=5, n_extra=0)
        grown = NamedProjector(6, 4, n_train=5, n_extra=1)
        x = jax.random.normal(k, (7, 5))
        p = base.init(k, x, jnp.arange(5))
        # make gates non-trivial so the max-gate term matters
        p = jax.tree.map(lambda a: a, p)
        p["params"]["Qg"] = jax.random.normal(jax.random.PRNGKey(6), p["params"]["Qg"].shape)
        p["params"]["gb"] = jax.random.normal(jax.random.PRNGKey(7), p["params"]["gb"].shape)
        y0 = base.apply(p, x, jnp.arange(5))
        x1 = jnp.concatenate([x, 5.0 * jnp.ones((7, 1))], -1)        # new channel carries a large value
        y1 = grown.apply(p, x1, jnp.arange(6))
        np.testing.assert_allclose(y0, y1, atol=1e-5)


if __name__ == "__main__":
    unittest.main()
