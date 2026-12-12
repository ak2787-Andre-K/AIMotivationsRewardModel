import sys
import unittest

import jax
import jax.numpy as jnp
import numpy as np

sys.path.insert(0, ".")
from rewardopt.full_config import RewardConfig
from rewardopt.hs_reward import RewardModel
from rewardopt.registry import action_names, channel_names

DIMS = {"coin_game": (14, 7), "harvest_common_open": (15, 8), "gift": (13, 9)}


class HeadTests(unittest.TestCase):
    def setUp(self):
        self.rm = RewardModel(RewardConfig(), DIMS)
        self.p = self.rm.init(jax.random.PRNGKey(0), ["coin_game", "harvest_common_open"])
        self.head, self.spec, self.buf = self.rm.hot_swap_head("gift", self.p["shared"], self.p["heads"])

    def test_known_names_get_donor_mean_unseen_names_zero(self):
        names = self.spec.features
        coin, harv = self.rm.specs["coin_game"], self.rm.specs["harvest_common_open"]
        wall = names.index("wall")
        want = (self.p["heads"]["coin_game"]["E"][coin.features.index("wall")]
                + self.p["heads"]["harvest_common_open"]["E"][harv.features.index("wall")]) / 2
        np.testing.assert_allclose(self.head["E"][wall], want, atol=1e-6)
        self.assertEqual(float(jnp.abs(self.head["E"][names.index("coins")]).sum()), 0.0)   # gift-only channel
        # one head row per gift channel, in the registry's feature order
        self.assertEqual(self.head["E"].shape[0], len(channel_names("gift", 13)))
        self.assertEqual(set(names), set(channel_names("gift", 13)))

    def test_unseen_action_row_is_zero_shared_action_row_is_donor_mean(self):
        acts = action_names("gift")
        self.assertEqual(float(jnp.abs(self.head["A"][acts.index("consume")]).sum()), 0.0)
        self.assertEqual(self.head["A"].shape, (9, RewardConfig().d))
        i = acts.index("turn_left")
        want = (self.p["heads"]["coin_game"]["A"][action_names("coin_game").index("turn_left")]
                + self.p["heads"]["harvest_common_open"]["A"][action_names("harvest_common_open").index("turn_left")]) / 2
        np.testing.assert_allclose(self.head["A"][i], want, atol=1e-6)

    def test_new_head_runs_and_ignores_the_unseen_channel(self):
        gift = channel_names("gift", 13)
        obs = jax.random.uniform(jax.random.PRNGKey(1), (2, 6, 11, 11, 13)) * 3
        act = jax.random.randint(jax.random.PRNGKey(2), (2, 6), 0, 9)
        rew = jax.random.normal(jax.random.PRNGKey(3), (2, 6))
        rp = dict(trunk=self.p["trunk"], shared=self.p["shared"], head=self.head)
        full = self.rm._seq(self.spec, self.buf, rp, obs, act, rew)
        zeroed = self.rm._seq(self.spec, self.buf, rp, obs.at[..., gift.index("coins")].set(0.0), act, rew)
        self.assertEqual(full.shape, (2, 6))
        np.testing.assert_allclose(full, zeroed, atol=1e-6)         # the hot-swapped feature changes nothing

    def test_chunked_equals_unchunked(self):
        obs = jax.random.uniform(jax.random.PRNGKey(4), (4, 5, 11, 11, 14))
        act = jax.random.randint(jax.random.PRNGKey(5), (4, 5), 0, 7)
        rew = jax.random.normal(jax.random.PRNGKey(6), (4, 5))
        rp = dict(trunk=self.p["trunk"], shared=self.p["shared"], head=self.p["heads"]["coin_game"])
        s, b = self.rm.specs["coin_game"], self.rm.bufs["coin_game"]
        np.testing.assert_allclose(self.rm.chunked(s, b, rp, obs, act, rew, 2), self.rm._seq(s, b, rp, obs, act, rew), atol=1e-5)


if __name__ == "__main__":
    unittest.main()


def test_team_input_shapes():
    import jax, jax.numpy as jnp
    from rewardopt.full_config import RewardConfig
    from rewardopt.hs_reward import RewardModel
    rc = RewardConfig(team_input=True)
    rm = RewardModel(rc, {"coin_game": (14, 8)})
    p = rm.init(jax.random.PRNGKey(0), ["coin_game"])
    rp = dict(trunk=p["trunk"], shared=p["shared"], head=p["heads"]["coin_game"])
    obs = jnp.ones((4, 8, 11, 11, 14)); act = jnp.zeros((4, 8), jnp.int32)
    out = rm.chunked(rm.specs["coin_game"], rm.bufs["coin_game"], rp, obs, act, jnp.ones((4, 8, 2)), 2)
    assert out.shape == (4, 8)
