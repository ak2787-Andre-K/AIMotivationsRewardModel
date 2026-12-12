import unittest

import jax
import jax.numpy as jnp
import numpy as np

from rewardopt.pu_reinforce import _coin


class TestPU(unittest.TestCase):
    def test_score_function_matches_autodiff(self):
        """vjp(eps/sigma / n) == grad_theta mean log N(mu + sigma*eps | mu_theta, sigma)."""
        k1, k2, k3 = jax.random.split(jax.random.PRNGKey(0), 3)
        X = jax.random.normal(k1, (6, 5, 3))
        theta = jax.random.normal(k2, (3,))
        mu_fn = lambda th: jnp.tanh(X @ th)
        sigma = 0.1
        mu, vjp = jax.vjp(mu_fn, theta)
        eps = jax.random.normal(k3, mu.shape)
        (g,) = vjp(eps / sigma / eps.size)
        r = jax.lax.stop_gradient(mu + sigma * eps)
        logp = lambda th: (-0.5 * ((r - mu_fn(th)) / sigma) ** 2).mean()
        np.testing.assert_allclose(g, jax.grad(logp)(theta), rtol=1e-5, atol=1e-6)

    def test_coin_rate(self):
        # agent 0 picks its own coin (+1); agent 1 picks agent 0's coin (+1 to 1, -2 to 0)
        info = {"eat_own_coins": jnp.array([[2.0, 0.0]])}      # env reports own pickups * 2
        r = jnp.array([[1.0 - 2.0, 1.0]])
        num, den = _coin(info, None, r)
        self.assertAlmostEqual(float(num / den), 0.5)


if __name__ == "__main__":
    unittest.main()
