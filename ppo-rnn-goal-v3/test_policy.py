import unittest

import jax
import jax.numpy as jnp
import numpy as np

from policy import ActorFiLM


class ActorFiLMTest(unittest.TestCase):
    def test_initialization_and_neutral_bypass(self):
        rng = np.random.default_rng(42)
        actor = {
            f"Dense_{i}": {"kernel": jnp.asarray(rng.normal(size=shape), dtype=jnp.float32),
                           "bias": jnp.asarray(rng.normal(size=shape[-1]), dtype=jnp.float32)}
            for i, shape in enumerate(((512, 512), (512, 512), (512, 17)), 1)
        }
        hidden = jnp.asarray(rng.normal(size=(2, 512)), dtype=jnp.float32)
        network = ActorFiLM(4)
        params = network.init(jax.random.PRNGKey(0), hidden, jnp.array([0, 1]), actor)
        x = hidden
        for i in (1, 2):
            x = jax.nn.relu(x @ actor[f"Dense_{i}"]["kernel"] + actor[f"Dense_{i}"]["bias"])
        baseline = x @ actor["Dense_3"]["kernel"] + actor["Dense_3"]["bias"]
        np.testing.assert_allclose(network.apply(params, hidden, jnp.array([0, 1]), actor), baseline)
        params["params"]["film_1"]["bias"] = jnp.ones(1024)
        result = network.apply(params, hidden, jnp.array([0, 1]), actor)
        np.testing.assert_allclose(result[0], baseline[0])
        self.assertFalse(np.allclose(result[1], baseline[1]))


if __name__ == "__main__":
    unittest.main()
