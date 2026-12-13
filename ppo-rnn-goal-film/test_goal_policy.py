import unittest
import jax
import jax.numpy as jnp
import numpy as np
from flax.core import unfreeze
from policy import GoalAdapter


class AdapterTest(unittest.TestCase):
    def test_initialization_and_neutral(self):
        adapter = GoalAdapter(dropout=0)
        h = jnp.ones((2, 512)); z = jnp.ones((2, 512)); base = jnp.arange(34.).reshape(2, 17)
        goals = jnp.array([0, 1])
        params = adapter.init(jax.random.PRNGKey(0), h, z, base, goals)
        np.testing.assert_array_equal(adapter.apply(params, h, z, base, goals), base)
        params = unfreeze(params)
        params['params']['Dense_1']['bias'] = jnp.ones(17)
        output = adapter.apply(params, h, z, base, goals)
        np.testing.assert_array_equal(output[0], base[0])
        np.testing.assert_array_equal(output[1], base[1] + 1)
        self.assertEqual(sum(x.size for x in jax.tree.leaves(params)), 144753)

    def test_frozen_inputs_receive_no_gradient(self):
        adapter = GoalAdapter(dropout=0)
        h = jnp.ones((1, 512)); z = jnp.ones((1, 512)); base = jnp.ones((1, 17))
        params = unfreeze(adapter.init(jax.random.PRNGKey(0), h, z, base, 1))
        params['params']['Dense_1']['kernel'] = jnp.ones_like(params['params']['Dense_1']['kernel'])
        grads = jax.grad(lambda h, z, b: adapter.apply(params, h, z, b, 1).sum(), argnums=(0, 1, 2))(h, z, base)
        for grad in grads:
            np.testing.assert_array_equal(grad, jnp.zeros_like(grad))
        # Treat these arrays as a toy frozen network's parameters and differentiate
        # through its feature computation as well as the adapter.
        def objective(expert):
            h2 = h * expert['encoder']
            z2 = h2 * expert['actor']
            b2 = base * expert['logits']
            return adapter.apply(params, h2, z2, b2, 1).sum()
        expert = {'encoder': jnp.ones_like(h), 'actor': jnp.ones_like(z), 'logits': jnp.ones_like(base)}
        for grad in jax.tree.leaves(jax.grad(objective)(expert)):
            np.testing.assert_array_equal(grad, jnp.zeros_like(grad))

if __name__ == '__main__':
    unittest.main()
