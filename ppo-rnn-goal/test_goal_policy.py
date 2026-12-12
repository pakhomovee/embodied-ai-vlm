import unittest
from types import SimpleNamespace

import jax
import jax.numpy as jnp
import numpy as np
from data import NEUTRAL, training_examples
from flax.core import unfreeze
from policy import GoalAdapter


class GoalPolicyTest(unittest.TestCase):
    def test_neutral_bypasses_nonzero_residual(self):
        adapter = GoalAdapter()
        hidden = jnp.ones((2, 4))
        baseline = jnp.arange(6, dtype=jnp.float32).reshape(2, 3)
        goals = jnp.array([NEUTRAL, 1])
        params = unfreeze(adapter.init(jax.random.PRNGKey(0), hidden, baseline, goals))
        params["params"]["Dense_1"]["bias"] = jnp.ones(3)

        logits = adapter.apply(params, hidden, baseline, goals)

        np.testing.assert_array_equal(logits[0], baseline[0])
        np.testing.assert_array_equal(logits[1], baseline[1] + 1)

    def test_contrast_uses_first_divergence_at_a_shared_observation(self):
        def branch(goal, observations, actions):
            return SimpleNamespace(
                goal=goal,
                observations=np.array(observations)[:, None],
                actions=np.array(actions),
            )

        group = SimpleNamespace(
            hidden=jnp.zeros(1),
            branches=[
                branch(0, [0, 1, 2], [1, 2]),
                branch(1, [0, 1, 3], [1, 3]),
                branch(2, [0, 2, 4], [1, 4]),
            ],
        )

        def base_step(hidden, obs, _):
            return hidden + obs, jnp.zeros((len(obs), 5)), None

        examples, pairs = training_examples(
            [group], SimpleNamespace(base_step=base_step)
        )

        np.testing.assert_array_equal(examples.actions, [1, 2, 1, 3, 1, 4])
        np.testing.assert_array_equal(pairs.actions, [[2, 3]])
        np.testing.assert_array_equal(pairs.goals, [[1, 2]])
        np.testing.assert_array_equal(pairs.hidden, [[1]])


if __name__ == "__main__":
    unittest.main()
