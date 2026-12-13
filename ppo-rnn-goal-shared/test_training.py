"""Regression checks for the shared training procedure and both policies."""
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

from craftax.craftax_classic.constants import Action
from flax import serialization
import jax
import jax.numpy as jnp
import numpy as np

from collection import Config as RolloutConfig, SUCCESS, TIMEOUT, Trace, action_penalty, load_expert
from losses import group_rewards, make_loss, make_update
from policies.film import GoalPolicy as FiLMPolicy
from policies.residual import GoalPolicy as ResidualPolicy
from training import Config, load, run


class TrainingTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.env, cls.expert = load_expert(RolloutConfig())

    def test_group_rewards(self):
        status = np.array([[SUCCESS, TIMEOUT], [TIMEOUT, TIMEOUT], [SUCCESS, SUCCESS]])
        feasible, advantage = group_rewards(status, np.array([[1, 20], [20, 20], [1, 20]]),
                                            np.array([False, False, True]), SUCCESS, 20)
        np.testing.assert_array_equal(feasible, [True, False, True])
        np.testing.assert_allclose(advantage, [[0.55, -0.55], [0, 0], [0.05, -0.05]])

    def test_action_penalties(self):
        _, state = self.env.reset(jax.random.PRNGKey(2), self.env.default_params)
        self.assertTrue(action_penalty(state, state, Action.MAKE_IRON_PICKAXE.value))
        self.assertFalse(action_penalty(state, state, Action.NOOP.value))
        left = state.replace(player_direction=jnp.array(Action.LEFT.value))
        right = left.replace(player_direction=jnp.array(Action.RIGHT.value))
        self.assertTrue(action_penalty(left, left, Action.LEFT.value))
        self.assertFalse(action_penalty(left, right, Action.RIGHT.value))
        damaged = state.replace(player_health=state.player_health - 1)
        self.assertTrue(action_penalty(state, damaged, Action.NOOP.value))

    def test_initialization_and_masking(self):
        observation, _ = self.env.reset(jax.random.PRNGKey(1), self.env.default_params)
        carry = self.expert.init_hidden(1)
        expert_before = serialization.to_bytes(self.expert.params)
        for factory in (FiLMPolicy, ResidualPolicy):
            policy = factory(self.expert, 23)
            params = policy.init(jax.random.PRNGKey(0))
            hidden, logits, teacher, _ = policy.step(
                params, observation[None], jnp.array([False]), carry, jnp.array([1]))
            np.testing.assert_allclose(jax.nn.softmax(logits), jax.nn.softmax(teacher), atol=1e-6)
            trace = Trace(jnp.broadcast_to(hidden[:, None], (1, 2, 512)), jnp.zeros((1, 2), int),
                          jnp.zeros((1, 2)), jnp.array([[True, False]]),
                          jnp.array([1]), jnp.array([1]))
            labels, advantages = jnp.array([True]), jnp.array([0.5])
            loss = make_loss(policy)
            a, _ = loss(params, trace, labels, advantages)
            b, _ = loss(params, trace._replace(log_probs=jnp.array([[0., -999.]]),
                                               penalties=jnp.array([[True, True]])),
                        labels, advantages)
            np.testing.assert_allclose(a, b)
            optimizer, update = make_update(policy, Config(Path(".")))
            params, _, _ = update(params, optimizer.init(params), (trace, labels, advantages))
            neutral = policy.logits_from_hidden(params, hidden, 0)
            np.testing.assert_allclose(jax.nn.softmax(neutral), jax.nn.softmax(teacher), atol=1e-6)
        self.assertEqual(serialization.to_bytes(self.expert.params), expert_before)

    def test_smoke_training_and_checkpoint(self):
        for factory in (FiLMPolicy, ResidualPolicy):
            with TemporaryDirectory() as output:
                config = Config(Path(output), rounds=1, episodes_per_round=3, updates=2,
                                batch_size=8, eval_trials=8, base_steps=75)
                params = run(config, factory)
                restored = load(config.out / "latest.msgpack", params)
                self.assertEqual(serialization.to_bytes(params), serialization.to_bytes(restored))
                self.assertTrue((config.out / "best.msgpack").is_file())


if __name__ == "__main__":
    unittest.main()
