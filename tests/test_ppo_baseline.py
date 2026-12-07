"""Numerical boundary tests; run the separate real-environment smoke command too."""
import numpy as np
import pytest
import jax
import jax.numpy as jnp
from flax import serialization
from ppo_baseline.train import Config, GOAL, WOOD, TABLE, advantages, task_reward, SPLITS, TASKS, Learner


def test_reward_only_on_new_achievements():
    before = jnp.zeros((2, 32), bool)
    after = before.at[0, GOAL].set(True).at[1, WOOD].set(True).at[1, TABLE].set(True)
    np.testing.assert_allclose(task_reward(before, after, "goal"), [1, 0])
    np.testing.assert_allclose(task_reward(before, after, "stages"), [1, .35])
    np.testing.assert_array_equal(task_reward(after, after, "stages"), [0, 0])


def test_gae_does_not_cross_reset():
    rewards = jnp.array([[1.], [10.]])
    values = jnp.array([[.2], [.3]])
    adv = advantages(rewards, values, jnp.array([[True], [False]]), jnp.array([.4]))
    np.testing.assert_allclose(adv[:, 0], [.8, 10 + .99 * .4 - .3], rtol=1e-6)


def test_splits_and_batch_validation():
    sets = [set(range(*value)) for value in SPLITS.values()]
    assert all(not a.intersection(b) for i, a in enumerate(sets) for b in sets[i+1:])
    with pytest.raises(ValueError):
        Config(envs=3, minibatch=128).validate()
    with pytest.raises(ValueError):
        Config(horizon=0).validate()


@pytest.mark.skipif(__import__('os').environ.get('PPO_INTEGRATION') != '1',
                    reason='Set PPO_INTEGRATION=1 for real Craftax compilation')
def test_real_update_and_exact_resume():
    learner = Learner(Config(envs=1, rollout=2, minibatch=2, epochs=1, horizon=1))
    original = learner.initial()
    first, metrics = jax.block_until_ready(learner.update(original))
    assert np.isfinite(metrics).all()
    assert int(metrics[1]) == 2  # both transitions finish their one-action episode
    assert int(first[0].step) == 1
    restored = jax.tree.map(jnp.asarray, serialization.from_bytes(first, serialization.to_bytes(first)))
    a, ma = jax.block_until_ready(learner.update(first))
    b, mb = jax.block_until_ready(learner.update(restored))
    for x, y in zip(jax.tree.leaves(a), jax.tree.leaves(b)):
        np.testing.assert_array_equal(x, y)
    np.testing.assert_array_equal(ma, mb)
    assert any(not np.array_equal(x, y) for x, y in
               zip(jax.tree.leaves(original[0].params), jax.tree.leaves(first[0].params)))


@pytest.mark.parametrize("task", TASKS)
def test_each_task_rewards_only_its_native_goal(task):
    goal, horizon, demo_task = TASKS[task]
    before = jnp.zeros((1, 32), bool)
    after = before.at[0, goal].set(True)
    np.testing.assert_array_equal(task_reward(before, after, "goal", goal), [1])
    for other, _, _ in TASKS.values():
        if other != goal:
            np.testing.assert_array_equal(task_reward(before, after, "goal", other), [0])
    Config(task=task, horizon=horizon).validate()
    if demo_task is None:
        with pytest.raises(ValueError):
            Config(task=task, bc_epochs=1).validate()
