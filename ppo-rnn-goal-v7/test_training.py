"""Local regressions and a two-update training smoke run."""
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

from train import Config, run

from craftax.craftax_classic.constants import Action, BlockType, DIRECTIONS
from flax import serialization
import jax
import jax.numpy as jnp
import numpy as np

from collection import Config as RolloutConfig, Trace, branch_source, load_expert
from collection_v6 import BLOCKED, CRAFT, LAVA, PLACE, action_reasons, collect_group_trials, select_feasible
from direct_film import GoalPolicy as DirectPolicy
from losses import clipped_loss
from losses import group_rewards
from losses_v6 import make_loss, make_update
from policies.film import GoalPolicy as EmbeddedPolicy
from training import load


class TrainingTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.env, cls.expert = load_expert(RolloutConfig())

    def test_select_goals(self):
        rng = np.random.default_rng(1)
        available = np.array([True, True, True, True, False])
        completed = np.array([True, False, False, False, False])
        total, per_round = np.array([0, 0, 0, 1000000, 0, 0]), np.zeros(6, dtype=int)
        chosen = select_feasible(rng, available, completed, (), total=total,
                                 round_counts=per_round)
        self.assertEqual(len(set(chosen)), 2)
        self.assertNotIn((3, True), chosen)
        np.testing.assert_array_equal(per_round, [0, 0, 1, 1, 1, 0])

    def test_adaptive_trial_collection(self):
        trial_keys = np.arange(2 * 20 * 2, dtype=np.uint32).reshape(2, 20, 2)

        def collect(_params, groups, batch_keys):
            for goal, key in zip(groups, batch_keys):
                yield np.array([0 if goal == "easy" else 2]), key[None]

        indices, statuses, used = collect_group_trials(
            collect, None, ["easy", "hard"], trial_keys, stop_after=3)
        np.testing.assert_array_equal(np.bincount(indices), [3, 20])
        np.testing.assert_array_equal(used[indices == 0], trial_keys[0, :3])
        np.testing.assert_array_equal(used[indices == 1], trial_keys[1])
        self.assertEqual(int((statuses == 0).sum()), 3)

    def test_terminal_demonstration_and_group_carry(self):
        steps = 5
        observed = jnp.arange(steps)[:, None]
        carries = jnp.arange(steps)[:, None, None] + 10
        events = jnp.zeros((steps, 22), dtype=bool).at[2, 0].set(True).at[3, 5].set(True)
        dones = jnp.array([False, False, True, True, True])
        trajectory = (observed, observed, carries, events, dones)
        static = jnp.zeros(22, dtype=bool).at[1].set(True)
        with patch("collection.build_rollouts", return_value=(lambda _: (None, None, trajectory), None)):
            with patch("collection.feasible_goals", return_value=static):
                source = branch_source(RolloutConfig(base_steps=steps, trigger_interval=2),
                                       None, None, lambda *args: [(1, True), (2, True)], metadata=True)
                rows = list(source(7, np.random.default_rng(0)))
        self.assertEqual({(branch.goal, step, provenance) for branch, _, step, provenance in rows},
                         {(1, 1, 2), (2, 1, 1)})
        for branch, episode, _, _ in rows:
            self.assertEqual(episode, 7)
            np.testing.assert_array_equal(branch.hidden, [11])

    def test_action_reasons(self):
        _, state = self.env.reset(jax.random.PRNGKey(2), self.env.default_params)
        state = state.replace(player_direction=jnp.array(Action.LEFT.value))
        target = state.player_position + DIRECTIONS[Action.LEFT.value]

        def terrain(block):
            return state.replace(map=state.map.at[tuple(target)].set(block.value))

        def check(before, action, expected, after=None):
            self.assertEqual(int(action_reasons(before, before if after is None else after,
                                                action.value)), expected)

        grass = terrain(BlockType.GRASS)
        check(grass, Action.DO, 0)
        check(grass, Action.DO, 0, grass.replace(inventory=grass.inventory.replace(sapling=1)))
        check(grass, Action.NOOP, 0, grass.replace(player_health=grass.player_health - 1))
        wall = terrain(BlockType.STONE)
        check(wall, Action.LEFT, BLOCKED)
        check(wall.replace(player_direction=jnp.array(Action.RIGHT.value)), Action.LEFT, 0, wall)
        check(wall.replace(is_sleeping=jnp.array(True)), Action.LEFT, 0)
        lava = terrain(BlockType.LAVA)
        check(lava, Action.LEFT, LAVA, lava.replace(player_position=target, player_health=0))
        check(grass, Action.MAKE_IRON_PICKAXE, CRAFT)
        table = terrain(BlockType.CRAFTING_TABLE)
        check(table.replace(inventory=table.inventory.replace(wood=1)), Action.MAKE_WOOD_SWORD, 0)
        check(grass, Action.PLACE_TABLE, PLACE)
        check(grass.replace(inventory=grass.inventory.replace(wood=2)), Action.PLACE_TABLE, 0)
        water = terrain(BlockType.WATER).replace(inventory=state.inventory.replace(stone=1))
        check(water, Action.PLACE_STONE, 0)
        check(water, Action.PLACE_FURNACE, PLACE)

    def test_policy_and_objective(self):
        expert = self.expert
        policy = DirectPolicy(expert, 23)
        old = EmbeddedPolicy(expert, 23)
        key = jax.random.PRNGKey(0)
        params, original = policy.init(key), old.init(key)
        self.assertEqual(sum(x.size for x in jax.tree.leaves(params)), 45056)
        hidden = jax.random.normal(key, (2, 100, 512))
        goals = jnp.array([3, 5])
        logits = policy.logits_from_hidden(params, hidden, goals[:, None])
        np.testing.assert_array_equal(logits, old.logits_from_hidden(original, hidden, goals[:, None]))
        np.testing.assert_array_equal(logits[:, 0], policy.logits_from_hidden(params, hidden[:, 0], goals))
        grads = jax.grad(lambda p: policy.logits_from_hidden(p, hidden[0], 3).sum())(params)
        for matrix in jax.tree.leaves(grads):
            self.assertTrue(np.all(np.asarray(matrix)[np.arange(22) != 2] == 0))
            self.assertTrue(np.any(np.asarray(matrix)[2] != 0))

        trace = Trace(hidden, jnp.zeros((2, 100), int), jax.nn.log_softmax(logits)[..., 0],
                      jnp.zeros((2, 100), bool).at[0, 0].set(True), jnp.array([100, 0]), goals)
        advantage = jnp.zeros(2)
        config = Config(Path("."))
        loss = make_loss(policy)
        value, _ = loss(params, (trace, advantage, jnp.ones_like(advantage, dtype=bool), jnp.array([1., 0., 0.])), (trace, advantage, jnp.ones_like(advantage, dtype=bool), jnp.array([0., 1., 1.])))
        self.assertAlmostEqual(float(value), 0.001)
        padded = trace._replace(log_probs=trace.log_probs.at[1].set(-10000))
        self.assertAlmostEqual(float(loss(params, (padded, advantage, jnp.ones_like(advantage, dtype=bool), jnp.array([1., 0., 0.])), (padded, advantage, jnp.ones_like(advantage, dtype=bool), jnp.array([0., 1., 1.])))[0]), 0.001)
        clear = trace._replace(penalties=jnp.zeros_like(trace.penalties))
        self.assertEqual(float(loss(params, (clear, advantage, jnp.ones_like(advantage, dtype=bool), jnp.array([1., 0., 0.])), (clear, advantage, jnp.ones_like(advantage, dtype=bool), jnp.array([0., 1., 1.])))[0]), 0)
        optimizer, update, gradients = make_update(policy, config)
        norms, _ = gradients(params, ((trace, advantage, jnp.ones_like(advantage, dtype=bool), jnp.array([1., 0., 0.])), (trace, advantage, jnp.ones_like(advantage, dtype=bool), jnp.array([0., 1., 1.]))))
        self.assertGreater(float(norms[-1]), 0)
        updated, _, _ = update(params, optimizer.init(params), ((trace, advantage, jnp.ones_like(advantage, dtype=bool), jnp.array([1., 0., 0.])), (trace, advantage, jnp.ones_like(advantage, dtype=bool), jnp.array([0., 1., 1.]))))
        np.testing.assert_array_equal(policy.logits_from_hidden(params, hidden, 0),
                                      policy.logits_from_hidden(updated, hidden, 0))

    def test_rewards_and_clipping(self):
        _, advantages = group_rewards(np.array([[0, 2], [2, 2]]), np.array([[1, 20], [20, 20]]),
                                      np.array([True, True]), 0, 20)
        np.testing.assert_allclose(advantages, [[0.55, -0.55], [0, 0]])
        np.testing.assert_allclose(clipped_loss(jnp.array([1.5, 0.5]), jnp.array([1., -1.])),
                                   [-1.2, 0.8])

    def test_smoke_and_reload(self):
        with TemporaryDirectory() as output:
            config = Config(Path(output), rounds=1, split_rounds=1, episodes_per_round=3,
                            base_steps=30, updates=2, batch_size=8, eval_trials=8,
                            panel_episodes=0)
            params = run(config)
            jax.tree.map(np.testing.assert_array_equal, params, load(config.out / "latest.msgpack", params))
            jax.tree.map(np.testing.assert_array_equal, params, run(config))
            rows = [json.loads(row) for row in (config.out / "metrics.jsonl").read_text().splitlines()]
            report = next(row for row in rows if "training" in row)
            self.assertEqual(sum("update" in row for row in rows), report["applied_updates"])
            counts = next(row for row in rows if "regularizer_trajectories" in row)
            self.assertEqual(counts["regularizer_trajectories"], sum(v["attempts"] for v in report["training"].values()))
            self.assertTrue(any("fixed_ppo_before" in row for row in rows))


if __name__ == "__main__":
    unittest.main()
