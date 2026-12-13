"""Regression checks for the likelihood checkpoint and PPO handoff."""
from importlib.util import find_spec
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch


class PickupTest(unittest.TestCase):
    def test_pickup_requires_continuous_ticks(self):
        from so101.simulator.pickup import PickupTracker

        row = {"grasped": True, "contact_jaws": ["fixed", "moving"], "bottom_height_m": 0.02}
        tracker = PickupTracker(240, row)
        for tick in range(1, 120):
            tracker.observe(row, tick)
        self.assertIsNone(tracker.first_pickup_tick)
        tracker.observe({**row, "grasped": False}, 120)
        for tick in range(121, 241):
            tracker.observe(row, tick)
        self.assertEqual(tracker.first_pickup_tick, 240)
        self.assertEqual(tracker.grasp_start_tick, 121)
        tracker.observe({**row, "grasped": False}, 241)
        self.assertEqual(tracker.first_pickup_tick, 240)
        self.assertEqual(tracker.grasp_start_tick, 121)

    @unittest.skipUnless(find_spec("torch"), "install the training extra")
    def test_pickup_prefix_and_balanced_batches_use_aligned_frame_indices(self):
        import numpy as np

        from so101.data.alignment import pickup_prefix
        from so101.data.demonstrations import Demonstration, DemonstrationDataset, VideoBatches

        array = np.zeros((100, 6), dtype=np.float32)
        meta = {"config": {"control_hz": 30, "setup": {"scene": {"physics_hz": 240}}},
                "pickup_grasp_tick": 561, "first_pickup_tick": 719}
        demo = Demonstration(Path("example"), meta, array, array, "test")
        self.assertIsNone(pickup_prefix(demo, 89))
        prefix = pickup_prefix(demo, 90)
        meta["first_pickup_tick"] = 720
        self.assertEqual(len(pickup_prefix(demo, 90).actions), 90)
        meta["first_pickup_tick"] = None
        self.assertIsNone(pickup_prefix(demo, 100))
        self.assertEqual(len(prefix.actions), 90)
        self.assertEqual(prefix.pickup_phase_start, 55)
        dataset = DemonstrationDataset([prefix], None, (32, 32), balance_pickup=True)
        self.assertEqual(len(dataset), 110)
        self.assertEqual(sum(frame >= 55 for _, frame in dataset.index), 55)
        batches = VideoBatches(dataset, batch_size=16, seed=42)
        self.assertEqual(sorted(index for batch in batches for index in batch), list(range(110)))


@unittest.skipUnless(find_spec("torchrl"), "install the training extra")
class TrainingTest(unittest.TestCase):
    def test_checkpoint_roundtrip_preserves_rgb_normalization(self):
        import torch
        from torchvision.models import resnet18

        from so101.config import compose_run
        from so101.policy.actor import RGBActor, load_actor, save_actor

        torch.set_num_threads(2)
        model = {**compose_run("training").model, "width": 32, "height": 32}
        pixel = torch.tensor([0, 127, 255], dtype=torch.uint8)
        inputs = {"rgb": pixel.reshape(1, 1, 1, 3, 1, 1).expand(1, 2, 2, 3, 32, 32),
                  "joints": torch.zeros((1, 3, 6))}
        imagenet_model = {**model, "imagenet_normalize": True}
        cases = ((model, pixel.float() / 127.5 - 1),
                 (imagenet_model, (pixel.float() / 255 - torch.tensor([.485, .456, .406])) /
                  torch.tensor([.229, .224, .225])))
        with TemporaryDirectory() as temporary, torch.no_grad():
            path = Path(temporary) / "actor.pt"
            for settings, expected in cases:
                actor = RGBActor(**settings).eval()
                save_actor(path, actor, "lift", settings, {})
                with patch("so101.policy.actor.resnet18", wraps=resnet18) as build:
                    loaded, _ = load_actor(path, "cpu")
                build.assert_called_once_with(weights=None)
                captured = []
                loaded.encoder.register_forward_pre_hook(lambda module, args: captured.append(args[0]))
                torch.testing.assert_close(actor(**inputs), loaded(**inputs))
                torch.testing.assert_close(captured[0][0, :, 0, 0], expected)

    def test_likelihood_handoff_and_one_ppo_update(self):
        import torch
        from tensordict import TensorDict

        from so101.config import compose_run
        from so101.policy.actor import RGBActor, load_actor, save_actor
        from so101.trainer.bc import likelihood
        from so101.trainer.ppo import LOG_PROB, operators, update

        torch.manual_seed(123)
        torch.set_num_threads(2)
        config = compose_run("training", ["ppo.epochs=1", "ppo.batch_size=2"])
        model = {**config.model, "width": 32, "height": 32}
        actor = RGBActor(**model).eval()
        inputs = {"rgb": torch.zeros((2, 2, 2, 3, 32, 32), dtype=torch.uint8),
                  "joints": torch.zeros((2, 3, 6))}
        actions = torch.tensor([[.9999, .1, .2, .3, -.9999, .0], [-.3, .1, -.2, 0, .1, .0]])
        bc_loss = likelihood(actor, inputs, actions)
        self.assertTrue(torch.isfinite(bc_loss))
        optimizer = torch.optim.Adam(actor.parameters(), lr=3e-4)
        bc_loss.backward()
        optimizer.step()

        with TemporaryDirectory() as temporary:
            path = Path(temporary) / "lift.pt"
            save_actor(path, actor, "lift", model, {})
            initialized, _ = load_actor(path, "cpu")
        torch.testing.assert_close(actor(**inputs), initialized(**inputs))
        policy, critic, objective = operators(initialized, 8, config.ppo, "cpu")
        data = TensorDict({**inputs, "action": actions,
                           "critic_state": torch.zeros((2, 8)), "advantage": torch.tensor([[1.], [-1.]]),
                           "value_target": torch.ones((2, 1))}, batch_size=(2,))
        with torch.no_grad():
            log_prob = policy.get_dist(data).log_prob(actions)
        data[LOG_PROB] = log_prob
        torch.testing.assert_close(-log_prob.mean(), likelihood(initialized, inputs, actions))
        optimizer = torch.optim.Adam([*initialized.parameters(), *critic.parameters()], lr=3e-5)
        loss, kl = update(data, objective, optimizer, config.ppo, "cpu", True)
        self.assertAlmostEqual(kl, 0.0, places=5)
        self.assertGreater(loss, 0)

    def test_gae_bootstraps_timeout_without_carrying_into_next_episode(self):
        import torch
        from tensordict import TensorDict
        from torchrl.modules import ValueOperator
        from torchrl.objectives.value import GAE

        from so101.trainer.ppo import calculate_advantage

        rollout = TensorDict({
            "critic_state": torch.tensor([[[1.]], [[3.]]]),
            "next": {"critic_state": torch.tensor([[[2.]], [[9.]]]),
                     "reward": torch.tensor([[[1.]], [[4.]]]),
                     "done": torch.ones(2, 1, 1, dtype=torch.bool),
                     "terminated": torch.tensor([[[False]], [[True]]])},
        }, batch_size=(2, 1))
        critic = ValueOperator(torch.nn.Identity(), in_keys=["critic_state"])
        gae = GAE(gamma=.5, lmbda=.95, value_network=None, vectorized=False)
        values = calculate_advantage(rollout, critic, gae, "cpu")["value_target"]
        torch.testing.assert_close(values, torch.tensor([[2.], [4.]]))


def _observation(seed, steps):
    import numpy as np

    return {"rgb": np.array([seed, steps], np.uint8), "joints": np.array([steps], np.float32),
            "critic_state": np.array([seed], np.float32)}


def scripted_worker(connection, task_name, model, targets, reward, overrides):
    import time
    import traceback

    import numpy as np

    from so101.trainer.parallel import WorkerFailure

    state = {"seed": 0, "steps": 0}
    try:
        while True:
            message = connection.recv()
            if message is None:
                break
            command, payload = message
            if command == "reset":
                state = {"seed": int(payload), "steps": 0}
                connection.send(_observation(state["seed"], 0))
            elif command == "step":
                time.sleep(0.25)
                state["steps"] += 1
                finished = state["steps"] >= 2
                connection.send({"critic": np.array([state["steps"]], np.float32), "reward": float(state["seed"]),
                                 "terminated": False, "truncated": finished,
                                 "applied_action": np.asarray(payload, np.float32),
                                 "reason": "timeout" if finished else None,
                                 "inputs": None if finished else _observation(state["seed"], state["steps"])})
            else:
                raise RuntimeError(f"bad command {command}")
    except Exception:
        try:
            connection.send(WorkerFailure(traceback.format_exc()))
        except Exception:
            pass
    finally:
        connection.close()


def scripted_eval_worker(connection, task_name, overrides, targets, size):
    import time
    import traceback

    import numpy as np

    from so101.evaluation.parallel import WorkerFailure

    observation = {"prompt": "lift the cube", "rgb": np.zeros((2, 3, size[1], size[0]), np.uint8),
                   "right_arm": np.zeros(6, np.float32)}
    seed = None
    try:
        while True:
            message = connection.recv()
            if message is None:
                break
            command, payload = message
            if command == "reset":
                seed = int(payload)
                connection.send({"done": False, "observation": observation})
            elif command == "step":
                time.sleep(0.3)
                connection.send({"done": True, "result": {"seed": seed, "reason": "timeout", "steps": 1}})
            else:
                raise RuntimeError(command)
    except Exception:
        try:
            connection.send(WorkerFailure(traceback.format_exc()))
        except Exception:
            pass
    finally:
        connection.close()


def failing_worker(connection, task_name, model, targets, reward, overrides):
    import traceback

    import numpy as np

    from so101.trainer.parallel import WorkerFailure

    try:
        while True:
            message = connection.recv()
            if message is None:
                break
            command, _ = message
            if command == "reset":
                connection.send({"critic_state": np.zeros(1, np.float32)})
            else:
                raise RuntimeError("step failed")
    except Exception:
        try:
            connection.send(WorkerFailure(traceback.format_exc()))
        except Exception:
            pass
    finally:
        connection.close()


class ParallelEnvironmentTest(unittest.TestCase):
    def test_workers_step_together_and_reset_finished_episodes(self):
        from time import perf_counter

        import numpy as np

        from so101.trainer.parallel import EnvironmentPool

        pool = EnvironmentPool(4, "lift", {}, {}, {"shaping": 0.25}, [], worker=scripted_worker, context="fork")
        try:
            pool.reset([3, 5, 7, 9])
            self.assertEqual([int(obs["critic_state"][0]) for obs in pool.observations], [3, 5, 7, 9])
            started = perf_counter()
            replies = pool.step([np.zeros(1, np.float32) for _ in range(4)])
            self.assertLess(perf_counter() - started, 0.6)
            self.assertEqual([reply["reason"] for reply in replies], [None, None, None, None])
            self.assertTrue(all(reply["inputs"]["joints"][0] == 1 for reply in replies))
            replies = pool.step([np.full(1, 4, np.float32) for _ in range(4)])
            self.assertTrue(all(reply["truncated"] and reply["reason"] == "timeout" for reply in replies))
            pool.reset_at([1], [11])
            self.assertEqual(int(pool.observations[1]["critic_state"][0]), 11)
            self.assertEqual(int(pool.observations[0]["critic_state"][0]), 3)
        finally:
            pool.close()
            self.assertEqual(pool.processes, [])

    def test_spawned_lift_environments_step(self):
        import numpy as np
        from omegaconf import OmegaConf

        from so101.config import compose_run
        from so101.trainer.parallel import EnvironmentPool

        settings = compose_run("training")
        reward = {"shaping": 0.25, "gamma": 0.998, "fall_penalty": 0.25}
        pool = EnvironmentPool(2, "lift", OmegaConf.to_container(settings.model, resolve=True),
                               OmegaConf.to_container(settings.targets, resolve=True), reward, [])
        try:
            pool.reset([3, 5])
            replies = pool.step([np.zeros(6, np.float32), np.zeros(6, np.float32)])
            self.assertEqual(replies[0]["applied_action"].shape, (6,))
            self.assertFalse(replies[0]["terminated"] or replies[0]["truncated"])
            self.assertFalse(replies[1]["terminated"] or replies[1]["truncated"])
            self.assertEqual(pool.observations[0]["rgb"].shape, (2, 2, 3, 144, 192))
            self.assertNotEqual(replies[0]["reward"], replies[1]["reward"])
        finally:
            pool.close()

    @unittest.skipUnless(find_spec("torch"), "install the policy extra")
    def test_validation_episodes_step_together(self):
        from time import perf_counter

        import torch
        from omegaconf import OmegaConf

        from so101.config import compose_run
        from so101.evaluation.parallel import evaluate_parallel
        from so101.policy.actor import InferencePolicy

        batch_sizes = []

        class ZeroActor(torch.nn.Module):
            def forward(self, rgb, joints):
                batch = rgb.shape[0]
                batch_sizes.append(batch)
                return torch.zeros(batch, 6), torch.full((batch, 6), 0.15)

        settings = compose_run("training")
        policy = InferencePolicy(ZeroActor(), "lift", OmegaConf.to_container(settings.model, resolve=True),
                                 OmegaConf.to_container(settings.targets, resolve=True), "cpu")
        started = perf_counter()
        episodes = evaluate_parallel(policy, [3, 5, 7], [], 2, worker=scripted_eval_worker, context="fork")
        self.assertLess(perf_counter() - started, 0.95)
        self.assertEqual([episode["seed"] for episode in episodes], [3, 5, 7])
        self.assertEqual(batch_sizes, [2, 2])

    @unittest.skipUnless(find_spec("torch"), "install the policy extra")
    def test_parallel_validation_matches_one_step_serial(self):
        import torch
        from omegaconf import OmegaConf

        from so101.config import compose_run
        from so101.evaluation.rollouts import evaluate
        from so101.policy.actor import InferencePolicy

        class ZeroActor(torch.nn.Module):
            def forward(self, rgb, joints):
                batch = rgb.shape[0]
                return torch.zeros(batch, 6), torch.full((batch, 6), 0.15)

        settings = compose_run("training")
        policy = InferencePolicy(ZeroActor(), "lift", OmegaConf.to_container(settings.model, resolve=True),
                                 OmegaConf.to_container(settings.targets, resolve=True), "cpu")
        overrides = ["max_steps=1"]
        serial = evaluate(policy, [3, 5], overrides, workers=1)
        parallel = evaluate(policy, [3, 5], overrides, workers=2)
        self.assertEqual([episode["seed"] for episode in parallel["episodes"]], [3, 5])
        self.assertEqual([episode["steps"] for episode in parallel["episodes"]],
                         [episode["steps"] for episode in serial["episodes"]])
        self.assertEqual([episode["reason"] for episode in parallel["episodes"]],
                         [episode["reason"] for episode in serial["episodes"]])

    def test_worker_failure_is_reported_on_the_pipe(self):
        import numpy as np

        from so101.trainer.parallel import EnvironmentPool

        pool = EnvironmentPool(2, "lift", {}, {}, {}, [], worker=failing_worker, context="fork")
        try:
            pool.reset([1, 2])
            with self.assertRaises(RuntimeError) as caught:
                pool.step([np.zeros(1, np.float32), np.zeros(1, np.float32)])
            self.assertIn("step failed", str(caught.exception))
        finally:
            pool.close()
