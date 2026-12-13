"""Regression checks for the likelihood checkpoint and PPO handoff."""
from importlib.util import find_spec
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
        loss, kl = update(data, objective, optimizer, config.ppo, "cpu")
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
