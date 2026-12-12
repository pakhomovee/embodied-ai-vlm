"""Regression checks for the likelihood checkpoint and PPO handoff."""
from importlib.util import find_spec
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest


@unittest.skipUnless(find_spec("torchrl"), "install the training extra")
class TrainingTest(unittest.TestCase):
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
