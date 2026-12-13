from importlib.util import find_spec
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

import numpy as np

from so101.actuator.targets import JointTargets
from so101.config import compose_run


@unittest.skipUnless(find_spec("torchrl"), "install the training extra")
class ChunkTest(unittest.TestCase):
    def setUp(self):
        import torch
        torch.set_num_threads(2)
        self.targets = JointTargets(**compose_run("training").targets)

    def test_future_labels_mask_and_history(self):
        import torch
        from so101.data.demonstrations import Demonstration, DemonstrationDataset, VideoBatches
        from so101.trainer.bc import chunk_loss

        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            frames = np.broadcast_to(np.array([250, 1, 200, 3], np.uint8)[:,None,None,None,None],
                                     (4, 2, 3, 32, 32)).copy()
            np.savez(root / "test.npz", rgb=frames)
            states = np.arange(24, dtype=np.float32).reshape(4, 6)
            actions = states + 2
            meta = {"prepared": True, "steps": 4, "phases": ["approach"] * 3 + ["lift"]}
            demo = Demonstration(root, meta, states, actions, "x", replay_frames=root/"test.npz")
            data = DemonstrationDataset([demo], self.targets, (32,32), horizon=3, history_stride=2,
                                        phase_balance=True)
            inputs, labels, mask = data[2]
            np.testing.assert_array_equal(inputs["rgb"], frames[[0,2]])
            np.testing.assert_array_equal(inputs["joints"][-1], self.targets.norm(actions[1]))
            np.testing.assert_array_equal(labels[1], self.targets.label(actions[3]))
            np.testing.assert_array_equal(mask, [True,True,False])
            self.assertGreater(data.phase_weights[3], data.phase_weights[0])
            self.assertEqual(sum(map(len, VideoBatches(data, 3, 42))), 4)
            self.assertEqual(data[3][2].sum(), 1)
            pred = torch.tensor(labels).unsqueeze(0)
            pred[:,2] = 100
            self.assertEqual(float(chunk_loss(pred,torch.tensor(labels)[None],torch.tensor(mask)[None])), 0)

    def test_v2_checkpoint_and_previous_command_ablation(self):
        import torch
        from so101.policy.actor import ChunkActor, load_actor, save_actor

        cfg = dict(width=32, height=32, horizon=5, execute=2, history_stride=2,
                   previous_command=False, hidden=32, heads=4, layers=1, dropout=0.)
        actor = ChunkActor(**cfg).eval()
        rgb = torch.zeros((2,2,2,3,32,32),dtype=torch.uint8)
        joints = torch.rand(2,3,6)
        result = actor(rgb,joints)
        self.assertEqual(result.shape, (2,5,6))
        self.assertTrue((result.abs()<=1).all())
        joints = joints.clone()
        joints[:,-1] += 5
        with TemporaryDirectory() as tmp:
            file = Path(tmp)/"policy.pt"
            save_actor(file,actor,"stack",cfg,{})
            loaded, payload = load_actor(file,"cpu")
            self.assertEqual(payload["version"], 2)
            torch.testing.assert_close(result, loaded(rgb,joints))
        result.abs().mean().backward()
        self.assertIsNotNone(actor.queries.grad)

    def test_replanning_consumes_fresh_observations_and_resets(self):
        import torch
        from so101.policy.actor import InferencePolicy

        calls = []
        class Stub(torch.nn.Module):
            def forward(self, rgb, joints):
                calls.append(joints.cpu().numpy().copy())
                return torch.ones(1, 4, 6)

        cfg = dict(width=32,height=32,execute=2,history_stride=2)
        policy = InferencePolicy(Stub(),"lift",cfg,dict(compose_run("training").targets),"cpu")
        image = np.zeros((480,640,3),np.uint8)
        def step(i):
            return policy.get_actions({"prompt":"lift the cube","state":{"right_arm":np.full(6,i)},
                                       "images":{"front":image,"wrist":image}})
        first, second, third = step(0), step(1), step(2)
        self.assertEqual(len(calls), 2)
        np.testing.assert_allclose(second-first, self.targets.slew)
        np.testing.assert_allclose(third-second, self.targets.slew)
        np.testing.assert_array_equal(calls[1][0,0],self.targets.norm(np.zeros(6)))
        np.testing.assert_array_equal(calls[1][0,1],self.targets.norm(np.full(6,2)))
        policy.reset()
        np.testing.assert_array_equal(step(0),first)
        self.assertEqual(len(calls), 3)

    def test_selection_prioritizes_closed_loop_progress(self):
        from so101.trainer.bc import checkpoint_score
        def score(rate, pickup, loss):
            return checkpoint_score(dict(success_rate=rate,pickup_rate_by_300=pickup,grasp_rate=.3,
                                         contact_rate=.5),"success_rate",loss,True)
        self.assertGreater(score(.1,.1,.8),score(0,.8,.2))
        self.assertGreater(score(0,.5,.8),score(0,.4,.2))
        self.assertGreater(score(0,.5,.1),score(0,.5,.2))
