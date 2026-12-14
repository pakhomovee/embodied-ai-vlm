"""Coverage and checkpoint contracts for the streamed Lift experiment."""
from importlib.util import find_spec
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest

import numpy as np


@unittest.skipUnless(find_spec("torchrl"), "install the training extra")
class StreamedDaggerTest(unittest.TestCase):
    def test_queries_cover_decisions_and_manipulation_phases(self):
        from scripts.lift_dagger.aggregate import choose

        rng = np.random.default_rng(42)
        phases = np.repeat(["approach", "descend", "lift", "hold"], 20)
        ids = choose(phases, rng)
        self.assertEqual(len(ids), 20)
        self.assertTrue(np.all(np.diff(ids) > 0))
        self.assertEqual(set(ids // 10), set(range(8)))
        for label, minimum in [("descend", 5), ("lift", 4), ("hold", 3)]:
            self.assertGreaterEqual(sum(phases[ids] == label), minimum)
        np.testing.assert_array_equal(choose(phases[:7], rng), np.arange(7))

    def test_each_five_round_cycle_revisits_every_anchor_once(self):
        from scripts.lift_dagger.aggregate import anchor_ids

        for first in (1, 6):
            groups = [anchor_ids(i) for i in range(first, first + 5)]
            self.assertTrue(all(len(group) == 200 for group in groups))
            np.testing.assert_array_equal(np.sort(np.concatenate(groups)), np.arange(1000))
        np.testing.assert_array_equal(anchor_ids(6), anchor_ids(1))

    def test_continuation_checks_every_optimizer_step(self):
        from scripts.lift_dagger.aggregate import check_steps

        opt = SimpleNamespace(state={0: {"step": 1250}, 1: {"step": 1250}})
        check_steps(opt, 5)
        opt.state[1]["step"] -= 1
        with self.assertRaises(ValueError):
            check_steps(opt, 5)

    def test_residual_checkpoint_versions_preserve_predictions(self):
        import torch
        from scripts.lift_dagger.train_stream import model, target_cfg
        from so101.policy.actor import ChunkActor, ResidualActor, load_actor, save_actor

        spec = dict(model, width=32, height=32, hidden=24, layers=1)
        inputs = torch.zeros(1, 2, 2, 3, 32, 32, dtype=torch.uint8), torch.zeros(1, 3, 6)
        with TemporaryDirectory() as tmp, torch.no_grad():
            for version in (3, 4):
                actor = ResidualActor(ChunkActor(**spec), target_cfg, spec,
                                      standardize_features=version == 4).eval()
                if version == 4:
                    actor.head[0].fit(torch.rand(4, actor.head[1].in_features))
                actor.head[-1].weight.fill_(0.01)
                path = Path(tmp) / "actor.pt"
                save_actor(path, actor, "lift", spec, target_cfg)
                loaded, payload = load_actor(path, "cpu")
                self.assertEqual(payload["version"], version)
                torch.testing.assert_close(loaded(*inputs), actor(*inputs))
