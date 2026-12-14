from importlib.util import find_spec
import io
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import Mock, patch

import numpy as np

from scripts import download_dataset
from so101.actuator.targets import JointTargets
from so101.config import compose_run


@unittest.skipUnless(find_spec("duckdb"), "install the lerobot-data extra")
class RealProjectionTest(unittest.TestCase):
    def setUp(self):
        self.targets = JointTargets(**compose_run("training").targets)

    def test_sequential_projection_preserves_recorded_values_and_resets_history(self):
        from scripts.build_real_bc_release import project_episode

        # A recorded target above both the wrist bound and the first-step slew.
        state = np.array([0, 0, 0, 91, 0, 40], dtype=np.float32)
        states = np.tile(state, (8, 1))
        states[1:, 3] = 50  # Later measurements must not reset command history.
        original = np.tile(state, (8, 1))
        original[0, 3] = 99
        original[1:, 3] = 94
        recorded = original.copy()
        projected, audit = project_episode(states, original, self.targets, 5)
        np.testing.assert_array_equal(original, recorded)
        np.testing.assert_array_equal([r["recorded_action"] for r in audit], recorded)
        np.testing.assert_allclose(projected[:, 3], 94, atol=1e-4)
        self.assertTrue(audit[0]["label_rejected"] and audit[0]["slew_limited"])
        self.assertEqual([r["modified"] for r in audit], [True] + [False] * 7)
        self.assertEqual([r["history_modified"] for r in audit], [False] + [True] * 5 + [False] * 2)
        previous = state
        for action in projected:
            np.testing.assert_array_equal(self.targets.command(self.targets.label(action), previous), action)
            previous = action
        new, flags = project_episode(states[1:2], original[1:2], self.targets, 5)
        self.assertAlmostEqual(new[0, 3], 53, places=4)
        self.assertFalse(flags[0]["history_modified"])
        self.assertFalse(flags[0]["label_rejected"])

    def test_rejects_nonfinite_and_impossible_initial_state(self):
        from scripts.build_real_bc_release import project_episode

        state = np.zeros((1, 6), dtype=np.float32)
        with self.assertRaisesRegex(ValueError, "finite"):
            project_episode(state, state + np.nan, self.targets, 5)
        state[0, 3] = 105
        with self.assertRaisesRegex(ValueError, "Unrepresentable"):
            project_episode(state, state, self.targets, 5)

    def test_existing_release_is_immutable(self):
        from scripts.build_real_bc_release import build_release

        with TemporaryDirectory() as temp:
            root = Path(temp)
            output = root / "existing"
            output.mkdir()
            (output / "manifest.json").write_text("original")
            with self.assertRaises(FileExistsError):
                build_release(root / "source", output)
            self.assertEqual((output / "manifest.json").read_text(), "original")
            with self.assertRaises(ValueError):
                build_release(output, output / "nested")


class RealDownloadTest(unittest.TestCase):
    def test_prefix_selects_only_pinned_real_tasks_and_retains_sim_defaults(self):
        cfg = compose_run("download_dataset")
        with patch.dict("sys.modules", {"boto3": Mock()}), patch.object(
                download_dataset, "download_lerobot_release") as fetch, patch("builtins.print"):
            args = ["--prefix", cfg.real_bc_release.prefix]
            download_dataset.main(args)
            self.assertEqual(fetch.call_args.args[4], [("real", "lift"), ("real", "stack")])
            self.assertEqual(fetch.call_args.kwargs["checksums_sha256"], cfg.real_bc_release.checksums_sha256)
            download_dataset.main(args + ["--task", "stack"])
            self.assertEqual(fetch.call_args.args[4], [("real", "stack")])
            download_dataset.main([], default_domain="sim")
            self.assertEqual(fetch.call_args.args[4], [("sim", "lift"), ("sim", "stack")])
            self.assertEqual(fetch.call_args.kwargs["checksums_sha256"], cfg.bc_release.checksums_sha256)
            download_dataset.main([])
            self.assertEqual(len(fetch.call_args.args[4]), 6)
            with patch("sys.stderr", io.StringIO()):
                for extra in (["--domain", "sim"], ["--task", "sort"]):
                    with self.assertRaises(SystemExit):
                        download_dataset.main(args + extra)
            self.assertEqual(fetch.call_count, 4)
