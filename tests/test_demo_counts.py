import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

from so101.data.recording import label_episode, saved_successes


class DemoCountTest(unittest.TestCase):
    def test_limit_is_inclusive_and_specific_to_lift(self):
        for task, steps, physics, expected in (
                ("lift", 700, "success", "success"), ("lift", 701, "success", "failed"),
                ("lift", 701, "timeout", "failed"), ("stack", 701, "success", "success")):
            meta = {"task": task, "steps": steps}
            label_episode(meta, physics)
            self.assertEqual(meta["outcome"], expected)
            self.assertEqual(meta.get("physics_outcome", meta["outcome"]), physics)

    def test_quota_excludes_partial_failed_aborted_and_legacy_over_limit(self):
        with TemporaryDirectory() as temp:
            root = Path(temp)
            for name, steps, outcome in (("lift-1", 700, "success"), ("lift-2", 701, "success"),
                                         ("lift-3", 701, "failed"), ("lift-4", 15, "aborted"),
                                         ("lift-5.partial", 51, "success")):
                directory = root / name
                directory.mkdir()
                (directory / "episode.json").write_text(json.dumps(dict(task="lift", steps=steps, outcome=outcome)))
            self.assertEqual(saved_successes(root, "lift"), 1)
