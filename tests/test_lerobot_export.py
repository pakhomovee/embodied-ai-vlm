from importlib.util import find_spec
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch


@unittest.skipUnless(find_spec("duckdb"), "install the lerobot-data extra")
class ExportTest(unittest.TestCase):
    def test_skipped_trial_and_console_task_table(self):
        import duckdb
        from so101.data.lerobot_export import export_sim, load_episodes, write_parquet
        from so101.actuator.targets import JOINTS
        from so101.policy.observation import PROMPTS

        with TemporaryDirectory() as temporary, duckdb.connect() as db:
            root = Path(temporary)
            reference, out = root / "reference", root / "export"
            names = [name + ".pos" for name in JOINTS]
            info = {"features": {"action": {"names": names, "dtype": "float32"}}, "fps": 30}
            write_parquet(db, reference / "meta/tasks.parquet",
                          [{"task_index": 0, "__index_level_0__": "lift up the red cube"}],
                          {"task_index": "BIGINT", "__index_level_0__": "VARCHAR"},
                          {"pandas": '{"index_columns":["__index_level_0__"]}'})
            (reference / "meta/info.json").write_text(json.dumps(info))
            write_parquet(db, reference / "data/a/b.parquet", [{"index": 0}], {"index": "BIGINT"})
            for steps, outcome in [(0, "aborted"), (1, "success")]:
                folder = root / f"lift-{steps}"
                folder.mkdir()
                meta = {"task": "lift", "prompt": PROMPTS["lift"], "steps": steps, "frames": steps + 1,
                        "outcome": outcome, "joint_order": JOINTS, "config": {"control_hz": 30}}
                (folder / "episode.json").write_text(json.dumps(meta))
                row = {"frame": 0, "state": {"right_arm": [0]*6}, "applied_action": [1]*6}
                (folder / "steps.jsonl").write_text(json.dumps(row) if steps else "")
            with patch("builtins.print") as log:
                stats = export_sim(db, root, reference, out, root / "cache", "lift", 1)
            self.assertEqual(stats["episodes"], 1)
            self.assertIn("skipped 1", str(log.call_args_list))
            self.assertEqual(db.read_parquet(str(out / "meta/tasks.parquet")).fetchone(), (0, PROMPTS["lift"]))
            self.assertEqual(db.read_parquet(str(out / "meta/episodes/chunk-000/file-000.parquet"))
                             .project("tasks").fetchone(), ([PROMPTS["lift"]],))
            (root / "lift-0/episode.json").write_text(json.dumps({**meta, "steps": 0, "frames": 1}))
            with self.assertRaisesRegex(ValueError, "empty episode"):
                load_episodes(root, "lift", names, [], 30)

    @unittest.skipUnless(find_spec("torch"), "install the training extra")
    def test_prepared_v3_reuses_videos_and_keeps_rejected_seeds(self):
        import duckdb
        import numpy as np
        from so101.actuator.targets import JOINTS, JointTargets
        from so101.config import compose_run
        from so101.data.alignment import prepare_split
        from so101.data.demonstrations import manifest, split_demos
        from so101.data.lerobot_demos import load_sim_demos
        from so101.data.lerobot_export import Episode, measure, publish_episodes, write_parquet
        from so101.policy.observation import PROMPTS, VIEWS

        with TemporaryDirectory() as temporary, duckdb.connect() as db:
            root = Path(temporary)
            reference, out = root / "reference", root / "out"
            targets = JointTargets(**compose_run("training").targets)
            names = [name + ".pos" for name in JOINTS]
            cameras = [f"observation.images.{role}" for role in VIEWS]
            features = {key: {"dtype": "video", "info": {}} for key in cameras}
            features["action"] = {"names": names, "dtype": "float32"}
            write_parquet(db, reference / "meta/tasks.parquet", [{"task_index": 0}], {"task_index": "BIGINT"})
            write_parquet(db, reference / "data/a/b.parquet", [{"index": 0}], {"index": "BIGINT"})
            (reference / "meta/info.json").write_text(json.dumps(
                dict(features=features, fps=30, codebase_version="v3.0")))
            meta = dict(task="lift", source="bc_replay", reset={"seed": 1}, format_version=2, steps=1,
                        config={"control_hz": 30}, phases=["lift"], original_steps=2, source_digest="a",
                        outcome="success", prompt=PROMPTS["lift"], criterion="height", first_pickup_tick=None)
            state = np.ones(6, np.float32)
            action = targets.demonstration(state, state)
            row = {"frame": 0, "state": {"right_arm": state.tolist()}, "applied_action": action.tolist()}
            episode = Episode(Path("lift-1"), meta, [row], "b")
            stats = {(0, key): measure(np.zeros((1, 2, 2, 3)), image=True) for key in cameras}
            excluded = [dict(original_episode="lift-2", metadata_and_rows_sha256="c",
                             recording=dict(meta, reset={"seed": 2}, source="leader"))]
            publish_episodes(db, reference, out, "lift", [episode], stats, excluded=excluded)
            demos = load_sim_demos(out, "lift", targets)
            train, val = split_demos(demos, .2, 42)
            self.assertEqual({d.seed for d in train + val}, {1, 2})
            entries = {item["episode"]: item for item in manifest(train, val)["episodes"]}
            with patch("so101.data.alignment.replay_demo", side_effect=AssertionError):
                kept, = prepare_split(demos, entries, targets, None, (32, 32), root)
            self.assertEqual(entries["lift-2"]["excluded_reason"], "replay_failed")
            self.assertEqual(entries["lift-1"]["used_steps"], 1)
            self.assertEqual(set(kept.videos), set(VIEWS))
            np.testing.assert_array_equal(kept.actions[0], action)
