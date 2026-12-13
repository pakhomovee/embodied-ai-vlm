"""Lossless, frame-aligned local demonstrations and action replay."""
import json
from pathlib import Path
from tempfile import mkdtemp

import cv2
import numpy as np
from omegaconf import OmegaConf


LIFT_DEMO_STEP_LIMIT = 700


def label_episode(meta, physics_outcome):
    meta["outcome"] = physics_outcome
    if meta["task"] == "lift" and meta["steps"] > LIFT_DEMO_STEP_LIMIT and physics_outcome != "aborted":
        meta.update(outcome="failed", physics_outcome=physics_outcome,
                    failure_reason="step_limit", step_limit=LIFT_DEMO_STEP_LIMIT)


def saved_successes(root, task):
    total = 0
    for path in root.glob(f"{task}-*/episode.json"):
        if path.parent.name.endswith(".partial"):
            continue
        meta = json.loads(path.read_text())
        if meta["task"] == task and meta["outcome"] == "success":
            # Older Lift datasets may still carry a raw simulator success label.
            total += task != "lift" or meta["steps"] <= LIFT_DEMO_STEP_LIMIT
    return total


class EpisodeRecorder:
    def __init__(self, root, env, source, reset):
        root = Path(root)
        root.mkdir(parents=True, exist_ok=True)
        self.directory = Path(mkdtemp(prefix=f"{env.task}-{reset['seed']}-", suffix=".partial", dir=root))
        self.meta = {"format_version": 2, "task": env.task, "source": source, "reset": reset,
                     "joint_order": env.drives["right"].names,
                     "config": OmegaConf.to_container(env.config, resolve=True)}
        if len(env.arms) > 1:
            self.meta["arm_order"] = list(env.arms)
            self.meta["joint_order"] = [f"{side}.{name}" for side in env.arms for name in env.drives[side].names]
        self.rows = (self.directory / "steps.jsonl").open("w")
        self.index = 0

    def observation(self, obs):
        for role, rgb in obs["images"].items():
            folder = self.directory / role
            folder.mkdir(exist_ok=True)
            file = folder / f"{self.index:06}.png"
            if not cv2.imwrite(str(file), cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR), [cv2.IMWRITE_PNG_COMPRESSION, 1]):
                raise OSError(f"Could not write {file}")
        return {key: value.tolist() for key, value in obs["state"].items()}

    def transition(self, observation, reward, terminated, truncated, info):
        if info.get("first_pickup_tick") is not None and "first_pickup_tick" not in self.meta:
            self.meta["first_pickup_tick"] = info["first_pickup_tick"]
            self.meta["pickup_grasp_tick"] = info["grasp_start_tick"]
        row = {"frame": self.index, "state": self.observation(observation),
               "reward": reward, "terminated": terminated, "truncated": truncated, **info}
        self.rows.write(json.dumps(row, allow_nan=False) + "\n")
        self.index += 1

    def finish(self, observation, reason):
        self.rows.close()
        self.meta.update(frames=self.index + 1, steps=self.index, prompt=observation["prompt"],
                         final_state=self.observation(observation))
        label_episode(self.meta, reason)
        (self.directory / "episode.json").write_text(json.dumps(self.meta, indent=2, allow_nan=False))
        destination = self.directory.with_suffix("")
        self.directory.rename(destination)
        return destination

    def close(self):
        self.rows.close()


def sampled_poses(spawn):
    objects = spawn.get("objects", {"red": spawn})
    return {role: item["pose"] for role, item in objects.items()}


def replay(directory, env_factory):
    directory = Path(directory).resolve()
    meta = json.loads((directory / "episode.json").read_text())
    env = env_factory(OmegaConf.create(meta["config"]))
    try:
        if env.task != meta["task"]:
            raise ValueError(f"Expected {env.task} recording, got {meta['task']}")
        obs, reset = env.reset(seed=meta["reset"]["seed"])
        if sampled_poses(reset["spawn"]) != sampled_poses(meta["reset"]["spawn"]):
            raise ValueError("Reset pose differs from the recording")
        count = 0
        outcome = "aborted"
        with (directory / "steps.jsonl").open() as rows:
            for line in rows:
                row = json.loads(line)
                for side, state in obs["state"].items():
                    np.testing.assert_allclose(state, row["state"][side], atol=0.1, rtol=0)
                obs, reward, terminated, truncated, info = env.step(row["applied_action"])
                if (reward, terminated, truncated, info["reason"]) != (
                        row["reward"], row["terminated"], row["truncated"], row["reason"]):
                    raise ValueError(f"Outcome differs at frame {count}")
                poses = row.get("object_poses", {})
                actual = info.get("object_poses", {})
                if "cube_pose" in row:
                    poses, actual = {"red": row["cube_pose"]}, {"red": info["cube_pose"]}
                for role, recorded in poses.items():
                    pose, expected = np.array(actual[role]), np.array(recorded)
                    np.testing.assert_allclose(pose[:3], expected[:3], atol=1e-4, rtol=0)
                    if abs(pose[3:] @ expected[3:]) < 0.99999:
                        raise ValueError(f"Cube orientation differs at frame {count}")
                outcome = info["reason"] or "aborted"
                count += 1
        for side, state in obs["state"].items():
            np.testing.assert_allclose(state, meta["final_state"][side], atol=0.1, rtol=0)
        if count != meta["steps"] or outcome != meta.get("physics_outcome", meta["outcome"]):
            raise ValueError("Episode length or outcome differs")
        return {"steps": count, "outcome": meta["outcome"]}
    finally:
        env.close()
