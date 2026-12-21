"""Run the original course Lift readiness check with virtual followers only."""

import subprocess
import sys
import tempfile
from dataclasses import dataclass
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
REFERENCE = "5895142"
CONSOLE = Path("guidance/track1_robot_console")


@dataclass
class DummyPolicyConfig:
    policy_type: str


class DummyPolicy:
    """Probe the submission interface by echoing the virtual starting pose."""

    def __init__(self, config):
        if config.policy_type != "single_arm":
            raise ValueError("Expected single-arm Lift")

    def get_action(self, observation):
        if observation["prompt"] != "lift the cube":
            raise ValueError("Unexpected Lift prompt")
        for camera in ("front", "wrist"):
            frame = observation["images"][camera]
            if frame.shape != (480, 640, 3) or frame.dtype != np.uint8:
                raise ValueError(f"Unexpected {camera} frame")
        state = observation["state"]
        np.testing.assert_array_equal(state["arm"], state["right_arm"])
        np.testing.assert_allclose(state["right_arm"], [8.16, -89.46, 88.48, 71.62, 7.98, 22.41])
        print("Virtual Lift input verified", state["right_arm"], flush=True)
        return state["right_arm"].copy()


if __name__ == "__main__":
    # Use the original scripts even when the working tree has local console edits.
    with tempfile.TemporaryDirectory() as directory:
        scripts = Path(directory)
        files = subprocess.check_output(
            ["git", "ls-tree", "-r", "--name-only", REFERENCE, CONSOLE / "scripts"],
            cwd=ROOT, text=True,
        )
        for path in files.splitlines():
            if path.endswith(".py"):
                (scripts / Path(path).name).write_bytes(
                    subprocess.check_output(["git", "show", f"{REFERENCE}:{path}"], cwd=ROOT)
                )
        subprocess.run([
            sys.executable, scripts / "robot_console.py", Path(__file__).resolve(),
            "--simulate", "--headless", "--task", "lift", "--operation", "check",
            "--recordings", ROOT / CONSOLE / "data/eai",
        ], check=True)
