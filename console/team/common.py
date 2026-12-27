"""Station and task selection for geometric policies in the TA console."""
import os
from pathlib import Path

from console.mt06_b.calibrate import Alignment

PROMPTS = {
    "lift the cube": "lift",
    "lift up the red cube": "lift",
    "stack the red cube on the green cube": "stack",
    "sort the cubes by color": "sort",
    "swap the stacked cubes so the red cube is on top": "swap",
}


def task_for(prompt, mode):
    task = "pile" if prompt.startswith("stack the cubes from bottom to top: ") else PROMPTS[prompt]
    if mode != ("dual_arm" if task == "sort" else "single_arm"):
        raise ValueError(f"{task} does not match {mode}")
    return task


class DegreePolicy:
    def enable_normalized(self):
        raise ValueError("Select degree units in the console for this policy.")


def ta_profile(task, path=None):
    path = path or os.getenv("SO101_ALIGNMENT")
    if not path:
        raise ValueError("Set SO101_ALIGNMENT to the exported TA calibration NPZ.")
    profile = Alignment(Path(path).expanduser())
    if profile.home or (not profile.station and profile.task != task):
        raise ValueError(f"Expected a TA station or {task} profile")
    if profile.front_pose is None or not profile.wrists:
        raise ValueError("Export the profile again with front pose and fitted wrists.")
    return profile
