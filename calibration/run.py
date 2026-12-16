"""Launch the practice viewer with the kinematics project's own environment."""

import os
import re
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
# Match only the known adjacent mesh overlaps in this URDF's neutral pose.
NEUTRAL = """WARNING: Robot has the following self collisions in neutral position:
  -base_link_2 collides with shoulder_link_2
  -shoulder_link_0 collides with upper_arm_link_1
  -upper_arm_link_0 collides with lower_arm_link_0
  -lower_arm_link_2 collides with wrist_link_1
  -wrist_link_0 collides with gripper_link_1
  -gripper_link_0 collides with moving_jaw_so101_v1_link_0
"""
INFO = re.compile(
    r"^(?:\[.*?\] \[svulkan2\] \[error\] Validation layer VK_LAYER_KHRONOS_validation is not available and skipped\."
    r"|vkCreateDevice layer callstack setup to:|   <(?:Application|Loader|Device)>|     \|\|"
    r'|       Using ".*" with driver: ".*libMoltenVK.dylib"|Vulkan semaphores using MTLEvent\.'
    r"|Descriptor sets binding resources using Metal3 argument buffers\."
    r"|(?:Created|Destroyed) VkDevice (?:to run )?on GPU .* with (?:the following )?\d+ Vulkan extensions enabled:"
    r"|(?:Created|Destroyed) VkDevice (?:to run )?on GPU .* with (?:the following )?\d+ Vulkan extensions enabled\."
    r"|\s+VK_(?:KHR|EXT)_\w+ v\d+)$"
)


def launch(module):
    env = os.environ.copy()
    env.pop("VIRTUAL_ENV", None)
    if sys.platform == "darwin":
        env["PYTHONWARNINGS"] = ",".join(
            filter(
                None,
                [
                    env.get("PYTHONWARNINGS"),
                    "ignore:Failed to find system libvulkan:UserWarning:sapien._vulkan_tricks",
                ],
            )
        )
    with subprocess.Popen(
        [
            "uv",
            "run",
            "--project",
            "experiments/lerobot_kinematics",
            "python",
            "-u",
            "-m",
            module,
        ],
        cwd=ROOT,
        env=env,
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        text=True,
    ) as proc:
        pending = ""
        for line in proc.stdout:
            if sys.platform == "darwin" and INFO.fullmatch(line.rstrip()):
                continue
            pending += line
            if pending == NEUTRAL:
                pending = ""
            elif not NEUTRAL.startswith(pending):
                print(pending, end="", flush=True)
                pending = ""
        print(pending, end="")
        return proc.wait()


if __name__ == "__main__":
    sys.exit(launch("calibration.simulate"))
