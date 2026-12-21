"""Apply the checkout's settings to local TA wrappers, leaving the TA distribution standalone."""

import sys
from pathlib import Path

import numpy as np

from console.mt06_b.arm_limits import LIMITS

sys.path.insert(
    0,
    str(Path(__file__).resolve().parents[1] / "guidance/track1_robot_console/scripts"),
)
import lift_loop
import robot_console as ta

# The course console reads its constants from module globals. Apply once,
# before constructing any controllers. The scanner has a separate sweep loop.
settings = LIMITS.console
ta.CAMERA_MAX_AGE = settings.camera_age_s
ta.CAMERA_START_TIMEOUT = settings.camera_start_s
ta.TASK_RUN_SECONDS = settings.task_s
ta.RATE = lift_loop.RATE = settings.rate_hz
ta.HOME_TOLERANCE = np.array(settings.home_tolerance)
ta.RESET_TOLERANCE = np.array(settings.reset_tolerance)
ta.RESET_STEP = np.array(settings.reset_step)
ta.RESET_PROGRESS = settings.reset_progress
ta.RESET_STALL_READS = settings.reset_stall_reads
ta.RESET_GRIPPER_OPEN = settings.reset_jaw_pct
