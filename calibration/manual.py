"""TA console degree-mode policy and shared simulation controller."""

import json
import os
import subprocess
import sys
import threading
import time
from dataclasses import dataclass
from pathlib import Path

import numpy as np
from lerobot.model.kinematics import RobotKinematics

HERE = Path(__file__).resolve().parent
URDF = (
    HERE.parent
    / "guidance/track1_details/track1_reference_scripts/assets/SO101/so101.urdf"
)
NAMES = ["shoulder_pan", "shoulder_lift", "elbow_flex", "wrist_flex", "wrist_roll"]
LOW = np.array([-109, -99, -96, -94, -156])
HIGH = np.array([109, 99, 96, 94, 162])


class Motion:
    def __init__(self, initial, simulation=None):
        self.simulation = simulation
        self.model = RobotKinematics(
            str(URDF), target_frame_name="gripper_frame_link", joint_names=NAMES
        )
        self.command = np.array(initial, dtype=float)
        self.goal = self.command.copy()
        self.offset = np.zeros(5)
        self.tape_root_z = None
        self.status = "Holding"
        self.last = time.monotonic()

    def select(self, position, offset, *, tape_root_z=None):
        goal = np.array(position, float)
        bias = np.array(offset, float)
        if (
            goal.shape != (5,)
            or bias.shape != (5,)
            or not np.isfinite([goal, bias]).all()
            or np.any(abs(bias) > 25)
        ):
            raise ValueError("Invalid joint values")
        target = goal - bias
        if self.simulation is None:
            checks = [("position", goal, LOW, HIGH), ("command", target, LOW, HIGH)]
        else:
            actual_bias, limits = self.simulation
            checks = [("sim", target + actual_bias, limits[:, 0], limits[:, 1])]
        for source, values, low, high in checks:
            outside = np.flatnonzero((values < low) | (values > high))
            if outside.size:
                i = outside[0]
                self.goal = self.command.copy()
                bound = low[i] if values[i] < low[i] else high[i]
                self.status = (
                    f"Blocked • {NAMES[i]} {source} exceeds {bound:.1f}° limit"
                )
                return
        self.goal, self.offset = target, bias
        self.tape_root_z = tape_root_z
        self.status = "Moving"

    def select_tape(self, line, point, offset, base_mm):
        base_mm = np.asarray(base_mm, dtype=float)
        if (
            line not in TAPE_LINES
            or point not in TAPE_LINES[line][1]
            or base_mm.shape != (3,)
            or not np.all(abs(base_mm) <= BASE_LIMIT_MM)
        ):
            raise ValueError("Invalid tape reference or base offset")
        root = ROOT_XYZ + base_mm / 1000
        goal = tape_pose(self.model, line, point, root)
        if goal is None:
            self.goal = self.command.copy()
            self.status = "Blocked • tape pose unreachable"
            return None
        self.select(goal, offset, tape_root_z=root[2])
        return goal.tolist()

    def step(self, measured, dt=None):
        now = time.monotonic()
        if dt is None:
            dt = min(now - self.last, 0.08)
        self.last = now
        delta = self.goal - self.command
        distance = np.max(abs(delta))
        if distance < 1e-7:
            if self.status == "Moving":
                self.status = "At target"
            return self.command.copy()
        if np.max(abs(measured - self.command)) > 8:
            self.status = "Waiting for arm"
            return self.command.copy()
        candidate = self.command + delta * min(1.0, 36 * dt / distance)
        bias = self.offset if self.simulation is None else self.simulation[0]
        pose = self.model.forward_kinematics(candidate + bias)
        if not np.isfinite(pose).all():
            self.status = "Blocked • invalid gripper pose"
            self.goal = self.command.copy()
            return self.command.copy()
        if self.simulation is None:
            # Only the tape buttons request a near-table move. Leave 1 mm
            # for small dips in the joint-space interpolation.
            if self.tape_root_z is not None:
                height_axis = FIXED_TIP
                minimum = TAPE_HEIGHT - 0.001
                datum = self.tape_root_z
            else:
                height_axis = TOOL_ORIGIN
                minimum = 0.045
                datum = 0.0
            height = pose[2] @ height_axis + datum
            if height < minimum:
                current = self.model.forward_kinematics(self.command + bias)
                if height <= current[2] @ height_axis + datum:
                    self.status = (
                        f"Blocked • gripper {height * 1000:.1f} mm"
                        f" < {minimum * 1000:.0f} mm threshold"
                    )
                    self.goal = self.command.copy()
                    return self.command.copy()
        self.command = candidate
        self.status = "At target" if distance <= 36 * dt else "Moving"
        return self.command.copy()


class Panel:
    def __init__(self, initial, mode, simulation=None):
        self.motion = Motion(initial, simulation)

        self.proc = subprocess.Popen(
            [sys.executable, str(HERE / "panel.py")],
            env=dict(
                os.environ,
                CAL_MODE=mode,
                CAL_HEIGHT=str(round(TAPE_HEIGHT * 1000)),
                CAL_TABLE=json.dumps(
                    {line: list(points) for line, (_, points) in TAPE_LINES.items()}
                ),
                CAL_BASE_LIMIT=str(BASE_LIMIT_MM),
                CAL_START=json.dumps(list(map(float, initial))),
            ),
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            text=True,
            bufsize=1,
        )
        import queue

        self.events = queue.SimpleQueue()
        threading.Thread(
            target=self.read, args=(self.proc.stdout, self.events), daemon=True
        ).start()
        self.sent = 0

    @staticmethod
    def read(stream, events):
        for line in stream:
            events.put(json.loads(line))

    def step(self, measured, dt=None):
        if self.proc.poll() is not None:
            raise RuntimeError("Calibration window closed")
        while not self.events.empty():
            msg = self.events.get()
            if msg is None:
                self.motion.command = measured.copy()
                self.motion.goal = measured.copy()
                self.motion.status = "Holding"
            elif isinstance(msg, dict):
                goal = self.motion.select_tape(
                    msg["tape"], msg["point"], msg["offset"], msg["base_mm"]
                )
                reply = {"request": msg["request"], "goal": goal}
                self.proc.stdin.write(json.dumps(reply) + "\n")
                self.proc.stdin.flush()
            else:
                self.motion.select(*msg)
        result = self.motion.step(measured, dt)
        if time.monotonic() - self.sent > 0.1:
            self.sent = time.monotonic()
            self.proc.stdin.write(
                json.dumps([self.motion.status, list(map(float, measured))]) + "\n"
            )
            self.proc.stdin.flush()
        return result

    def close(self):
        if self.proc.stdin and not self.proc.stdin.closed:
            self.proc.stdin.close()


@dataclass
class DummyPolicyConfig:
    policy_type: str = "single_arm"


class DummyPolicy:
    panel = None

    def __init__(self, config):
        if config.policy_type != "single_arm":
            raise ValueError("Select Lift or Stack for the right arm")

    def enable_normalized(self):
        raise ValueError("Uncheck Normalized for calibration")

    def reset(self):
        if self.panel:
            self.panel.close()
        self.panel = None

    def get_action(self, observation):
        q = np.array(observation["state"]["right_arm"], float)
        if self.panel is None:
            self.panel = Panel(q[:5], "real")
            self.jaw = q[5]
        return np.r_[self.panel.step(q[:5]), self.jaw]

    def __del__(self):
        self.reset()


# Nominal tape centerlines and right-arm root in the ta_refined table frame.
ROOT_XYZ = np.array([0.0103362, 0.117752, 0.00196672])
TAPE_HEIGHT = 0.010
BASE_LIMIT_MM = 50
# The fixed inner face is the gripper frame's YZ plane. Project it down
# to the height of the jaw's lowest ridge for the tape sightline.
INNER_FACE_TIP = np.array([0.0, 0.0, 0.006298, 1.0])
FIXED_TIP = np.array([0.00185, 0.000436, 0.006298, 1.0])
TOOL_ORIGIN = np.array([0.0, 0.0, 0.0, 1.0])
FRONT_LINE = "Front line (X)"
MIDDLE_LINE = "Middle line (Y)"
TAPE_LINES = {
    FRONT_LINE: (
        [[-1, 0, 0], [0, 1, 0], [0, 0, -1]],
        {"Right": (0.159, 0.081), "Center": (0.159, 0.121), "Left": (0.159, 0.161)},
    ),
    MIDDLE_LINE: (
        [[0, -1, 0], [-1, 0, 0], [0, 0, -1]],
        {"Near": (0.180, 0.213), "Center": (0.205, 0.213), "Far": (0.230, 0.213)},
    ),
}


def tape_pose(model, line, point, root):
    """Align the fixed jaw's inside face with the tape."""
    rotation, points = TAPE_LINES[line]
    x, y = points[point]
    target = np.eye(4)
    target[:3, :3] = rotation
    tip_position = np.array([x, y, TAPE_HEIGHT]) - root
    target[:3, 3] = tip_position - target[:3, :3] @ INNER_FACE_TIP[:3]
    try:
        q = model.inverse_kinematics(
            np.array([-30.0, 0, 15, 70, 30]),
            target,
            orientation_weight=0.1,
            max_iters=80,
        )
        frame = model.forward_kinematics(q)
    except RuntimeError:
        return None
    if np.all(q >= LOW) and np.all(q <= HIGH) and np.allclose(frame, target, atol=0.0001):
        return q
    return None
