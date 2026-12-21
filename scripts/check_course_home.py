"""Verify the shelf view, camera pair or read-only Track 1 Lift inputs on this Mac."""

import argparse
import json
import sys
import time
from contextlib import ExitStack
from pathlib import Path

import cv2 as cv
import numpy as np

from scripts import align_iphone as phone
from scripts.check_home_lift import DEVICE, LENS, front_map, rectify
from scripts.home_console import ta
from scripts.measure_follower import START_MARGIN_TICKS
from scripts.phone_reseat import ShelfTape
from scripts.phone_reseat import matches_tape as matches_tape
from scripts.phone_reseat import tape_offsets as tape_offsets

ROOT = Path(__file__).resolve().parents[1]
POLICY = ROOT / "scripts/mt01_course_policy.py"

JOINTS = ta.JOINTS
Controller = ta.Controller


def check_phone(top, timeout=18):
    reg = ShelfTape()
    deadline = time.monotonic() + timeout
    last = -1
    since = None
    offsets = {}
    while time.monotonic() < deadline:
        sample = top.latest
        if not sample or sample[0] <= last or time.monotonic() - sample[0] > 0.16:
            time.sleep(0.01)
            continue
        stamp, frame = sample
        if stamp - last > 0.25:
            since = None
            reg = ShelfTape(reg.calibration)
        last = stamp
        reg.update(frame, stamp)
        if not reg.valid:
            since = None
            continue
        offsets = reg.offsets
        if since is None:
            since = stamp
        elif stamp - since >= 0.5:
            print("Top camera profile", reg.calibration["profile"])
            print(
                "Stable tape center errors in mm",
                {key: round(pair[0], 1) for key, pair in offsets.items()},
                flush=True,
            )
            return reg
    if not reg.valid:
        raise RuntimeError(reg.reason)
    raise RuntimeError(f"Tape alignment unverified. Median and 90th percentile errors in mm: {offsets}")


class Cameras:
    """Acquire one fresh pair per request. Controller.images handles conversion to RGB."""

    def __init__(self, top, wrist, reg, grid):
        self.top, self.wrist, self.reg, self.grid = top, wrist, reg, grid
        self.lens = json.loads(LENS.read_text())
        self.last = (-1, -1)
        self.front_source = None

    def pair(self, timeout=2):
        deadline = time.monotonic() + timeout
        while time.monotonic() < deadline:
            a, b = self.top.latest, self.wrist.latest
            if (
                not a
                or not b
                or a[0] <= self.last[0]
                or b[0] <= self.last[1]
                or abs(a[0] - b[0]) > 0.06
                or time.monotonic() - min(a[0], b[0]) > 0.16
            ):
                time.sleep(0.005)
                continue
            self.reg.update(a[1], a[0])
            if not self.reg.valid:
                raise RuntimeError("iPhone lost the fixed tape alignment")
            self.last = (a[0], b[0])
            self.front_source = a[1]
            return {
                "front": (a[0], self.reg.warp(a[1], self.grid)),
                "wrist": (b[0], rectify(b[1], self.lens)),
            }
        raise RuntimeError("No fresh, synchronized iPhone and USB wrist frames")


def check_cube(reg, front_source, wrist, middle):
    """Use table coordinates and the rectified left wrist view at the current pose."""
    board = reg.warp(front_source, middle)
    target = phone.cube_check(board, "red", phone.CUBES["Lift"]["red"])
    b, g, r = cv.split(wrist.astype(np.int16))
    red = (r - np.maximum(g, b) > np.maximum(35, r * 0.34)).astype(np.uint8)
    stats = cv.connectedComponentsWithStats(red)[2][1:]
    visible = any(area >= 900 and min(x, y, 640 - x - w, 480 - y - h) >= 4 for x, y, w, h, area in stats)
    return target, visible


def check_pair(cameras):
    """Report transport and red visibility separately. Color is never a policy input label."""
    middle = phone.plane_map(14.5, cameras.reg.calibration)
    skews = []
    aligned = wrist_red = 0
    for i in range(5):
        pair = cameras.pair(timeout=10 if i == 0 else 2)
        skews.append(abs(pair["front"][0] - pair["wrist"][0]))
        target, visible = check_cube(cameras.reg, cameras.front_source, pair["wrist"][1], middle)
        aligned += int(target.ok)
        wrist_red += int(visible)
    print(f"Five fresh camera pairs. Maximum receipt time difference {max(skews) * 1000:.1f} ms.")
    print(f"Red on Lift target {aligned}/5. Visible red region in wrist view {wrist_red}/5.")
    if not aligned:
        print("Overhead guide:", target.note, target.detail)
    return aligned, wrist_red


def report_positions(after, goals, calibration):
    """Keep inactive or out-of-range register contents separate from policy targets."""
    low, high = np.array([(calibration[j].range_min, calibration[j].range_max) for j in JOINTS]).T
    print("Joint order:", ", ".join(JOINTS))
    print("Measured ticks:", after.tolist())
    print("Goal registers in ticks:", goals.tolist())
    margins = np.minimum(after - low, high - after)
    if margins.min() < 0:
        raise RuntimeError(f"{JOINTS[margins.argmin()]} outside its calibrated range")
    print("Distance to nearest calibrated limit in ticks:", margins.tolist())
    if not goals.any():
        print("All goal registers read zero with torque off. No hold target verified.")
    outside = (goals < low) | (goals > high)
    if outside.any():
        print("Goals outside calibration:", ", ".join(j for i, j in enumerate(JOINTS) if outside[i]))
    elbow = JOINTS.index("elbow_flex")
    if not outside[elbow]:
        gap = int(goals[elbow] - after[elbow])
        print(f"Elbow register minus position: {gap:+d} ticks ({gap * 360 / 4095:+.2f} degrees).")
    if np.any(goals != after):
        print("Stored targets differ. Do not enable torque using those goals.")
    return margins


class LiftCheck(Controller):
    """Use the course check unchanged except for camera acquisition and joint diagnostics."""

    def __init__(self, cameras, port):
        super().__init__({"right_arm": (port, "home_right")}, {}, submission=POLICY, normalized=False)
        self.cameras = cameras

    def camera_samples(self, task):
        return self.cameras.pair()

    def execute(self, operation, name):
        if (operation, name) != ("check", "lift"):
            raise ValueError("This launcher only checks Lift inputs")
        try:
            super().execute(operation, name)
        except RuntimeError as exc:
            # The stock console suggests a powered Reset on a pose mismatch.
            if str(exc).startswith("Starting pose mismatch."):
                raise RuntimeError(str(exc).removesuffix(" Use Reset.")) from exc
            raise
        values = self.action_values["right_arm"]
        print("Proposed target only:", values.limited.tolist())
        print(
            "Proposed changes in degrees and jaw percentage points:",
            (values.limited - self.measured).round(2),
        )
        return "Lift input check passed. No commands sent. Motor startup remains unverified."

    def read_state(self, robots):
        bus = robots["right_arm"].bus

        def read(field):
            result = bus.sync_read(field, normalize=False)
            if set(result) != set(JOINTS):
                raise RuntimeError(f"Incomplete {field} readings")
            return np.array([result[j] for j in JOINTS], dtype=int)

        if read("Torque_Enable").any():
            raise RuntimeError("Expected torque off on every joint")
        before = read("Present_Position")
        goals = read("Goal_Position")
        state = super().read_state(robots)
        after = read("Present_Position")
        if read("Torque_Enable").any() or np.max(abs(after - before)) > 4:
            raise RuntimeError("Arm did not remain stationary with torque off")
        print("All six joints reported torque off before and after the readings.")
        margins = report_positions(after, goals, bus.calibration)
        if margins.min() <= START_MARGIN_TICKS:
            raise RuntimeError(
                f"{JOINTS[margins.argmin()]} is {margins.min()} ticks from a limit. Keep motor power off."
            )
        self.measured = state["right_arm"].copy()
        print("Measured degrees and jaw percent:", self.measured.round(2))
        from robot_console import RESET_TOLERANCE, TASKS

        error = self.measured - TASKS["lift"].homes["right_arm"]
        print("Error from Lift home:", error.round(2))
        print(f"Strict reset tolerance: {np.count_nonzero(abs(error) <= RESET_TOLERANCE)}/6")
        return state


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--cameras", action="store_true", help="Also check the USB wrist feed, no serial")
    mode.add_argument("--port", help="Run the course Lift check with the home_right follower, reads only")
    args = parser.parse_args()
    cv.setNumThreads(2)
    with ExitStack() as stack:
        top = phone.IPhone("iPhone Camera")
        stack.callback(top.close)
        reg = check_phone(top)
        if not args.cameras and not args.port:
            return
        from so101.config import compose_run

        if phone.cameras().count(DEVICE) != 1:
            raise RuntimeError(f"Expected one wrist camera named {DEVICE}")
        wrist = phone.LocalVideo(DEVICE, 640, 480, "uyvy422")
        stack.callback(wrist.close)
        cameras = Cameras(top, wrist, reg, front_map(compose_run("lift_env").setup))
        visible = check_pair(cameras)
        if args.port:
            if visible != (5, 5):
                raise RuntimeError("Need red on the Lift target and visible at the wrist in all five pairs")
            print(LiftCheck(cameras, args.port).execute("check", "lift"))


if __name__ == "__main__":
    try:
        main()
    except (OSError, ValueError, RuntimeError) as error:
        sys.exit(f"Check stopped. {error}")
