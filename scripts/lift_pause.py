"""Supervised end of a Lift attempt. The caller retains its torque-off finally block."""

import math
import struct
import time

import cv2 as cv
import numpy as np

from scripts.home_motor_check import BENCH, LIMIT, LIMITS, check_feedback, read, require
from scripts.lift_episode import check_workspace, command, normalized
from scripts.measure_follower import JOINTS

HOLD_SECONDS = LIMITS.lift.hold_s
CONFIRM_SECONDS = LIMITS.lift.confirm_s


class LiftPause:
    """Cancel remaining travel once, then supervise a fixed reference until shutdown."""

    def __init__(self, panel, profile, report, clock=time.monotonic, *, elbow_limit=LIMIT):
        self.panel = panel
        self.profile = profile
        self.report = report
        self.clock = clock
        self.elbow_limit = elbow_limit
        self.used = False

    def poll(self):
        key = cv.waitKey(3) & 255
        if key in (27, ord("q")) or cv.getWindowProperty(self.panel.window, cv.WND_PROP_VISIBLE) < 1:
            self.panel.emergency = True
        return key

    def draw(self, remaining, *, confirm=False):
        image = np.full((348, 640, 3), (37, 31, 25), np.uint8)
        if remaining:
            prompt = [
                f"Checking hold for {remaining} more second{'s' if remaining != 1 else ''}.",
                "Torque will NOT switch off on a timer.",
            ]
        else:
            prompt = [
                "Verify the mechanical support from here.",
                "If supported, press D to turn torque off."
                if confirm
                else "If already supported, press S to confirm.",
            ]
        lines = [
            "TARGET LIMIT  /  HOLDING, TORQUE ON"
            if "target_limit" in self.report
            else "HOLDING POSITION    /    TORQUE ON",
            "Stay clear. Never support the arm by hand.",
            "Keep the power cutoff within reach.",
            "Loss of torque can drop the arm or cube.",
            *prompt,
            "Esc, Q, close or a fault can cut torque now.",
        ]
        for i, line in enumerate(lines):
            cv.putText(
                image,
                line,
                (25, 42 + i * 46),
                cv.FONT_HERSHEY_DUPLEX,
                0.85 if i == 0 else 0.61,
                (87, 189, 249) if i in (0, 1, 5) else (245, 245, 245),
                2 if i == 0 else 1,
                cv.LINE_AA,
            )
        cv.imshow(self.panel.window, image)

    def feedback(self, pk, port, motor):
        return check_feedback(pk, port, motor, gripper_rechecks=self.report.get("gripper_rechecks"))

    def sample(self, pk, port, expected):
        measured = []
        for i, (name, goal) in enumerate(zip(JOINTS, expected, strict=True), 1):
            cfg = read(pk, port, i, 40, 10)
            require(
                cfg[0] == 1
                and cfg[2:] == command(goal) + struct.pack("<H", self.elbow_limit if i == 3 else LIMIT),
                f"Unexpected drive state at pause on ID {i}",
            )
            value = self.feedback(pk, port, i)
            joint = self.profile[name]
            require(joint["range_min"] < value < joint["range_max"], f"Pause outside range on ID {i}")
            measured.append(value)
        check_workspace(normalized(self.profile, measured))
        return np.asarray(measured)

    def __call__(self, pk, port, expected, max_lag, *, origin=None):
        require(not self.used, "Attempt already stopped")
        self.used = True
        if self.panel.emergency:
            return
        last = self.clock()
        frozen = self.sample(pk, port, expected)
        require(np.all(abs(frozen - expected) <= max_lag), "Tracking fault at release")
        if origin is not None:
            require(
                np.all(frozen >= np.minimum(origin, expected) - 4)
                and np.all(frozen <= np.maximum(origin, expected) + 4),
                "Unexpected motion at release",
            )
        # A stale policy goal can keep moving the arm after mouse-up. Replace it
        # only for verified, already-enabled drives. Never enable or retry here.
        packet = []
        for i, (old, value) in enumerate(zip(expected, frozen, strict=True), 1):
            if old != value:
                packet.extend([i, *command(value)])
        self.poll()
        if self.panel.emergency:
            return
        require(self.clock() - last < BENCH.pause_age_s, "Stale pose at release")
        if packet:
            require(pk.syncWriteTxOnly(port, 42, 6, packet, len(packet)) == 0, "Pause write failed")
        # Broadcast writes have no acknowledgement. Verify every goal, cap,
        # torque flag and position before showing HOLD. Never chase drift.
        self._monitor(pk, port, frozen, last)

    def stationary(self, pk, port, expected):
        """Monitor a verified startup hold without changing any goal register."""
        require(not self.used, "Attempt already stopped")
        self.used = True
        if self.panel.emergency:
            return False
        self._monitor(pk, port, expected, self.clock())
        return self.report["pause"]["exit"] == "operator confirmed support"

    def _monitor(self, pk, port, frozen, last):
        pause = self.report["pause"] = {"ticks": frozen.tolist(), "samples": 0}
        confirm_until = started = previous = None
        accepting = False
        while True:
            actual = self.sample(pk, port, frozen)
            now = self.clock()
            require(now - last < BENCH.gap_s, "Lost pause feedback")
            require(np.max(abs(actual - frozen)) <= BENCH.hold_ticks, "Drift while holding position")
            last = now
            # Start timing only after the fixed targets and actual pose agree.
            # Never sleep here. Fault and emergency handling stays live throughout.
            if started is None:
                started = now
            elapsed = now - started
            remaining = max(0, math.ceil(HOLD_SECONDS - elapsed))
            ready_now = remaining == 0 and previous != 0
            if remaining != previous or (confirm_until is not None and now >= confirm_until):
                confirm_until = None
                self.draw(remaining)
                previous = remaining
            if ready_now:
                pause["prompt_after_s"] = elapsed
            pause["samples"] += 1
            pause["monitored_s"] = elapsed
            key = self.poll()
            if self.panel.emergency:
                pause["exit"] = "emergency"
                return
            # Discard early confirmations, including input queued before the prompt appeared.
            if remaining:
                continue
            if not accepting:
                accepting = key in (-1, 255)
                continue
            if key == ord("s") and confirm_until is None:
                confirm_until = now + CONFIRM_SECONDS
                self.draw(0, confirm=True)
            elif key == ord("d") and confirm_until is not None and self.clock() < confirm_until:
                pause["exit"] = "operator confirmed support"
                return
