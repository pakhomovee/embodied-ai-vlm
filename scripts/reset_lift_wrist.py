"""Use the course reset loop on the single outlying wrist hinge. One local press."""

import json
import struct
import time

import cv2 as cv
import numpy as np

from scripts.check_course_home import Controller
from scripts.hold_home_pose import HoldPanel, check_start, preflight
from scripts.home_motor_check import (
    BENCH,
    LIMIT,
    PORT,
    Move,
    check_feedback,
    read,
    reading,
    release,
    require,
)
from scripts.lift_episode import check_workspace, normalized
from scripts.measure_follower import SNAPSHOT, positions, verify
from scripts.try_home_lift import IDS, goal_bytes

START = np.array([2059, 1125, 2868, 2657, 2092, 2361])
PROFILE = json.loads((SNAPSHOT.parent / "installed-home-right.json").read_text())
MAX_GOAL = 2740
CAP = struct.pack("<H", LIMIT)


def validate(q):
    a = normalized(PROFILE, q)
    print("Measured degrees and jaw percent", a.round(2))
    require(np.max(abs(q - START)) <= BENCH.hold_ticks, "Different resting pose. No automatic adjustment.")
    require(
        PROFILE["wrist_flex"]["range_min"] + PROFILE["wrist_flex"]["range_max"] == 4078,
        "Unexpected wrist calibration",
    )
    for w in range(int(q[3]), MAX_GOAL + 1, 4):
        test = q.copy()
        test[3] = w
        check_workspace(normalized(PROFILE, test))
    test[3] = MAX_GOAL
    check_start(test)


class WristPanel(HoldPanel):
    title = "SO-101   /   Supervised wrist reset"
    heading = "SO-101   /   WRIST BEND ONLY"
    detail = "Tips nod down up to 8 degrees. Stay clear."
    button = "HOLD TO RESET WRIST"
    running = "RESETTING WRIST"


class WristReset(Controller):
    def __init__(self, pk, port, held, clock=time.monotonic):
        super().__init__({}, {})
        self.pk, self.port, self.held, self.clock = pk, port, held, clock
        self.samples = []

    def guard(self):
        require(self.held(), "Released")
        now = self.clock()
        require(now - self.last < BENCH.gap_s and now - self.start < BENCH.wrist_timeout_s, "Wrist reset timed out")
        self.last = now

    def write(self, addr, payload):
        require(
            (addr == 42 and payload == goal_bytes(self.goal) and self.q[3] <= self.goal <= MAX_GOAL)
            or (addr == 48 and payload == CAP)
            or (addr == 40 and payload == b"\x01" and self.goal == self.q[3]),
            "Unapproved wrist command",
        )
        self.guard()
        status, error = self.pk.writeTxRx(self.port, 4, addr, len(payload), list(payload))
        require(not status and not error, "Wrist command not acknowledged")

    def read_state(self, robots):
        self.guard()
        cfg = read(self.pk, self.port, 4, 40, 10)
        require(cfg[0] == 1 and cfg[2:] == goal_bytes(self.goal) + CAP, "Wrist settings changed")
        measured = []
        for i in IDS:
            if i != 4:
                require(reading(self.pk, self.port, i, 40) == 0, "Unexpected torque on another joint")
            measured.append(check_feedback(self.pk, self.port, i))
            if i != 4:
                require(abs(measured[-1] - self.q[i - 1]) <= BENCH.hold_ticks, "Support shifted")
        self.actual = measured[3]
        self.samples.append([self.goal, *measured])
        require(
            self.q[3] - BENCH.wrist_reverse_ticks <= self.actual <= MAX_GOAL + BENCH.wrist_reverse_ticks and -BENCH.wrist_reverse_ticks <= self.goal - self.actual <= BENCH.wrist_lag_ticks,
            "Unexpected wrist motion or lag",
        )
        a = normalized(PROFILE, measured)
        check_workspace(a)
        return {"right_arm": a}

    def send_action(self, action):
        require(set(action) == {"wrist_flex.pos"}, "Wrist bend only")
        requested = round(2039 + float(action["wrist_flex.pos"]) * 4095 / 360)
        new = min(requested, MAX_GOAL)
        require(self.actual <= new <= self.actual + 18, "Unexpected wrist reset step")
        if new > self.goal:
            self.goal = new
            self.write(42, goal_bytes(new))

    def reset_once(self, q):
        validate(q)
        self.q = q.copy()
        self.goal = int(q[3])
        self.start = self.last = self.clock()
        self.guard()
        require(reading(self.pk, self.port, 4, 40) == 0, "Wrist torque already on")
        try:
            self.write(48, CAP)
            require(reading(self.pk, self.port, 4, 48, 2) == LIMIT, "Wrist cap mismatch")
            require(
                reading(self.pk, self.port, 4, 40) == 0
                and abs(check_feedback(self.pk, self.port, 4) - self.goal) <= BENCH.drift_ticks,
                "Drift before hold",
            )
            self.write(42, goal_bytes(self.goal))
            cfg = read(self.pk, self.port, 4, 40, 10)
            require(cfg[0] in (0, 1) and cfg[2:] == goal_bytes(self.goal) + CAP, "Hold mismatch")
            require(abs(check_feedback(self.pk, self.port, 4) - self.goal) <= BENCH.drift_ticks, "Wrist moved before reset")
            if not cfg[0]:
                self.write(40, b"\x01")
            for _ in range(5):
                self.read_state(None)
                require(abs(self.actual - self.goal) <= 3, "Wrist moved during hold")
            # The stock reset loop stops within 3 degrees. Aim just inside the
            # Lift interval and independently cap every requested endpoint.
            self.move_to_reset_targets(
                {"right_arm": self}, {"right_arm": np.array([64.0])}, slice(3, 4), "resetting wrist bend"
            )
            self.read_state(None)
        finally:
            release(self.pk, self.port, Move.WRIST)


def main():
    from scservo_sdk import PacketHandler, PortHandler

    pk, port = PacketHandler(0), PortHandler(PORT)
    try:
        require(port.setBaudRate(1_000_000), "USB port unavailable")
        q = preflight(pk, port, validate)
        panel = WristPanel()
        if not panel.wait():
            return
        now = preflight(pk, port, validate)
        require(np.max(abs(now - q)) <= BENCH.drift_ticks, "Arm shifted before start")
        reset = WristReset(pk, port, lambda: panel.show("running") and panel.pressed)
        try:
            reset.reset_once(now)
        finally:
            print("Wrist samples", len(reset.samples), "last goal and measurements", reset.samples[-1:])
        print("Wrist torque off. Checking settling.")
        cv.destroyAllWindows()
        after = []
        for _ in range(16):
            after.append(positions(pk, port))
            time.sleep(0.1)
        verify(pk, port, json.loads(SNAPSHOT.read_text())["registers"])
        print("Final ticks", after[-1], "degrees and jaw percent", normalized(PROFILE, after[-1]).round(2))
        require(np.max(abs(np.array(after) - reset.samples[-1][1:])) <= BENCH.hold_ticks, "Moved after release")
        check_start(np.array(after[-1]))
        print("Inside Lift range. All six torque flags off.")
    finally:
        if port.is_open:
            port.closePort()
        cv.destroyAllWindows()


if __name__ == "__main__":
    try:
        main()
    except Exception as exc:
        raise SystemExit(f"Switch motor power off. Check stopped. {exc}") from exc
