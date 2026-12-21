"""One local, operator-held elbow response measurement at the supported 18:46 pose.

No policy, reset, effort changes, automatic return or retry. This measures the
response to the maximum lead allowed by LiftControl, separately from Lift.
"""

import json
import time
from tempfile import NamedTemporaryFile

import cv2 as cv
import numpy as np

from scripts.check_home_lift import estimated_angle_difference
from scripts.hold_home_pose import HoldPanel, check_start, hold, preflight
from scripts.home_motor_check import (
    BENCH,
    DRIVE,
    LIMIT,
    PORT,
    SPEED,
    feedback_position,
    read,
    require,
    validate_feedback,
)
from scripts.lift_episode import MAX_LEAD, LiftControl, check_workspace, command
from scripts.lift_home import PROFILE, normalized, validate
from scripts.lift_pause import LiftPause
from scripts.lift_reset_path import heights
from scripts.measure_follower import SNAPSHOT, positions, verify
from scripts.test_live_lift import elbow_sample, telemetry

# Verified stationary hold and release, runs/console-v2/supported-hold-184606.txt
REST = np.array([2216, 1194, 2783, 2802, 2137, 2380])


class TrackingPanel(HoldPanel):
    title = "SO-101   /   Supported elbow response"
    heading = "ELBOW ONLY   /   8 TICKS   /   LIMIT 100"
    detail = "Up to 0.71 degrees up. Hold until countdown."
    warning = "Stay clear. Have the physical cutoff ready."
    button = "HOLD FOR ONE TEST"
    running = "CHECKING ELBOW"
    footer = "Early release, Esc or faults can cut torque now."


class TrackingPause(LiftPause):
    """Debounce only the observed gripper readings after the fixed hold is verified."""

    dip = None

    def feedback(self, pk, port, motor):
        if motor != 6 or not self.used or not self.report.get("pause", {}).get("samples"):
            return super().feedback(pk, port, motor)
        block = read(pk, port, motor, 55, 16)
        now = self.clock()
        if self.dip is not None:
            self.dip["elapsed_s"] = now - self.dip["start_s"]
            require(self.dip["elapsed_s"] < BENCH.dip_s, f"Gripper voltage failed to recover within {BENCH.dip_s:g} s")
        if not BENCH.dip_dv <= block[7] < DRIVE.voltage_dv[0]:
            q = validate_feedback(block, motor)
            if self.dip is not None:
                self.dip["recovery_V"] = block[7] / 10
                self.dip = None
            return q
        q = feedback_position(block, motor)
        require(not block[11] and not any(block[3:5]), "Gripper moving during voltage dip")
        if self.dip is None:
            self.dip = {"start_s": now, "elapsed_s": 0.0, "min_V": block[7] / 10, "samples": 0}
            self.report.setdefault("gripper_dips", []).append(self.dip)
        self.dip["samples"] += 1
        self.dip["min_V"] = min(self.dip["min_V"], block[7] / 10)
        return q

    def sample(self, pk, port, expected):
        actual = super().sample(pk, port, expected)
        if self.dip is not None:
            require(np.array_equal(actual, expected), "Motion during gripper voltage dip")
        return actual


def plan(q):
    check_start(q)
    require((MAX_LEAD, LIMIT, SPEED) == (8, 100, 50), "Bench settings changed")
    require(np.max(abs(q - REST)) <= BENCH.drift_ticks, "Different pose from the verified stationary hold")
    path = [normalized(PROFILE, q - [0, 0, k, 0, 0, 0]) for k in range(MAX_LEAD + 1)]
    for state in path:
        check_workspace(state)
    fit = json.loads((SNAPSHOT.parent / "anchored/fit.json").read_text())
    for bias in (np.zeros(6), estimated_angle_difference(PROFILE, q, fit)):
        z = np.array([heights(state + bias) for state in path])
        require(
            np.all(z > 0) and np.all(np.diff(z, axis=0) > 0) and np.all(z[-1] - z[0] < BENCH.elbow_rise_mm),
            "Unexpected fingertip path",
        )
    return q - [0, 0, MAX_LEAD, 0, 0, 0]


def attempt(pk, port, q, panel, log, clock=time.monotonic):
    goal = plan(q)
    log.update(start=q.tolist(), target=goal.tolist(), samples=[], startup=[])
    monitor = LiftControl(None, PROFILE, q, goal)
    pause = TrackingPause(panel, PROFILE, log, clock)

    def held():
        return panel.show("running") and panel.pressed

    def measure():
        last = clock()
        rest = pause.sample(pk, port, q)
        require(np.array_equal(rest, q), "Hold moved before elbow test")
        if not held():
            pause.stationary(pk, port, q)
            return False
        require(clock() - last < BENCH.pause_age_s, "Stale start")
        issued = clock()
        status, error = pk.writeTxRx(port, 3, 42, 6, list(command(goal[2])))
        require(not status and not error, "Elbow target acknowledgement failed")
        monitor.goal = goal.copy()
        complete = False
        while held():
            actual = pause.sample(pk, port, goal)
            extra = elbow_sample(pk, port, log, clock() - issued)
            now = clock()
            require(now - last < BENCH.gap_s and now - issued < BENCH.elbow_timeout_s, "Tracking timeout")
            last = now
            log["samples"].append([round(now - issued, 4), *actual.tolist()])
            require(abs(extra - actual[2]) <= 2, "Inconsistent elbow feedback")
            require(np.max(abs(np.delete(actual - q, 2))) <= 2, "Another joint moved")
            require(goal[2] - 2 <= actual[2] <= q[2] + 1, "Unexpected elbow motion")
            lag = monitor.observe(actual, now - issued)
            if now - issued >= BENCH.elbow_verify_s:
                complete = bool(lag[2] <= 2)
                break
        log["tracking_passed"] = complete
        pause(pk, port, goal, np.array([2, 2, MAX_LEAD + 1, 2, 2, 2]), origin=q)
        return complete and log.get("pause", {}).get("exit") == "operator confirmed support"

    return hold(pk, port, q, held, log["startup"], clock, after_hold=measure)


def main():
    from scservo_sdk import PacketHandler, PortHandler

    ref = validate()
    pk, port = PacketHandler(0), PortHandler(PORT)
    try:
        require(port.setBaudRate(1_000_000), "USB unavailable")
        port.ser.write_timeout = 0.05
        q = preflight(pk, port, plan)
        telemetry(pk, port)
        for _ in range(100):
            require(np.max(abs(positions(pk, port) - q)) <= 2, "Arm shifted before test")
            time.sleep(0.1)
        panel = TrackingPanel()
        if not panel.wait():
            return
        current = preflight(pk, port, plan)
        require(np.array_equal(current, q), "Pose changed before test")
        with NamedTemporaryFile(
            "w", dir=SNAPSHOT.parent, prefix="tracking-check-", suffix=".json", delete=False
        ) as out:
            print("Tracking report", out.name, flush=True)
            log = {}
            try:
                log["reached"] = attempt(pk, port, current, panel, log)
            except BaseException as exc:
                log["fault"] = str(exc)
                print("Tracking stopped.", exc, flush=True)
                raise
            finally:
                try:
                    cv.destroyAllWindows()
                    verify(pk, port, ref)
                    log["torque_off"] = True
                    print("All six torque flags off. Checking rest.", flush=True)
                    log["after"] = []
                    for _ in range(100):
                        log["after"].append(positions(pk, port))
                        time.sleep(0.1)
                    print("Rest after release", log["after"][-1])
                    log["restored"] = bool(np.max(abs(np.asarray(log["after"][-16:]) - q)) <= 2)
                finally:
                    json.dump(log, out, indent=2)
            print("Tracked and returned to support", log["reached"] and log["restored"])
    finally:
        if port.is_open:
            port.closePort()
        cv.destroyAllWindows()


if __name__ == "__main__":
    main()
