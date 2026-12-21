"""Supervised near-home Lift reset. The only writable motor is the shoulder lift."""

import json
import time
from tempfile import NamedTemporaryFile

import cv2 as cv
import numpy as np

from scripts.check_course_home import Controller
from scripts.hold_home_pose import HoldPanel, check_start, preflight
from scripts.home_motor_check import BENCH, PORT, Move, pulse, require
from scripts.lift_episode import check_workspace
from scripts.lift_home import GOAL, PROFILE, classify, geometry, normalized, validate
from scripts.measure_follower import SNAPSHOT, positions, verify

MOVE = Move.SHOULDER


class ResetPanel(HoldPanel):
    title = "SO-101   /   Supervised Lift reset"
    heading = "LIFT RESET   /   SHOULDER ONLY"
    detail = "Tips need 1 cm clear below. Stay clear of arm."
    warning = "Up to 0.71 degrees. Keep power cutoff ready."
    button = "HOLD TO ADJUST"
    running = "CHECKING RESET"
    footer = "Release or Esc to stop. Torque turns off at finish."


def matches(ticks):
    return classify(normalized(PROFILE, ticks))[0]


def plan(q):
    """Rehearse the full allowed stroke, including intermediate encoder readings."""
    check_start(q)
    if matches(q).all():
        return None
    MOVE.check_pose(q)
    require(np.flatnonzero(~matches(q)).tolist() == [1], "Different joint outside Lift reset")
    path = []
    for step in range(MOVE.travel + 1):
        test = np.array(q)
        test[1] += step
        require(MOVE.bounds[0] <= test[1] <= MOVE.bounds[1], "Shoulder outside reviewed stroke")
        angles = normalized(PROFILE, test)
        check_workspace(angles)
        path.append(angles)
    require(classify(path[-1])[0].all(), "Cannot reach reset in one stroke")
    # Absolute table heights disagree. Use only relative movement here.
    # The operator must also see 10 mm of real clearance beneath BOTH tips.
    before, during = geometry(path[:1]), geometry(path)
    drop = {k: round(v["end_mm"] - during[k]["min_mm"], 2) for k, v in before.items()}
    require(max(drop.values()) < BENCH.shoulder_drop_mm, "Excess projected descent")
    return drop


class ShoulderReset(Controller):
    """Restrict the v2 reset loop to a single, shortened shoulder request."""

    def __init__(self, pk, port, held, report, clock=time.monotonic):
        super().__init__({}, {}, normalized=False)
        self.pk, self.port, self.held = pk, port, held
        self.report, self.clock = report, clock
        self.used = False

    def read_state(self, robots):
        actual = positions(self.pk, self.port)
        if self.used:
            require(matches(actual).all(), "Outside reset after release. No retry.")
        else:
            require(actual == self.start, "Start changed before command")
        return {"right_arm": normalized(PROFILE, actual)}

    def reached(self, observed, goal):
        delta = np.subtract(observed, self.start)
        require(np.max(abs(np.delete(delta, 1))) <= BENCH.drift_ticks, "Passive joint moved")
        require(-2 <= delta[1] and observed[1] <= goal + 2, "Unexpected shoulder motion")
        check_workspace(normalized(PROFILE, observed))
        return matches(observed).all()

    def send_action(self, action):
        require(not self.used and set(action) == {"shoulder_lift.pos"}, "One shoulder request only")
        self.used = True
        request = action["shoulder_lift.pos"]
        step = request - normalized(PROFILE, self.start)[1]
        require(MOVE.travel * 360 / 4095 <= step <= 1.500001, "Unexpected course step")
        self.report["course_shoulder_deg"] = request
        result = pulse(
            self.pk,
            self.port,
            MOVE,
            self.start,
            self.held,
            self.report["samples"],
            self.clock,
            reached=self.reached,
        )
        self.report["motion"] = result
        require(result == "reached", result)

    def once(self, q):
        require(not self.used, "Attempt already finished")
        self.start = list(map(int, q))
        self.report["before"] = self.start
        self.report["projected_drop_mm"] = plan(self.start)
        if self.report["projected_drop_mm"] is None:
            return
        self.move_to_reset_targets(
            {"right_arm": self}, {"right_arm": GOAL[1:2]}, slice(1, 2), "adjusting shoulder"
        )


def observe(pk, port, report, count=100):
    """Read all six torque flags and positions for ten seconds after release."""
    rows = report["after"] = []
    for _ in range(count):
        rows.append(positions(pk, port))
        time.sleep(0.1)
    print("Final ticks", rows[-1], "strict reset", int(matches(rows[-1]).sum()), "/ 6")
    report["settled_reset"] = bool(
        np.max(np.ptp(rows, axis=0)) <= 2 and all(matches(q).all() for q in rows)
    )


def main():
    from scservo_sdk import PacketHandler, PortHandler

    ref = validate()
    pk, port = PacketHandler(0), PortHandler(PORT)
    report = {"samples": [], "torque_off_verified": False}
    with NamedTemporaryFile(
        "w", dir=SNAPSHOT.parent, prefix="shoulder-reset-", suffix=".json", delete=False
    ) as out:
        print("Log", out.name)
        try:
            require(port.setBaudRate(1_000_000), "USB port unavailable")
            initial = preflight(pk, port)
            drop = plan(initial)
            if drop is None:
                print("All six joints already within reset. No writes.")
                report["before"] = initial.tolist()
            else:
                print("Maximum projected descent in mm", drop)
                panel = ResetPanel()
                if not panel.wait():
                    print("Cancelled before any motor writes.")
                    return
                current = preflight(pk, port)
                require(np.max(abs(initial - current)) <= BENCH.drift_ticks, "Pose shifted while waiting")

                def held(_):
                    return panel.show("running") and panel.pressed

                ShoulderReset(pk, port, held, report).once(current)
        except BaseException as exc:
            report["stop"] = str(exc)
            raise
        finally:
            try:
                cv.destroyAllWindows()
                if port.is_open and "before" in report:
                    verify(pk, port, ref)
                    print("Torque off. Checking for settling.")
                    observe(pk, port, report)
                    verify(pk, port, ref)
                    report["torque_off_verified"] = True
            finally:
                if port.is_open:
                    port.closePort()
                json.dump(report, out, indent=2)
        require(report["settled_reset"], "Reset did not persist after release. No retry.")
        print("Lift reset verified for ten seconds. All six torque flags off. No policy started.")


if __name__ == "__main__":
    try:
        main()
    except Exception as exc:
        raise SystemExit(f"Stopped. Switch motor power off. {exc}") from exc
