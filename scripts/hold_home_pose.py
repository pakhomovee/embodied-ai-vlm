"""Single operator-held startup check for the supported home follower. No policy motion."""

import json
import struct
import time
from collections import deque
from tempfile import NamedTemporaryFile

import cv2 as cv
import numpy as np

from scripts.home_motor_check import (
    BENCH,
    LIMIT,
    LIMITS,
    PORT,
    SPEED,
    Panel,
    check_feedback,
    read,
    reading,
    require,
)
from scripts.lift_episode import check_workspace, normalized
from scripts.lift_pause import LiftPause
from scripts.measure_follower import (
    JOINTS,
    SNAPSHOT,
    START_MARGIN_TICKS,
    positions,
    verify,
)
from scripts.try_home_lift import IDS, goal_bytes, off


class HoldFeedback:
    """Keep recent startup and hold samples, including the packet that caused a stop."""

    def __init__(self, packet):
        self.packet = packet
        self.writeTxRx = packet.writeTxRx
        self.rows = deque(maxlen=18000)
        self.start = time.monotonic()

    def readTxRx(self, port, motor, reg, size):
        result = self.packet.readTxRx(port, motor, reg, size)
        block, status, error = result
        if (reg, size) == (55, 16) or status or error or len(block) != size:
            self.rows.append((time.monotonic() - self.start, motor, reg, status, error, list(block)))
        return result

    def save(self, report):
        # Defer all filesystem I/O until the hold's torque-off cleanup has run.
        with NamedTemporaryFile(
            "w", dir=SNAPSHOT.parent, prefix="hold-feedback-", suffix=".json", delete=False
        ) as stream:
            json.dump(
                {
                    "report": report,
                    "columns": ["seconds", "id", "register", "comm_status", "servo_error", "raw_bytes"],
                    "rows": list(self.rows),
                },
                stream,
            )
            print("Feedback report", stream.name)


def check_start(q):
    profile = json.loads((SNAPSHOT.parent / "installed-home-right.json").read_text())
    ref = json.loads(SNAPSHOT.read_text())["registers"]
    for name, pos in zip(JOINTS, q, strict=True):
        joint = profile[name]
        for field in ("id", "homing_offset", "range_min", "range_max"):
            require(joint[field] == ref[name][field], "Calibration profile mismatch")
        margin = min(pos - joint["range_min"], joint["range_max"] - pos)
        require(margin > START_MARGIN_TICKS, f"{name} near limit ({margin} ticks). Keep motor power off.")
    angles = normalized(profile, q)
    check_workspace(angles)
    center = np.array([8.16, -89.46, 88.48, 71.62, 7.98, 22.41])
    tolerance = np.array(LIMITS.console.home_tolerance)
    failures = [
        f"{JOINTS[i]} {angles[i]:.2f} outside {center[i] - tolerance[i]:.2f} to {center[i] + tolerance[i]:.2f}"
        for i in np.flatnonzero(abs(angles - center) > tolerance)
    ]
    require(not failures, "Pose outside course Lift tolerance. " + ", ".join(failures))


def preflight(pk, port, validate=check_start):
    verify(pk, port, json.loads(SNAPSHOT.read_text())["registers"])
    samples = []
    for _ in range(5):
        samples.append(positions(pk, port))
        time.sleep(0.03)
    q = np.array(samples[-1])
    print("Measured ticks", q.tolist())
    require(np.max(np.ptp(samples, axis=0)) <= BENCH.drift_ticks, "Unstable rest")
    validate(q)
    for i in IDS:
        require(abs(check_feedback(pk, port, i) - q[i - 1]) <= BENCH.drift_ticks, "Rest shifted")
        require(
            reading(pk, port, i, 44, 2) == 0 and reading(pk, port, i, 46, 2) in (0, SPEED),
            "Unexpected timing",
        )
        require(reading(pk, port, i, 48, 2) in (1000, LIMIT), "Unexpected torque limit")
    return q


def hold(pk, port, q, held, log, clock=time.monotonic, *, after_hold=None):
    check_start(q)
    if not held():
        return False
    start = last = clock()
    cap = struct.pack("<H", LIMIT)

    def guard():
        nonlocal last
        if not held():
            raise InterruptedError("Released")
        now = clock()
        require(now - start < BENCH.hold_timeout_s and now - last < BENCH.gap_s, "Timing stop")
        last = now

    def send(i, addr, data):
        guard()
        status, error = pk.writeTxRx(port, i, addr, len(data), list(data))
        require(not status and not error, f"Write failed on ID {i}")

    try:
        # A position write can itself enable torque. Limit and check every joint first.
        for i in IDS:
            require(reading(pk, port, i, 40) == 0, "Expected torque off")
            send(i, 48, cap)
            require(reading(pk, port, i, 48, 2) == LIMIT, "Cap readback mismatch")
        for i in IDS:
            at = int(q[i - 1])
            require(
                reading(pk, port, i, 40) == 0 and abs(check_feedback(pk, port, i) - at) <= BENCH.drift_ticks,
                "Drift before hold",
            )
            send(i, 42, goal_bytes(at))
            cfg = read(pk, port, i, 40, 10)
            require(cfg[0] in (0, 1) and cfg[2:] == goal_bytes(at) + cap, "Hold readback mismatch")
            require(abs(check_feedback(pk, port, i) - at) <= BENCH.drift_ticks, "Drift at start")
            if cfg[0] == 0:
                send(i, 40, b"\x01")
            require(reading(pk, port, i, 40) == 1, "Torque did not engage")
        begin = clock()
        while clock() - begin < BENCH.hold_verify_s:
            guard()
            measured = []
            for i in IDS:
                at = int(q[i - 1])
                cfg = read(pk, port, i, 40, 10)
                require(cfg[0] == 1 and cfg[2:] == goal_bytes(at) + cap, "Hold setting changed")
                measured.append(check_feedback(pk, port, i))
                require(abs(measured[-1] - at) <= BENCH.hold_ticks, f"Shift on ID {i}")
            log.append(measured)
        guard()
        require(len(log) >= 5, "Too few hold readings")
        if after_hold is not None:
            return after_hold()
        return True
    except InterruptedError:
        return False
    finally:
        off(pk, port)


class HoldPanel(Panel):
    title = "SO-101   /   Supervised startup"
    heading = "SO-101   /   SUPPORTED HOLD ONLY"
    detail = "No travel. Hold until the 5 s countdown appears."
    button = "HOLD TO CHECK START"
    running = "CHECKING HOLD"
    warning = "Stay clear. Keep the physical cutoff ready."
    footer = "Early release, Esc or faults can cut torque now."

    def __init__(self):
        self.window = self.title
        self.pressed = self.stop = self.emergency = False
        self.started = self.last = None
        cv.namedWindow(self.window, cv.WINDOW_AUTOSIZE)
        cv.setMouseCallback(self.window, self.mouse)

    def show(self, phase):
        if self.last != phase:
            self.last = phase
            image = np.full((344, 640, 3), (37, 31, 25), np.uint8)
            cv.rectangle(
                image, (35, 195), (605, 283), (123, 220, 133) if phase == "ready" else (87, 189, 249), -1
            )
            for y, label in [
                (47, self.heading),
                (95, self.detail),
                (132, self.warning),
                (163, "The forearm must rest on a stable support."),
                (247, {"ready": self.button, "wait": "KEEP HOLDING"}.get(phase, self.running)),
                (321, self.footer),
            ]:
                cv.putText(
                    image,
                    label,
                    (52 if y != 247 else 125, y),
                    cv.FONT_HERSHEY_SIMPLEX,
                    0.92 if y == 247 else 0.61,
                    (34, 31, 26) if y == 247 else (248, 245, 242),
                    2 if y in (47, 247) else 1,
                    cv.LINE_AA,
                )
            cv.imshow(self.window, image)
        if (
            cv.waitKey(3) & 255 in (27, ord("q"))
            or cv.getWindowProperty(self.window, cv.WND_PROP_VISIBLE) < 1
        ):
            self.stop = self.emergency = True
        return not self.stop


def stationary_check(pk, port, q, panel, log, report, clock=time.monotonic):
    """Keep the original startup targets through the normal shutdown prompt."""
    profile = json.loads((SNAPSHOT.parent / "installed-home-right.json").read_text())
    pause = LiftPause(panel, profile, report, clock)
    return hold(
        pk,
        port,
        q,
        lambda: panel.show("hold") and panel.pressed,
        log,
        clock,
        after_hold=lambda: pause.stationary(pk, port, q),
    )


def main():
    from scservo_sdk import PacketHandler, PortHandler

    pk, port = PacketHandler(0), PortHandler(PORT)
    try:
        require(port.setBaudRate(1_000_000), "USB port unavailable")
        port.ser.write_timeout = 0.05
        initial = preflight(pk, port)
        panel = HoldPanel()
        if not panel.wait():
            print("Cancelled before power commands")
            return
        q = preflight(pk, port)
        require(np.max(abs(initial - q)) <= BENCH.drift_ticks, "Rest changed while waiting")
        log, report = [], {}
        trace = HoldFeedback(pk)
        try:
            ok = stationary_check(trace, port, q, panel, log, report)
        except BaseException as exc:
            report["stop"] = str(exc)
            print("Stationary check stopped.", exc, flush=True)
            raise
        finally:
            print("Startup readings", len(log), "stationary monitor", report.get("pause", "not reached"))
            trace.save(report)
        print("Torque off verified. Checking for settling.")
        cv.destroyAllWindows()
        after = []
        for _ in range(16):
            after.append(positions(pk, port))
            time.sleep(0.1)
        peak = np.max(abs(np.array(after) - q), axis=0)
        print(
            "Hold samples",
            len(log),
            "peak change in ticks",
            np.max(abs(np.array(log) - q), axis=0).tolist() if log else None,
        )
        print("Peak after release", peak.tolist(), "last ticks", after[-1])
        require(ok and max(peak) <= BENCH.hold_ticks, "Hold interrupted or arm shifted after release")
        print("Supported hold verified. No trajectory sent.")
    finally:
        if port.is_open:
            port.closePort()
        cv.destroyAllWindows()


if __name__ == "__main__":
    try:
        main()
    except Exception as exc:
        raise SystemExit(f"Check stopped. Switch motor power off. {exc}") from exc
