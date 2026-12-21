"""One local, operator-held motion of a single home joint.

No policy, automatic start, return motion, EEPROM access for writing or multi-servo writes.
The other five servo IDs are read-only. Physical power cutoff must remain within reach.
"""

import argparse
import json
import struct
import time
from enum import Enum
from pathlib import Path

import cv2 as cv
import numpy as np

if __package__:
    from .measure_follower import LIMITS, SNAPSHOT, positions, verify
else:
    from measure_follower import LIMITS, SNAPSHOT, positions, verify

PORT = "/dev/cu.usbmodem5B901009721"
DRIVE = LIMITS.drive
BENCH = LIMITS.bench
SPEED = DRIVE.bench_velocity_raw
LIMIT = DRIVE.torque_raw


class Move(Enum):
    # These are reviewed at-rest configurations on one specific arm.
    GRIPPER = (6, "gripper", (2104, 1190, 2841, 2790, 2113, 2323), 44, (2300, 2380))
    WRIST = (4, "wrist_flex", (2104, 1190, 2841, 2790, 2113, 2363), -30, (2748, 2802))
    # Only available through the guarded Lift reset, never the generic test CLI.
    SHOULDER = (2, "shoulder_lift", (2215, 1013, 2892, 2825, 2139, 2380), 8, (1011, 1022))

    def __init__(self, motor, joint, baseline, delta, bounds):
        self.motor = motor
        self.joint = joint
        self.baseline = baseline
        self.travel = abs(delta)
        self.direction = 1 if delta > 0 else -1
        self.bounds = bounds

    def check_pose(self, q):
        tolerance = 2 if self is Move.SHOULDER else 12
        require(
            np.max(np.abs(np.subtract(self.baseline, q))) <= tolerance, "Arm no longer at reviewed pose"
        )


def require(ok, message):
    if not ok:
        raise RuntimeError(message)


def read(packet, port, motor, reg, size):
    data, status, error = packet.readTxRx(port, motor, reg, size)
    if status or error or len(data) != size:
        raise OSError(f"Read failed on ID {motor} at {reg} ({status}, {error})")
    return bytes(data)


def reading(packet, port, motor, reg, size=1):
    return int.from_bytes(read(packet, port, motor, reg, size), "little")


def validate_feedback(block, motor):
    """Validate a single complete feedback packet with the normal test limits."""
    q = feedback_position(block, motor)
    require(
        DRIVE.voltage_dv[0] <= block[7] <= DRIVE.voltage_dv[1],
        f"Motor {motor} outside test limits at {block[7] / 10:.1f} V, {block[8]} C",
    )
    return q


def feedback_position(block, motor):
    q = int.from_bytes(block[1:3], "little")
    require(block[0] == 1 and block[10] == 0, f"Check lock or fault flags on motor {motor}")
    require(
        DRIVE.temperature_c[0] < block[8] < DRIVE.temperature_c[1],
        f"Motor {motor} outside test limits at {block[7] / 10:.1f} V, {block[8]} C",
    )
    require(q <= 4095, "Out-of-range encoder")
    return q


def check_feedback(packet, port, motor, *, gripper_rechecks=None):
    """Confirm an isolated low reading on the stationary home gripper before acting."""
    block = read(packet, port, motor, 55, 16)
    if gripper_rechecks is not None and motor == 6 and DRIVE.gripper_recheck_dv <= block[7] < DRIVE.voltage_dv[0]:
        # A bad status, temperature or moving jaw is never eligible for a retry.
        pos = feedback_position(block, motor)
        if not block[11] and not any(block[3:5]):
            event = {"first_V": block[7] / 10, "ticks": pos}
            gripper_rechecks.append(event)
            # One synchronous read, with no delay or command in between. The
            # second packet must independently pass the full validation.
            second = read(packet, port, motor, 55, 16)
            event["second_V"] = second[7] / 10
            confirmed = validate_feedback(second, motor)
            require(
                not second[11] and not any(second[3:5]) and confirmed == pos,
                "Gripper moved during voltage recheck",
            )
            return confirmed
    return validate_feedback(block, motor)


def preflight(packet, port, move):
    ref = json.loads(SNAPSHOT.read_text())["registers"]
    verify(packet, port, ref)
    rows = []
    for i in range(4):
        rows.append(positions(packet, port))
        time.sleep(0.025)
    require(np.max(np.ptp(rows, axis=0)) <= BENCH.stable_ticks, "Arm is moving")
    q = [check_feedback(packet, port, i) for i in range(1, 7)]
    require(np.max(np.abs(np.subtract(rows[-1], q))) <= BENCH.stable_ticks, "Arm shifted")
    move.check_pose(q)
    joint = ref[move.joint]
    active = move.motor
    lo, hi = move.bounds
    require(
        joint["id"] == active and joint["range_min"] + BENCH.margin_ticks < lo < hi < joint["range_max"] - BENCH.margin_ticks,
        "Check travel limits",
    )
    require(reading(packet, port, active, 44, 2) == 0, "Unexpected goal time")
    require(reading(packet, port, active, 46, 2) in (0, SPEED), "Unexpected speed setting")
    require(reading(packet, port, active, 48, 2) in (1000, LIMIT), "Unexpected torque limit")
    return q


def write_test(packet, port, move, reg, payload):
    require(isinstance(move, Move), "Unknown test")
    active = move.motor
    if reg == 42 and len(payload) == 6:
        goal, delay, rate = struct.unpack("<HHH", payload)
        require(
            move.bounds[0] <= goal <= move.bounds[1] and delay == 0 and rate == SPEED,
            "Goal outside test envelope",
        )
    elif not (
        (reg == 48 and payload == struct.pack("<H", LIMIT)) or (reg == 40 and payload in (b"\x00", b"\x01"))
    ):
        raise ValueError("Disallowed register or value")
    status, error = packet.writeTxRx(port, active, reg, len(payload), list(payload))
    if status or error:
        raise OSError(f"ID {active} write failed at {reg} ({status}, {error})")


def release(packet, port, move):
    active = move.motor
    # A missing acknowledgement can still mean the write was accepted.
    for _ in range(3):
        try:
            write_test(packet, port, move, 40, b"\x00")
        except OSError:
            pass
        try:
            if reading(packet, port, active, 40) == 0:
                return
        except OSError:
            pass
    raise RuntimeError("CUT MOTOR POWER NOW. Could not confirm torque off.")


def pulse(packet, port, move, start, held, log, clock=time.monotonic, *, reached=None):
    move.check_pose(start)
    active = move.motor
    initial = start[active - 1]
    if move is Move.SHOULDER:
        require(reached is not None and initial + move.travel <= move.bounds[1], "Missing Lift reset check")
    if not held(0):
        return "cancelled"
    t0 = clock()
    try:
        # Treat even a goal write at the current position as potentially energizing.
        write_test(packet, port, move, 48, struct.pack("<H", LIMIT))
        require(reading(packet, port, active, 48, 2) == LIMIT, "Torque cap did not latch")
        require(reading(packet, port, active, 40) == 0, "Unexpected enable")
        require(abs(check_feedback(packet, port, active) - initial) <= BENCH.drift_ticks, "Joint moved before start")
        if not held(0):
            return "cancelled"
        require(clock() - t0 < BENCH.goal_s, "Slow response before start")
        write_test(packet, port, move, 42, struct.pack("<HHH", initial, 0, SPEED))
        settings = read(packet, port, active, 40, 10)
        require(
            settings[2:] == struct.pack("<HHHH", initial, 0, SPEED, LIMIT),
            "Target or cap readback mismatch",
        )
        require(settings[0] in (0, 1), "Unexpected torque state")
        if settings[0] == 0:
            if not held(0):
                return "cancelled"
            require(abs(check_feedback(packet, port, active) - initial) <= BENCH.drift_ticks, "Drift before torque enable")
            require(clock() - t0 < BENCH.enable_s, "Timeout before enable")
            write_test(packet, port, move, 40, b"\x01")
        goal = initial
        next_step = clock() + BENCH.initial_s
        last = clock()
        while held(abs(goal - initial)):
            now = clock()
            deadline = BENCH.shoulder_s if move is Move.SHOULDER else BENCH.pulse_s
            require(now - t0 < deadline and now - last < BENCH.gap_s, "Test deadline or response timeout")
            last = now
            cfg = read(packet, port, active, 40, 10)
            require(
                cfg[0] == 1 and cfg[2:] == struct.pack("<HHHH", goal, 0, SPEED, LIMIT),
                "Motor state changed",
            )
            q = check_feedback(packet, port, active)
            observed = []
            for motor in range(1, 7):
                if motor == active:
                    observed.append(q)
                    continue
                require(reading(packet, port, motor, 40) == 0, "Other motor torque detected")
                passive = reading(packet, port, motor, 56, 2)
                observed.append(passive)
                require(abs(passive - start[motor - 1]) <= BENCH.passive_ticks, "Rest of arm shifted")
            log.append([round(now - t0, 4), goal, *observed])
            requested = abs(goal - initial)
            distance = move.direction * (q - initial)
            require(
                -3 <= distance <= min(requested + BENCH.arrival_ticks, move.travel + 4) and requested - distance <= BENCH.lag_ticks,
                "Unexpected movement or lag",
            )
            if reached is not None:
                if reached(observed, goal):
                    return "reached"
                if requested >= move.travel:
                    continue
            if now < next_step:
                continue
            if requested >= move.travel:
                if distance >= requested - BENCH.arrival_ticks:
                    return "reached"
                continue
            if requested - distance > BENCH.wait_ticks:
                continue
            if not held(requested):
                return "released by operator"
            goal += min(BENCH.step_ticks, move.travel-requested) * move.direction
            require(abs(goal - initial) <= move.travel, "Excess travel")
            require(clock() - now < BENCH.write_s and clock() - t0 < deadline, "Response timeout")
            write_test(packet, port, move, 42, struct.pack("<HHH", goal, 0, SPEED))
            next_step = clock() + BENCH.step_s
        return "released by operator"
    finally:
        release(packet, port, move)


class Panel:
    def __init__(self, move):
        self.move = move
        self.window = f"SO-101   /   Supervised {move.name.lower()} check"
        self.pressed = False
        self.stop = False
        self.started = None
        self.last = None
        cv.namedWindow(self.window, cv.WINDOW_AUTOSIZE)
        cv.setMouseCallback(self.window, self.mouse)

    def mouse(self, event, x, y, flags, param):
        inside = 35 <= x < 605 and 195 <= y < 283
        if event == cv.EVENT_LBUTTONDOWN and inside and self.started is None:
            self.started = time.monotonic()
            self.pressed = True
        elif self.pressed and (not inside or event == cv.EVENT_LBUTTONUP):
            self.pressed = False
            self.stop = True

    def show(self, phase):
        if self.last != phase:
            self.last = phase
            im = np.full((344, 640, 3), (37, 31, 25), np.uint8)

            def label(s, pos, scale=0.62, color=(238, 240, 240), weight=1):
                cv.putText(im, s, pos, cv.FONT_HERSHEY_SIMPLEX, scale, color, weight, cv.LINE_AA)

            wrist = self.move is Move.WRIST
            label(f"SO-101    /    MOTOR {self.move.motor} ONLY", (35, 42), 0.59, (224, 209, 127), 2)
            label(
                "Tip the wrist up slightly" if wrist else "Open the empty gripper",
                (35, 89),
                1,
                (255, 255, 255),
                2,
            )
            label("Clear the arm's reach. Keep the power cutoff ready.", (35, 133), 0.61)
            label("One small motion, then torque off. No return stroke.", (35, 161), 0.59)
            cv.rectangle(
                im, (35, 195), (605, 283), (123, 220, 133) if phase == "ready" else (87, 189, 249), -1
            )
            action = "HOLD TO TIP UP" if wrist else "HOLD TO OPEN"
            running = "TIPPING UP" if wrist else "OPENING"
            txt = {"ready": action, "wait": "KEEP HOLDING"}.get(phase, running + "   " + phase)
            w = cv.getTextSize(txt, cv.FONT_HERSHEY_SIMPLEX, 0.85, 2)[0][0]
            label(txt, ((640 - w) // 2, 248), 0.85, (38, 32, 21), 2)
            label("Release to stop    /    Esc to cancel    /    One test only", (35, 320), 0.56)
            cv.imshow(self.window, im)
        key = cv.waitKey(8) & 255
        if key in (27, ord("q")) or cv.getWindowProperty(self.window, cv.WND_PROP_VISIBLE) < 1:
            self.stop = True
        return not self.stop

    def wait(self):
        deadline = time.monotonic() + 240
        while time.monotonic() < deadline and self.show("wait" if self.pressed else "ready"):
            if self.pressed and time.monotonic() - self.started >= 0.5:
                return True
        return False

    def held(self, progress):
        return self.show(f"{progress * 100 // self.move.travel}%") and self.pressed


def main():
    from scservo_sdk import PacketHandler, PortHandler

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--test", choices=("wrist", "gripper"), required=True)
    args = parser.parse_args()
    move = Move[args.test.upper()]
    active = move.motor
    port, packet = PortHandler(PORT), PacketHandler(0)
    report = {"steps": [], "motor": active, "state": "cancelled"}
    with args.out.open("x") as stream:
        try:
            require(port.setBaudRate(1000000), "USB unavailable")
            print("Preflight", preflight(packet, port, move), flush=True)
            panel = Panel(move)
            if panel.wait():
                report["before"] = preflight(packet, port, move)
                report["state"] = pulse(packet, port, move, report["before"], panel.held, report["steps"])
        except BaseException as exc:
            report["state"] = str(exc)
            raise
        finally:
            try:
                if port.is_open:
                    report["after"] = positions(packet, port)
                    verify(packet, port, json.loads(SNAPSHOT.read_text())["registers"])
                    report["all_torque_off"] = True
                    report["speed_and_limit"] = [reading(packet, port, active, r, 2) for r in (46, 48)]
            finally:
                if port.is_open:
                    port.closePort()
                json.dump(report, stream, indent=2)
                stream.write("\n")
                print({k: v for k, v in report.items() if k != "steps"}, flush=True)
                cv.destroyAllWindows()


if __name__ == "__main__":
    main()
