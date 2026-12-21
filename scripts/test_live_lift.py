"""Operator-held first MT-01 Lift target. Home arm only. No EEPROM writes or automatic start."""

import argparse
import json
import struct
import time
from contextlib import ExitStack
from tempfile import NamedTemporaryFile

import cv2 as cv
import numpy as np

from scripts import align_iphone as phone
from scripts.check_course_home import POLICY, Cameras, Controller, check_pair
from scripts.check_home_lift import DEVICE, estimated_angle_difference, front_map
from scripts.hold_home_pose import HoldPanel, check_start, hold, preflight
from scripts.home_motor_check import (
    BENCH,
    DRIVE,
    LIMIT,
    PORT,
    check_feedback,
    read,
    reading,
    require,
)
from scripts.lift_episode import LIFT, check_workspace, normalized
from scripts.lift_home import classify, geometry, supported_matches, validate
from scripts.lift_pause import LiftPause
from scripts.lift_reset_path import heights
from scripts.measure_follower import SNAPSHOT, positions, verify
from scripts.try_home_lift import IDS, goal_bytes

REST = np.array([2059, 1125, 2868, 2733, 2092, 2361])
# 17:59 stationary hold after the shoulder reset. See runs/console-v2/supported-after-reset-1757.txt.
SHOULDER_REST = np.array([2216, 1015, 2892, 2826, 2139, 2380])
ELBOW_TRIAL_LIMIT = 150
PROFILE = json.loads((SNAPSHOT.parent / "installed-home-right.json").read_text())


def check_supported_pose(q):
    """Distinguish a valid course pose from the one used for this physical bench test."""
    check_start(q)
    if np.max(abs(q - REST)) > 4:
        reset, _ = classify(normalized(PROFILE, q))
        summary = "Course Reset already satisfied." if reset.all() else "Within course start tolerance."
        raise RuntimeError(f"{summary} Different start from verified hold. This is the old one-step test.")


def at_shoulder_rest(q):
    return np.max(abs(q - SHOULDER_REST)) <= 2 and classify(normalized(PROFILE, q))[0].all()


def check_reset_rest(q):
    check_start(q)
    require(
        supported_matches(q).all() or at_shoulder_rest(q), "Different pose from the supported reset hold"
    )


def check_elbow_path(q, *, after_reset):
    """Keep the original setup separate from the newly supported, visually checked pose."""
    check_reset_rest(q)
    if not after_reset:
        require(supported_matches(q).all(), "Expected the earlier supported hold")
        path = [normalized(PROFILE, t) for t in (q, q - [0, 0, 24, 0, 0, 0])]
        require(all(v["min_mm"] > 0 for v in geometry(path).values()), "Potential table contact")
        return
    require(at_shoulder_rest(q), "Expected the supported pose after shoulder reset")
    # The observed tip gap is >= 10 mm. The models disagree about the table
    # plane, so check that BOTH jaws move away from it at every encoder tick.
    fit = json.loads((SNAPSHOT.parent / "anchored/fit.json").read_text())
    path = [normalized(PROFILE, q - [0, 0, i, 0, 0, 0]) for i in range(25)]
    for state in path:
        check_workspace(state)
    for bias in (np.zeros(6), estimated_angle_difference(PROFILE, q, fit)):
        z = np.array([heights(state + bias) for state in path])
        require(
            np.all(np.diff(z, axis=0) > 0) and np.all(z[-1] - z[0] < 10),
            "Unexpected finger travel on the elbow-only path",
        )


def observe_rest(pk, port, q, *, samples=100):
    """Require a sustained torque-off match before offering the local elbow button."""
    for _ in range(samples):
        actual = np.asarray(positions(pk, port))
        require(
            (supported_matches(actual).all() or at_shoulder_rest(actual)) and np.max(abs(actual - q)) <= 2,
            "Arm settled away from the verified hold",
        )
        time.sleep(0.1)


def target(q, action, *, elbow_only=False):
    """Validate raw joint ranges, then apply the isolated test's shorter travel limit."""
    if elbow_only:
        check_reset_rest(q)
    else:
        check_supported_pose(q)
    require(action.shape == (6,) and np.isfinite(action).all(), "Invalid course target")
    center = np.array(
        [
            (p["range_min"] + p["range_max"]) / 2
            for p in (
                PROFILE[n]
                for n in ("shoulder_pan", "shoulder_lift", "elbow_flex", "wrist_flex", "wrist_roll")
            )
        ]
    )
    jaw = PROFILE["gripper"]
    # Match the installed follower's truncation to register units.
    goal = np.r_[
        center + action[:5].astype(float) * 4095 / 360,
        jaw["range_min"] + float(action[5]) * (jaw["range_max"] - jaw["range_min"]) / 100,
    ].astype(int)
    d = goal - q
    elbow = int(d[2])
    if elbow_only:
        require(-26 <= elbow <= -20, "Elbow request changed")
        # A proposal truncated to -25 ticks can only request -24 for this test.
        # Keep the original coordination check on the full multi-joint path.
        elbow = max(-24, elbow)
    require(
        np.all(d >= [-6, -10, -40, 12, -6, 1])
        and np.all(d <= [6, 3, -14, 35, 7, 135])
        and abs(elbow + d[3]) <= 8,
        f"Outside reviewed first move: {d.tolist()}",
    )
    check_workspace(normalized(PROFILE, goal))
    if elbow_only:
        # Isolate the first upward request. No wrist, shoulder or gripper travel.
        goal = q.copy()
        goal[2] += elbow
        check_workspace(normalized(PROFILE, goal))
    return goal


class LiftButton(HoldPanel):
    title = "SO-101   /   First Lift target"
    heading = "MT-01   /   FIRST LIFT TARGET ONLY"
    detail = "One small move. Release ends motion and holds pose."
    warning = "Torque stays on in hold. Keep the cutoff ready."
    footer = "Esc, Q, close, fault or incomplete start turns torque off."
    button = "HOLD FOR LIFT STEP"
    running = "LIFT STEP"


class ElbowButton(LiftButton):
    title = "SO-101   /   Supervised elbow check"
    heading = "MT-01   /   ELBOW ONLY"
    detail = "Up to 2.11 degrees up. Release to hold."
    button = "HOLD FOR ELBOW CHECK"
    running = "ELBOW CHECK"


class TrialButton(ElbowButton):
    heading = "ELBOW ONLY   /   TEMPORARY LIMIT 150"
    button = "HOLD FOR ONE TEST AT 150"


class LivePolicy(Controller):
    def __init__(self, cameras, *, elbow_only=False):
        super().__init__({}, {}, submission=POLICY, normalized=False)
        self.cameras = cameras
        self.elbow_only = elbow_only
        self.policy.reset("lift")

    def camera_samples(self, task):
        return self.cameras.pair(timeout=0.085)

    def predict(self, q):
        from robot_console import TASKS

        self.policy.policy.reset()
        obs = {
            "images": self.images("lift"),
            "state": {"right_arm": normalized(PROFILE, q).astype(np.float32)},
            "task": {"name": "lift", "prompt": TASKS["lift"].prompt},
        }
        action = self.action(obs, 1)[0]
        require(np.array_equal(action, self.action_values["right_arm"].raw), "Console clipped target")
        return target(q, action, elbow_only=self.elbow_only)

    def fresh(self):
        a, b = self.cameras.top.latest, self.cameras.wrist.latest
        require(
            a and b and time.monotonic() - min(a[0], b[0]) < LIFT.camera_age_s and abs(a[0] - b[0]) < LIFT.camera_skew_s,
            "Camera stream interrupted",
        )


def telemetry(pk, port):
    """Read all six joints repeatedly while still unpowered by software."""
    samples = []
    for _ in range(24):
        scan = []
        for i in IDS:
            data = read(pk, port, i, 55, 16)
            v, temp = data[7] / 10, data[8]
            require(
                data[0] == 1 and data[10] == 0 and DRIVE.healthy(data[7], temp),
                f"Stopped before hold. ID {i}: {v:.1f} V, {temp} C, status {data[10]}",
            )
            scan.append((data[7], temp))
        samples.append(scan)
        time.sleep(0.06)
    t = np.array(samples)
    print("Voltage range per motor", (t[:, :, 0].min(0) / 10).tolist(), (t[:, :, 0].max(0) / 10).tolist())
    print("Peak temperature in C", t[:, :, 1].max(0).tolist())


class OperatorReleased(Exception):
    pass


def elbow_sample(pk, port, log, elapsed):
    data = read(pk, port, 3, 55, 16)
    row = {
        "seconds": round(elapsed, 4),
        "ticks": int.from_bytes(data[1:3], "little"),
        "velocity_raw": int.from_bytes(data[3:5], "little"),
        "load_raw": int.from_bytes(data[5:7], "little"),
        "volts": data[7] / 10,
        "temperature_C": data[8],
        "status": data[10],
        "moving": data[11],
        "current_raw": int.from_bytes(data[14:16], "little"),
    }
    log.setdefault("elbow", []).append(row)
    require(
        data[0] == 1 and not data[10] and DRIVE.healthy(data[7], data[8]), "Elbow feedback fault"
    )
    return row["ticks"]


def follow(pk, port, model, q, preview, held, log, clock=time.monotonic, *, pause=None, enable_trial=None):
    """Only pause on a normal stop after the startup hold has passed."""
    sent = q.copy()
    try:
        reached = _move(pk, port, model, q, preview, held, log, clock, sent, enable_trial)
    except OperatorReleased:
        reached = False
    if pause is not None:
        pause(pk, port, sent, abs(sent - q) + 4, origin=q)
    return reached


def _move(pk, port, model, q, preview, held, log, clock, sent, enable_trial):
    start = last = clock()

    def guard():
        nonlocal last
        if not held():
            raise OperatorReleased
        model.fresh()
        now = clock()
        require(now - last < BENCH.gap_s and now - start < BENCH.trial_s, "Lift step deadline")
        last = now

    guard()
    goal = model.predict(q)
    guard()
    require(np.max(abs(goal - preview)) <= 5, "Prediction changed after preview")
    # Revalidate before allowing even one register write.
    isolated = model.elbow_only is True
    require(enable_trial is None or isolated, "Invalid cap")
    caps = dict.fromkeys(IDS, struct.pack("<H", LIMIT))
    for i in IDS:
        cfg = read(pk, port, i, 40, 10)
        require(
            cfg[0] == 1
            and cfg[2:] == goal_bytes(q[i - 1]) + caps[i]
            and abs(check_feedback(pk, port, i) - q[i - 1]) <= 3,
            f"Hold changed on motor {i}",
        )
    log["goal"] = goal.tolist()
    if isolated:
        check_reset_rest(q)
        require(
            np.array_equal(np.delete(goal, 2), np.delete(q, 2)) and 20 <= q[2] - goal[2] <= 24,
            "Expected only an upward elbow step",
        )
        require(abs(elbow_sample(pk, port, log, 0) - q[2]) <= 2, "Elbow shifted")
        if enable_trial is not None:
            guard()
            enable_trial()
            caps[3] = struct.pack("<H", ELBOW_TRIAL_LIMIT)
            cfg = read(pk, port, 3, 40, 10)
            require(
                cfg[0] == 1
                and cfg[2:] == goal_bytes(q[2]) + caps[3]
                and abs(check_feedback(pk, port, 3) - q[2]) <= 2,
                "Elbow hold changed at trial limit",
            )
    for i in (3, 4, 2, 1, 5, 6):
        if q[i - 1] == goal[i - 1]:
            continue
        guard()
        status, error = pk.writeTxRx(port, i, 42, 6, list(goal_bytes(goal[i - 1])))
        require(not status and not error, f"Goal acknowledgement failed on ID {i}")
        sent[i - 1] = goal[i - 1]
    anchor = q.copy()
    issued = clock()
    since = np.full(6, issued)
    while True:
        guard()
        actual = []
        for i in IDS:
            cfg = read(pk, port, i, 40, 10)
            require(
                cfg[0] == 1 and cfg[2:] == goal_bytes(goal[i - 1]) + caps[i],
                f"Unexpected settings on ID {i}",
            )
            actual.append(
                elbow_sample(pk, port, log, clock() - issued) if i == 3 else check_feedback(pk, port, i)
            )
        now = clock()
        log["samples"].append([round(now - start, 4), *actual])
        a = np.array(actual)
        require(
            np.all(a >= np.minimum(q, goal) - 4) and np.all(a <= np.maximum(q, goal) + 4),
            "Unexpected motion",
        )
        check_workspace(normalized(PROFILE, a))
        lag = abs(goal - a)
        if lag.max() <= BENCH.arrival_ticks:
            return True
        if isolated:
            # One fixed observation window, no retries or additional travel.
            # At speed 50 the nominal time to traverse 24 ticks is 0.48 s.
            require(now - issued < BENCH.elbow_timeout_s, f"Elbow did not track, remaining error {lag[2]} ticks")
            continue
        progress = abs(goal - anchor) - lag >= BENCH.progress_ticks
        anchor[progress], since[progress] = a[progress], now
        stalled = np.flatnonzero((lag > BENCH.arrival_ticks) & (now - since > BENCH.trial_stall_s))
        if len(stalled):
            raise RuntimeError(f"No progress on ID {stalled[0] + 1}, lag {lag.tolist()}")


def set_elbow_cap(pk, port, limit):
    """Only the temporary torque limit in RAM. Never touch the EEPROM maximum."""
    require(limit in (LIMIT, ELBOW_TRIAL_LIMIT), "Unsupported elbow cap")
    status, error = pk.writeTxRx(port, 3, 48, 2, list(struct.pack("<H", limit)))
    require(
        not status and not error and reading(pk, port, 3, 48, 2) == limit, "Elbow limit readback failed"
    )


def supported_step(pk, port, model, q, preview, held, log, panel, *, trial=False, clock=time.monotonic):
    log["elbow_limit"] = LIMIT
    if trial:
        require(model.elbow_only is True, "Temporary cap is only for the isolated elbow test")
        check_reset_rest(q)
    changed = False
    pause = LiftPause(panel, PROFILE, log, clock)

    def enable_trial():
        nonlocal changed
        require(trial and not changed, "Unexpected trial request")
        changed = True
        set_elbow_cap(pk, port, ELBOW_TRIAL_LIMIT)
        pause.elbow_limit = log["elbow_limit"] = ELBOW_TRIAL_LIMIT

    def move():
        return follow(
            pk,
            port,
            model,
            q,
            preview,
            held,
            log,
            clock,
            pause=pause,
            enable_trial=enable_trial if trial else None,
        )

    try:
        return hold(pk, port, q, held, [], clock, after_hold=move)
    finally:
        if changed:
            require(
                all(reading(pk, port, i, 40) == 0 for i in IDS),
                "CUT POWER. Torque off not verified before restoring limit",
            )
            set_elbow_cap(pk, port, LIMIT)
            log["elbow_limit_restored"] = LIMIT
            print("Elbow RAM limit restored and verified", LIMIT, flush=True)


def run(*, elbow_only=False, trial=False, after_reset=False):
    from scservo_sdk import PacketHandler, PortHandler

    from scripts.check_course_home import check_phone
    from so101.config import compose_run

    cv.setNumThreads(2)
    require(not after_reset or elbow_only, "New support is for isolated elbow motion only")
    validate()
    with ExitStack() as stack:
        pk, port = PacketHandler(0), PortHandler(PORT)
        require(port.setBaudRate(1_000_000), "Follower port unavailable")
        stack.callback(port.closePort)
        port.ser.write_timeout = 0.05
        q = preflight(pk, port)
        if elbow_only:
            check_elbow_path(q, after_reset=after_reset)
            print("Checking supported rest for ten seconds. Torque must remain off.", flush=True)
            observe_rest(pk, port, q)
        else:
            check_supported_pose(q)
        telemetry(pk, port)
        require(phone.cameras().count(DEVICE) == 1, "Need one wrist camera")
        top = phone.IPhone("iPhone Camera")
        stack.callback(top.close)
        reg = check_phone(top)
        wrist = phone.LocalVideo(DEVICE, 640, 480, "uyvy422")
        stack.callback(wrist.close)
        cameras = Cameras(top, wrist, reg, front_map(compose_run("lift_env").setup))
        require(check_pair(cameras) == (5, 5), "Need red aligned and visible in both views")
        model = LivePolicy(cameras, elbow_only=elbow_only)
        preview = model.predict(q)
        print("First target minus current ticks", (preview - q).tolist())
        panel = TrialButton() if trial else ElbowButton() if elbow_only else LiftButton()
        stack.callback(cv.destroyAllWindows)
        if not panel.wait():
            return
        current = preflight(pk, port)
        if elbow_only:
            check_elbow_path(current, after_reset=after_reset)
        require(np.max(abs(current - q)) <= 2, "Arm moved before start")
        require(check_pair(cameras) == (5, 5), "Cube visibility changed")
        log = {
            "start": current.tolist(),
            "samples": [],
            "elbow_only": elbow_only,
            "after_reset": after_reset,
        }

        def held():
            return panel.show("running") and panel.pressed

        with NamedTemporaryFile(
            "w", dir=SNAPSHOT.parent, prefix="mt01-v2-", suffix=".json", delete=False
        ) as report:
            print("Numeric report", report.name, flush=True)
            try:
                ok = supported_step(pk, port, model, current, preview, held, log, panel, trial=trial)
                log["reached"] = ok
            except BaseException as exc:
                log["fault"] = str(exc)
                print("Check stopped.", exc, flush=True)
                raise
            finally:
                try:
                    cv.destroyAllWindows()
                    verify(pk, port, json.loads(SNAPSHOT.read_text())["registers"])
                    log["torque_off"] = True
                    print("All torque off. Checking for settling.", flush=True)
                    log["after"] = []
                    for _ in range(100 if elbow_only else 16):
                        log["after"].append(positions(pk, port))
                        time.sleep(0.1)
                    print("Last torque-off reading", log["after"][-1])
                    log["post_release_range"] = np.ptp(log["after"], axis=0).tolist()
                    if max(log["post_release_range"]) > 4:
                        print("Arm moved after torque off. Check support.", flush=True)
                finally:
                    json.dump(log, report, indent=2)
        print("First target reached." if ok else "Released before completion.")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--elbow-check", action="store_true", help="Isolate the first elbow target at reset")
    mode.add_argument(
        "--elbow-check-150", action="store_true", help="One isolated test at elbow RAM cap 150"
    )
    parser.add_argument(
        "--after-shoulder-reset",
        action="store_true",
        help="17:59 verified support only. Requires 1 cm clearance below both tips and free upward travel.",
    )
    args = parser.parse_args()
    try:
        run(
            elbow_only=args.elbow_check or args.elbow_check_150,
            trial=args.elbow_check_150,
            after_reset=args.after_shoulder_reset,
        )
    except Exception as exc:
        raise SystemExit(f"Switch motor power off. Lift stopped. {exc}") from exc
