"""Operator-held MT-01 Lift. The default runs one target only.

Full mode checks course Reset under hold before handing control to Lift.
The default one-target diagnostic uses its original fixture and ramp.
No automatic start, return stroke, configuration routine or repeat.
Normal release after startup requests monitored position hold. Shutdown or
faults remove torque. A raised forearm can fall. Use independent support.
"""

import argparse
import hashlib
import json
import logging
import struct
import time
from contextlib import ExitStack
from pathlib import Path

import cv2 as cv
import numpy as np

from scripts import align_iphone as phone
from scripts.check_home_lift import (
    DEVICE,
    HOME_FIT,
    LENS,
    D,
    front_map,
    normalized,
    rectify,
)
from scripts.check_home_lift import home_correction as fitted_offset
from scripts.course_lift_reset import check_path
from scripts.home_motor_check import (
    BENCH,
    LIMIT,
    PORT,
    SPEED,
    Panel,
    check_feedback,
    read,
    reading,
    require,
)
from scripts.lift_episode import (
    CONTROL_HZ,
    HORIZON_S,
    LIFT,
    MAX_LAG,
    MAX_LEAD,
    STRIDE,
    LiftControl,
    check_workspace,
)
from scripts.lift_home import course_target_ticks, require_course_reset, validate
from scripts.lift_pause import LiftPause
from scripts.measure_follower import SNAPSHOT, positions, verify

START = np.array([2104, 1190, 2841, 2763, 2113, 2363])
LIFT_START = course_target_ticks()
START_TOLERANCE_TICKS = BENCH.start_ticks
LOW = np.array([-5, -7, -28, 14, -5, 1])
HIGH = np.array([5, 2, -16, 28, 6, 28])
IDS = range(1, 7)
ADAPTER = D.parent / "home-corrected.safetensors"


def home_correction(profile, ticks):
    return fitted_offset(profile, ticks, fit_path=HOME_FIT)


def read_rest(pk, port):
    ref = json.loads(SNAPSHOT.read_text())["registers"]
    verify(pk, port, ref)
    before = positions(pk, port)
    for i in IDS:
        require(reading(pk, port, i, 44, 2) == 0, "Unexpected goal time")
        require(reading(pk, port, i, 46, 2) in (0, SPEED), "Unexpected speed")
        require(reading(pk, port, i, 48, 2) in (1000, LIMIT), "Unexpected torque cap")
        require(abs(check_feedback(pk, port, i) - before[i - 1]) <= BENCH.drift_ticks, "Joint moving")
    q = np.array(positions(pk, port))
    require(np.max(abs(q - before)) <= BENCH.drift_ticks, "Arm moved during preflight")
    return q


def preflight(pk, port, *, full=False):
    q = read_rest(pk, port)
    if full:
        validate()
        check_workspace(require_course_reset(q))
    else:
        require(np.max(abs(q - START)) <= START_TOLERANCE_TICKS, "Outside recorded starting pose")
    return q


def reset_preflight(pk, port, report):
    """Only read registers and plan. No movement or activation of the control panel."""
    start = read_rest(pk, port)
    report.update(
        before=start.tolist(),
        startup_hold_ticks=start.tolist(),
        course_reset_ticks=course_target_ticks().tolist(),
    )
    path = check_path(start, report)
    report.update(planned_reset_steps=len(path) - 1, planned_reset_end=path[-1].tolist())
    return start


def target(start, state, prediction, decoder, span, *, full=False):
    valid_shapes = ((STRIDE, 6), (30, 6)) if full else ((30, 6),)
    require(prediction.shape in valid_shapes and np.isfinite(prediction).all(), "Invalid action")
    require(np.all(prediction[:5, 5] < 0), "Policy wants to close")
    # Use the network's first absolute arm target and the release's open decoder.
    delta = np.rint((prediction[0, :5] - state[:5]) * (4095 / 360))
    if full:
        # Full mode screens the initial intent. A proposal a little beyond the
        # first movement envelope can be shortened, never enlarged or reversed.
        require(np.all(abs(prediction[0, :5] - state[:5]) <= [3, 4, 4, 3, 3]), "Outside policy slew")
        require(abs(delta[2] + delta[3]) <= LIFT.balance_ticks, "Unbalanced hinge movement")
        delta = np.clip(delta, np.minimum(LOW[:5], 0), np.maximum(HIGH[:5], 0))
    opening = decoder.target(state[5], state[5], close=False, step=0)
    require(0 < opening - state[5] <= 10.01 and span == 1343, "Unexpected gripper request")
    change = np.r_[delta, min(28, round((opening - state[5]) * span / 100))]
    require(np.all((LOW <= change) & (change <= HIGH)), "Outside reviewed motion")
    require(abs(change[2] + change[3]) <= LIFT.balance_ticks, "Unbalanced hinge movement")
    return start + change.astype(int)


def write(pk, port, i, reg, data, *, hold_at=None):
    require(i in IDS, "Unknown ID")
    if reg == 42 and len(data) == 6:
        goal, delay, speed = struct.unpack("<HHH", data)
        # A full session starts by holding the measured encoders. Never jump
        # to a nominal home or reuse a stale goal to engage torque.
        allowed = goal == hold_at[i - 1] if hold_at is not None else abs(goal - START[i - 1]) <= 33
        require(allowed and delay == 0 and speed == SPEED, "Rejected goal")
    elif not (
        (reg == 48 and data == struct.pack("<H", LIMIT)) or (reg == 40 and data in (b"\x00", b"\x01"))
    ):
        raise ValueError("Disallowed register")
    status, error = pk.writeTxRx(port, i, reg, len(data), list(data))
    if status or error:
        raise OSError(f"Write failed on ID {i} at {reg}")


def off(pk, port):
    pending = set(IDS)
    for _ in range(3):
        for i in sorted(pending):
            try:
                write(pk, port, i, 40, b"\x00")
            except Exception:
                logging.getLogger(__name__).exception("Retrying torque-off verification on ID %d", i)
        for i in sorted(pending):
            try:
                if reading(pk, port, i, 40) == 0:
                    pending.remove(i)
            except Exception:
                logging.getLogger(__name__).exception("Retrying torque-off verification on ID %d", i)
        if not pending:
            return
    raise RuntimeError(f"CUT MOTOR POWER. Could not confirm torque off on {pending}")


def goal_bytes(q):
    return struct.pack("<HHH", int(q), 0, SPEED)


def postflight(pk, port, ref, report):
    """Observe settling after torque release. No goals, torque or configuration writes."""
    if report.get("mode") != "full" or not report["steps"]:
        time.sleep(0.25)
        report["after"] = positions(pk, port)
        verify(pk, port, ref)
        report["all_torque_off"] = True
        return
    # A single immediate sample missed the forearm drop during the elbow check.
    initial = np.asarray(report["steps"][-1][7:13])
    samples = report["after_release"] = []
    start = time.monotonic()
    for index in range(16):
        if index:
            time.sleep(0.1)
        q = positions(pk, port)
        samples.append([round(time.monotonic() - start, 4), *q])
    report["after"] = q
    report["peak_change_after_stop_ticks"] = (
        abs(np.array(samples)[:, 1:] - initial).max(axis=0).astype(int).tolist()
    )
    verify(pk, port, ref)
    report["all_torque_off"] = True


def check_deadline(elapsed, log):
    if elapsed < BENCH.short_trial_s:
        return
    if log:
        row = log[-1]
        lag = np.abs(np.subtract(row[1:7], row[7:13]))
        index = int(np.argmax(lag))
        raise RuntimeError(
            f"Trial timed out. Largest tracking error on ID {index + 1} was {lag[index]} ticks"
        )
    raise RuntimeError("Trial timed out before first position sample")


class OperatorReleased(Exception):
    pass


def reset_under_hold(pk, port, path, goal, episode, pause, held, log, t0, clock):
    """Stay on the verified session. The caller owns normal hold and fault shutdown."""
    monitor = LiftControl(None, episode.profile, goal, path[-1])
    index = 0
    last = next_step = clock()
    settled = None
    while True:
        if not held():
            raise OperatorReleased
        now = clock()
        require(now - last < LIFT.heartbeat_s and now - t0 < HORIZON_S, "Reset timeout")
        last = now
        episode.check_cameras()
        actual = pause.sample(pk, port, goal)
        monitor.goal = goal.copy()
        monitor.observe(actual, now)
        log.append([round(now - t0, 4), *goal.tolist(), *actual.tolist()])
        if index == len(path) - 1:
            if np.max(abs(actual - goal)) <= 2:
                settled = now if settled is None else settled
                if now - settled >= 0.12:
                    check_workspace(require_course_reset(actual))
                    # The first camera pair must be newer than the final settle.
                    episode.stamps = (settled, settled)
                    return actual
            else:
                settled = None
            continue
        wanted = path[index + 1]
        if now < next_step or np.max(abs(wanted - actual)) > MAX_LEAD:
            continue
        require(np.max(abs(wanted - goal)) <= 1, "Discontinuous Reset")
        for j in np.flatnonzero(wanted != goal):
            if not held():
                raise OperatorReleased
            require(clock() - now < LIFT.write_s, "Reset command expired")
            status, error = pk.writeTxRx(port, int(j + 1), 42, 6, list(goal_bytes(wanted[j])))
            require(status == error == 0, f"Reset acknowledgement failed on ID {j + 1}")
            goal[j] = wanted[j]
        index += 1
        next_step = clock() + 1 / CONTROL_HZ


def run_once(pk, port, start, end, held, log, clock=time.monotonic, *, episode=None, pause=None):
    # With a reset, the first policy target can only be computed after the
    # actual arm has settled. Never carry a pre-reset prediction into Lift.
    path = None
    if end is None:
        require(episode is not None and pause is not None, "Missing supervised Lift session")
        path = check_path(start, episode.report)
    elif episode is not None:
        validate()
        check_workspace(require_course_reset(start))
    else:
        require(np.max(abs(start - START)) <= START_TOLERANCE_TICKS, "Wrong starting pose")
    if end is not None:
        require(start.shape == end.shape == (6,), "Wrong starting pose")
        change = end - start
        require(
            np.all((LOW <= change) & (change <= HIGH)) and abs(change[2] + change[3]) <= LIFT.balance_ticks,
            "Target rejected",
        )
    if not held():
        return "cancelled"
    t0 = clock()
    last = t0
    ready = False

    def finish(result, sent):
        if pause is not None:
            pause(pk, port, sent, MAX_LAG)
        return result

    def guard():
        nonlocal last
        now = clock()
        require(now - last < LIFT.heartbeat_s, "Response timeout")
        check_deadline(now - t0, log)
        last = now
        if not held():
            raise OperatorReleased
        if episode is not None:
            episode.check_cameras()
        checked = clock()
        require(checked - now < BENCH.short_update_s, "Window stalled")
        check_deadline(checked - t0, log)

    try:
        # Never enable with stale or zero goals. Even a goal write may energize a servo.
        for i in IDS:
            require(reading(pk, port, i, 40) == 0, "Unexpected torque")
            write(pk, port, i, 48, struct.pack("<H", LIMIT))
            require(reading(pk, port, i, 48, 2) == LIMIT, "Torque cap mismatch")
        guard()
        for i, q in enumerate(start, 1):
            require(abs(check_feedback(pk, port, i) - q) <= BENCH.drift_ticks, "Drift before hold")
            guard()
            write(pk, port, i, 42, goal_bytes(q), hold_at=start if episode is not None else None)
            config = read(pk, port, i, 40, 10)
            require(
                config[0] in (0, 1) and config[2:] == goal_bytes(q) + struct.pack("<H", LIMIT),
                "Hold readback",
            )
            if config[0] == 0:
                guard()
                require(abs(check_feedback(pk, port, i) - q) <= BENCH.drift_ticks, "Drift before enable")
                write(pk, port, i, 40, b"\x01")
        goal = start.copy()
        step = 0
        next_step = clock() + 0.12
        while True:
            guard()
            measured = []
            for i, g in enumerate(goal, 1):
                config = read(pk, port, i, 40, 10)
                require(
                    config[0] == 1 and config[2:] == goal_bytes(g) + struct.pack("<H", LIMIT),
                    "Setting changed",
                )
                measured.append(check_feedback(pk, port, i))
            if episode is not None:
                episode.sample_elbow(pk, port, clock() - t0)
            actual = np.array(measured)
            log.append([round(clock() - t0, 4), *goal.tolist(), *measured])
            lag = abs(goal - actual)
            require(np.max(lag) <= LIFT.lag_ticks and np.max(abs(actual - start)) <= 32, "Tracking error")
            require(
                np.all((actual >= np.minimum(start, goal) - 5) & (actual <= np.maximum(start, goal) + 5)),
                "Unexpected motion",
            )
            ready = True
            # Full mode hands over at the measured hold, before any ramp writes.
            # The first prediction limits initial travel while the policy replans.
            if episode is not None:
                require(np.max(lag) <= LIFT.startup_ticks, "Drift during initial hold")
                if clock() < next_step:
                    continue
                guard()
                if path is not None:
                    actual = reset_under_hold(pk, port, path, goal, episode, pause, held, log, t0, clock)
                    episode.report.update(
                        reset_steps=len(path) - 1, reset_goal=goal.tolist(), after_reset=actual.tolist()
                    )
                    if not held():
                        raise OperatorReleased
                    result = episode.follow(pk, port, goal, None, held, log, t0, clock, screen=target)
                    return finish(result, episode.sent_goal)
                check_workspace(require_course_reset(actual))
                result = episode.follow(pk, port, start, end, held, log, t0, clock)
                return finish(result, episode.sent_goal)
            if step == 14 and np.max(lag) <= LIFT.startup_ticks:
                return finish("first target reached", goal)
            if step == 14 or clock() < next_step or np.max(lag) > LIFT.stall_ticks:
                continue
            guard()
            step += 1
            new = start + np.rint(change * step / 14).astype(int)
            require(np.max(abs(new - goal)) <= 2, "Step too large")
            for i in (3, 4, 2, 1, 5, 6):
                if new[i - 1] != goal[i - 1]:
                    require(clock() - last < BENCH.short_update_s, "Write time exceeded")
                    write(pk, port, i, 42, goal_bytes(new[i - 1]))
            goal = new
            next_step = clock() + 0.05
    except OperatorReleased:
        return finish("interrupted", goal) if ready else "interrupted"
    finally:
        off(pk, port)


class StartPanel(Panel):
    def __init__(self, *, full=False):
        self.full = full
        self.window = "SO-101    /    Supervised Lift"
        self.pressed = self.stop = self.emergency = False
        self.last = self.started = None
        cv.namedWindow(self.window, cv.WINDOW_AUTOSIZE)
        cv.setMouseCallback(self.window, self.mouse)

    def show(self, phase):
        if self.last != phase:
            self.last = phase
            im = np.full((348, 640, 3), (37, 31, 25), np.uint8)

            def label(s, pos, scale=0.59, color=(238, 240, 240), weight=1):
                cv.putText(im, s, pos, cv.FONT_HERSHEY_SIMPLEX, scale, color, weight, cv.LINE_AA)

            title = (
                f"MT-01    /    RESET + LIFT    /    {HORIZON_S:g} s EACH"
                if self.full
                else "MT-01     /     LIFT      /      ONE TARGET ONLY"
            )
            label(title, (35, 39), 0.64, (224, 209, 127), 2)
            label("Release to hold position", (35, 88), 0.94, (255, 255, 255), 2)
            label("Torque stays on in hold. Keep the physical cutoff ready.", (35, 129), 0.57)
            note = (
                "Only hold with support in place. Arm or cube can drop."
                if self.full
                else "Use a catch. Arm can drop if torque cuts."
            )
            label(note, (35, 158), 0.56)
            cv.rectangle(
                im, (35, 195), (605, 283), (123, 220, 133) if phase == "ready" else (87, 189, 249), -1
            )
            text = {"ready": "HOLD TO TRY LIFT", "wait": "KEEP HOLDING", "run": "FIRST TARGET"}[phase]
            if self.full:
                text = {"ready": "HOLD FOR RESET + LIFT", "wait": "KEEP HOLDING", "run": "RELEASE TO HOLD"}[
                    phase
                ]
            width = cv.getTextSize(text, cv.FONT_HERSHEY_SIMPLEX, 0.9, 2)[0][0]
            label(text, ((640 - width) // 2, 248), 0.9, (38, 32, 21), 2)
            label("Esc, Q, close, fault or incomplete start turns torque off.", (35, 321), 0.55)
            cv.imshow(self.window, im)
        key = cv.waitKey(7) & 255
        if key in (27, ord("q")) or cv.getWindowProperty(self.window, cv.WND_PROP_VISIBLE) < 1:
            self.stop = self.emergency = True
        return not self.stop

    def holding(self):
        return self.show("run") and self.pressed


def main():
    import torch
    from scservo_sdk import PacketHandler, PortHandler

    from scripts.check_mt01_stack_inputs import color_region, load_model
    from scripts.finetune_mt01_wrist import adapted
    from scripts.mt01_wrist_rollout import MODEL, decoder, resized
    from so101.config import compose_run

    parser = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    parser.add_argument(
        "--full",
        action="store_true",
        help="One supervised course Reset and Lift in a single torque session",
    )
    parser.add_argument("--fitted", action="store_true", help="Use home_right fitted angles with --full")
    parser.add_argument(
        "--check-only",
        action="store_true",
        help="Read sensors and preview --full inference without motor writes",
    )
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    if (args.fitted or args.check_only) and not args.full:
        parser.error("--fitted and --check-only require --full")
    cv.setNumThreads(2)
    torch.set_num_threads(3)
    require(
        hashlib.sha256(ADAPTER.read_bytes()).hexdigest()
        == "f20dbd197d3021116ece1be419997e5c9675b63074061b62440408014bb3184d",
        "Adapter mismatch",
    )
    policy = adapted(load_model(MODEL), ADAPTER)
    grip = decoder(MODEL)()
    grid = front_map(compose_run("lift_env").setup)
    lens = json.loads(LENS.read_text())
    profile = json.loads((D / "installed-home-right.json").read_text())
    limits = profile["gripper"]
    ref = json.loads(SNAPSHOT.read_text())["registers"]
    for name, joint in profile.items():
        require(
            all(joint[k] == ref[name][k] for k in ("id", "range_max", "range_min", "homing_offset"))
            and joint["drive_mode"] == 0,
            "Profile mismatch",
        )
    report = {"steps": [], "state": "cancelled", "model": "MT-01 home-corrected", "targets_requested": 0}
    report["mode"] = "full" if args.full else "first target"
    report.update(check_only=args.check_only, fitted=args.fitted)
    with args.out.open("x") as stream, ExitStack() as stack:
        pk, port = PacketHandler(0), PortHandler(PORT)
        require(port.setBaudRate(1000000), "USB unavailable")
        stack.callback(port.closePort)
        try:
            initial = reset_preflight(pk, port, report) if args.full else preflight(pk, port)
            print("Starting position", initial, flush=True)
            correction = home_correction(profile, initial) if args.fitted else None
            if correction is not None:
                print("Home policy offsets in degrees", correction[:5].round(3), flush=True)
            require(phone.cameras().count(DEVICE) == 1, "Wrist camera missing or ambiguous")
            top = phone.IPhone("iPhone Camera")
            stack.callback(top.close)
            hand = phone.LocalVideo(DEVICE, 640, 480, "uyvy422")
            stack.callback(hand.close)
            if args.full:
                from scripts.check_course_home import Cameras, check_pair, check_phone
                from scripts.lift_episode import LiftEpisode

                reg = check_phone(top)
                cameras = Cameras(top, hand, reg, grid)
                require(check_pair(cameras) == (5, 5), "Cube or wrist visibility failed before Reset")
                # Warm up on current inputs without creating any actuator target
                # or carrying the pre-Reset observation into the policy history.
                inputs = (policy, grip, profile, grid, lens, top, hand, reg)
                warmup = LiftEpisode(*inputs, {}, correction=correction)
                prediction = warmup.predict(normalized(profile, initial))
                if args.check_only:
                    require(np.max(abs(initial - read_rest(pk, port))) <= 2, "Pose shifted during preview")
                    report.update(
                        state="Read-only preview complete. No motor commands sent.",
                        policy_angle_offset_deg=warmup.report["policy_angle_offset_deg"],
                        preview_arm_deg=prediction[0, :5].tolist(),
                        preview_close_logit=float(prediction[0, 5]),
                    )
                    return
                episode = LiftEpisode(*inputs, report, correction=correction)
                episode.cube_grid = phone.plane_map(14.5, reg.calibration)
            else:
                from scripts.phone_reseat import ShelfTape
                reg = ShelfTape()
                deadline = time.monotonic() + 14
                last = 0
                while not reg.valid:
                    require(time.monotonic() < deadline, "No registered camera pair")
                    time.sleep(0.025)
                    if top.latest and hand.latest and top.latest[0] > last:
                        last, im = top.latest
                        reg.update(im, last)
            panel = StartPanel(full=args.full)
            stack.callback(cv.destroyAllWindows)
            print("Waiting for local hold", flush=True)
            if not panel.wait():
                return
            if args.full:
                start = reset_preflight(pk, port, report)
                require(np.max(abs(start - initial)) <= 2, "Pose shifted before Reset")
                require(check_pair(cameras) == (5, 5), "Cube or wrist visibility changed")
                require(np.max(abs(start - positions(pk, port))) <= 2, "Arm moved before Reset")
                if panel.holding():
                    report["state"] = run_once(
                        pk,
                        port,
                        start,
                        None,
                        panel.holding,
                        report["steps"],
                        episode=episode,
                        pause=LiftPause(panel, profile, report),
                    )
                return
            start = preflight(pk, port)
            a, b = top.latest, hand.latest
            stamp = min(a[0], b[0])
            require(abs(a[0] - b[0]) < LIFT.camera_skew_s and time.monotonic() - stamp < BENCH.pair_age_s, "Stale camera pair")
            reg.update(a[1], a[0])
            require(reg.valid, "Phone registration lost")
            rgb = [cv.cvtColor(im, cv.COLOR_BGR2RGB) for im in (reg.warp(a[1], grid), rectify(b[1], lens))]
            for frame, expected in zip(rgb, [(116, 247), (436, 242)], strict=True):
                _area, point = color_region(frame, "red")
                require(
                    point is not None and np.linalg.norm(point - expected) < 12, "Red cube or camera moved"
                )
            q = normalized(profile, start)
            batch = torch.from_numpy(np.stack([resized(im) for im in rgb]))[None, None].repeat(
                1, 4, 1, 1, 1, 1
            )
            states = torch.tensor([*q, 0.0], dtype=torch.float32).reshape(1, 1, 1, 7).repeat(1, 4, 1, 1)
            with torch.inference_mode():
                pred = policy(batch, states, torch.tensor([0]))[0][0, :, 0].numpy()
            end = target(start, q, pred, grip, limits["range_max"] - limits["range_min"])
            report.update(before=start.tolist(), target=end.tolist(), first_prediction=pred[0].tolist())
            require(np.max(abs(start - positions(pk, port))) <= 2, "Arm moved before start")
            require(time.monotonic() - stamp < 0.35, "Prediction expired")
            if panel.holding():
                report["targets_requested"] = 1
                report["policy_calls"] = 1
                report["state"] = run_once(
                    pk,
                    port,
                    start,
                    end,
                    panel.holding,
                    report["steps"],
                    pause=LiftPause(panel, profile, report),
                )
        except BaseException as exc:
            report["state"] = str(exc)
            raise
        finally:
            try:
                postflight(pk, port, ref, report)
            finally:
                json.dump(report, stream, allow_nan=False, indent=2)
                stream.write("\n")
                print(
                    {
                        k: v
                        for k, v in report.items()
                        if k not in ("steps", "elbow_feedback", "decisions", "after_release")
                    },
                    flush=True,
                )


if __name__ == "__main__":
    main()
