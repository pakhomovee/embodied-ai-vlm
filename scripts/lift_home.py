"""Full course Lift home pose. Virtual reset or read-only home follower display."""

import argparse
import json
import time
from pathlib import Path

import cv2 as cv
import numpy as np

from scripts.check_course_home import ROOT, Controller
from scripts.check_home_lift import estimated_angle_difference
from scripts.check_side_pose import hinge_points
from scripts.follower_ranges import normalized
from scripts.home_motor_check import LIMITS, PORT
from scripts.lift_reset_path import clearance, staged
from scripts.measure_follower import (
    JOINTS,
    SNAPSHOT,
    START_MARGIN_TICKS,
    positions,
    verify,
)
from scripts.verify_follower_pose import ARM, transform

CONFIG = json.loads((ROOT / "configs/lift_home_right.json").read_text())
PROFILE = json.loads((SNAPSHOT.parent / "installed-home-right.json").read_text())
GOAL = np.array(CONFIG["target"])
STAGED = np.array(CONFIG["staged_target"])
SAVED = [2059, 1391, 2725, 2750, 2091, 2381]  # 16:51 mt01-step-5d5biZ, before any write
# Supported hold and post-release readback at 17:30, 15 December.
RESET_REST = np.array([2219, 1023, 2853, 2821, 2139, 2380])
SUPPORTED = normalized(PROFILE, RESET_REST)
TOL = np.array(LIMITS.console.reset_tolerance)
START_TOL = np.array(LIMITS.console.home_tolerance)
NAMES = ["Base rotation", "Shoulder", "Elbow", "Wrist bend", "Wrist roll", "Jaw opening"]
WINDOW = "SO-101    /    Full Lift home    /    Read only"
TEAL, AMBER, TEXT, MUTED = (167, 224, 87), (94, 183, 255), (247, 245, 240), (192, 174, 152)


def course_target_ticks():
    """Encode the course's degree/percent Lift goal with the home_right calibration."""
    import robot_console as console

    pose = console.TASKS["lift"].homes["right_arm"]
    ticks = []
    for name, value in zip(JOINTS, pose, strict=True):
        joint = PROFILE[name]
        lo, hi = joint["range_min"], joint["range_max"]
        raw = lo + value * (hi - lo) / 100 if name == "gripper" else (lo + hi) / 2 + value * 4095 / 360
        if joint["drive_mode"] != 0 or not lo <= raw <= hi:
            raise ValueError(f"{name} cannot represent the course Lift pose")
        ticks.append(int(raw))  # Match the installed follower's register conversion.
    return np.array(ticks)


def validate():
    import robot_console as console

    expected = console.TASKS["lift"].homes["right_arm"]
    if (
        CONFIG["task"] != "lift"
        or CONFIG["calibration_id"] != "home_right"
        or CONFIG["units"] != ["deg"] * 5 + ["percent"]
        or CONFIG["joints"] != list(JOINTS)
        or tuple(JOINTS) != tuple(console.JOINTS)
        or not np.array_equal(expected, GOAL)
        or not np.array_equal(course_target_ticks(), CONFIG["target_ticks"])
        or not np.array_equal(TOL, console.RESET_TOLERANCE)
        or not np.array_equal(START_TOL, console.HOME_TOLERANCE)
    ):
        raise ValueError("Lift reference changed. Check the course configuration.")
    ref = json.loads(SNAPSHOT.read_text())["registers"]
    for i, name in enumerate(JOINTS):
        joint = PROFILE[name]
        if any(joint[k] != ref[name][k] for k in ("id", "range_min", "range_max", "homing_offset")):
            raise ValueError(f"{name} profile mismatch")
        lo, hi = joint["range_min"], joint["range_max"]
        for goal, field in ((GOAL, "target_ticks"), (STAGED, "staged_ticks")):
            raw = (lo + hi) / 2 + goal[i] * 4095 / 360 if i < 5 else lo + goal[i] * (hi - lo) / 100
            if not lo <= raw <= hi or int(raw) != CONFIG[field][i]:
                raise ValueError(f"{name} conversion differs from home_right")
    if not classify(STAGED)[0].all() or not classify(normalized(PROFILE, CONFIG["staged_ticks"]))[0].all():
        raise ValueError("Staged home outside strict reset tolerance")
    return ref


def require_course_reset(ticks):
    """Accept the measured course Reset band, including off-center valid poses."""
    ticks = np.asarray(ticks)
    if ticks.shape != (6,) or not np.issubdtype(ticks.dtype, np.integer):
        raise ValueError("Expected six integer encoder readings")
    problem = outside_limits(ticks) or near_limit(ticks)
    if problem:
        raise RuntimeError(problem)
    state = normalized(PROFILE, ticks)
    reset, start = classify(state)
    if not (reset & start).all():
        missing = [name for name, ok in zip(JOINTS, reset & start, strict=True) if not ok]
        raise RuntimeError("Outside strict course Reset for " + ", ".join(missing))
    return state


def classify(q):
    q = np.asarray(q)
    if q.shape != (6,) or not np.isfinite(q).all():
        raise ValueError("Invalid six-joint reading")
    diff = np.abs(GOAL - q)
    return diff <= TOL, diff <= START_TOL


def geometry(states):
    fit = json.loads((SNAPSHOT.parent / "anchored/fit.json").read_text())
    return clearance(states, estimated_angle_difference(PROFILE, SAVED, fit))


def rehearsal():
    """Rehearse the two stages in calibrated encoder units. Never connect to the robot."""
    import robot_console as console

    start = normalized(PROFILE, SAVED)
    end = normalized(PROFILE, CONFIG["staged_ticks"])
    path = staged(start, end, console.RESET_STEP)
    if not classify(path[-1])[0].all():
        raise ValueError("Staged path does not reach Lift reset")
    estimates = geometry(path)
    if any(v["min_mm"] <= 0 for v in estimates.values()):
        raise ValueError(f"Possible table contact in staged path {estimates}")
    return {
        "source": "Staged kinematic simulation only",
        "initial_ticks": SAVED,
        "final": path[-1].tolist(),
        "reset_matches": int(classify(path[-1])[0].sum()),
        "jaw_clearance": estimates,
        "physical_commands": 0,
    }


def simulate(ticks):
    """Run the actual course Reset on its virtual follower only. No live port option."""
    import robot_console as console
    from console_simulation import ConsoleSimulation

    sim = ConsoleSimulation(ROOT / "guidance/track1_robot_console/data/eai")
    ctrl = Controller({}, {}, simulation=sim, normalized=False)
    ctrl.set_simulation_task("lift")
    virtual = sim.followers["right_arm"]
    virtual.positions = {
        f"{j}.pos": float(v) for j, v in zip(JOINTS, normalized(PROFILE, ticks), strict=True)
    }
    states = []
    original = virtual.send_action

    def trace(action):
        out = original(action)
        states.append([virtual.positions[f"{name}.pos"] for name in JOINTS])
        return out

    virtual.send_action = trace
    ctrl.execute("home", "lift")
    final = np.array(states[-1])
    if not classify(final)[0].all():
        raise RuntimeError("Virtual reset did not reach strict course tolerance")
    return {
        "source": "Course VirtualFollower only",
        "initial_ticks": list(ticks),
        "final": final.tolist(),
        "target": GOAL.tolist(),
        "jaw_clearance": geometry(states),
        "simulated_commands": len(states),
        "physical_commands": 0,
        "start_tolerance": console.HOME_TOLERANCE.tolist(),
    }


def supported_matches(ticks):
    q = normalized(PROFILE, ticks)
    return (abs(np.asarray(ticks) - RESET_REST) <= 2) & classify(q)[0]


def outside_limits(ticks):
    for label, name, tick in zip(NAMES, JOINTS, ticks, strict=True):
        joint = PROFILE[name]
        lo, hi = joint["range_min"], joint["range_max"]
        if not lo <= tick <= hi:
            return f"{label} at {tick} ticks outside {lo} to {hi}"
    return None


def near_limit(ticks):
    for label, name, tick in zip(NAMES, JOINTS, ticks, strict=True):
        joint = PROFILE[name]
        lo, hi = joint["range_min"], joint["range_max"]
        distance = min(tick - lo, hi - tick)
        if distance <= START_MARGIN_TICKS:
            side = "lower" if tick - lo <= hi - tick else "upper"
            return f"{label} at {tick}. Distance to {side} limit {distance} ticks."
    return None


def reset_ranges():
    """Inclusive encoder intervals for v2 Lift. No matching a historical pose."""
    ranges = []
    for i, name in enumerate(JOINTS):
        joint = PROFILE[name]
        lo, hi = joint["range_min"], joint["range_max"]
        zero, scale = (lo, (hi - lo) / 100) if name == "gripper" else ((lo + hi) / 2, 4095 / 360)
        a = int(np.ceil(zero + (GOAL[i] - TOL[i]) * scale))
        b = int(np.floor(zero + (GOAL[i] + TOL[i]) * scale))
        ranges.append((max(lo, a), min(hi, b)))
    return ranges


def forearm_descent(ticks):
    """Signed vertical drops in mm, not a collision or support-height measurement.

    Base yaw leaves height unchanged. Joints downstream of the wrist bend
    axis cannot move either hinge, so only two encoder axes need enumeration.
    """
    state = normalized(PROFILE, ticks)
    if outside_limits(ticks):
        raise ValueError("Outside calibrated travel")
    bounds = reset_ranges()[1:3]
    candidates = []
    for shoulder in range(bounds[0][0], bounds[0][1] + 1):
        for elbow in range(bounds[1][0], bounds[1][1] + 1):
            candidate = [ticks[0], shoulder, elbow, *ticks[3:]]
            candidates.append(normalized(PROFILE, candidate)[1:3])
    fit = json.loads((SNAPSHOT.parent / "anchored/fit.json").read_text())
    bias = estimated_angle_difference(PROFILE, ticks, fit)[1:3]
    report = {"shoulder_elbow_pairs": len(candidates), "hinges": ["elbow", "wrist"]}
    for key, offset in (("console", np.zeros(2)), ("fitted", bias)):
        current = hinge_points(*(state[1:3] + offset))[1:, 1]
        nominal = hinge_points(*(GOAL[1:3] + offset))[1:, 1]
        drops = np.array([current - hinge_points(*(q + offset))[1:, 1] for q in candidates])
        report[key] = {
            "nominal_drop_mm": (current - nominal).round(2).tolist(),
            "minimum_drop_mm": drops.min(axis=0).round(2).tolist(),
            "maximum_drop_mm": drops.max(axis=0).round(2).tolist(),
        }
    return report


def display(q, source, target=STAGED, *, ticks=None, snapshot=False):
    within, accepted = classify(q)
    supported = target is SUPPORTED
    show_ranges = supported and not snapshot
    indicators = supported_matches(ticks) if supported and snapshot else within
    im = np.full((640, 1160, 3), (37, 27, 19), np.uint8)

    def text(s, x, y, scale=0.62, c=TEXT, w=1):
        cv.putText(im, s, (x, y), cv.FONT_HERSHEY_DUPLEX, scale, c, w, cv.LINE_AA)

    outside = outside_limits(ticks) if ticks is not None else None
    issue = outside or (near_limit(ticks) if ticks is not None else None)
    if issue:
        # Never draw an extrapolated pose or suggest travel for invalid readings.
        title = "OUTSIDE CALIBRATION" if outside else "NEAR JOINT LIMIT"
        text(f"SO-101    /    {title}", 32, 58, 0.96, AMBER, 2)
        text(source, 746, 58, 0.62, AMBER)
        text(issue, 32, 130, 0.84)
        for i, (name, value) in enumerate(zip(NAMES, ticks, strict=True)):
            text(name, 34, 207 + i * 52)
            text(f"{value} ticks", 330, 207 + i * 52)
        text("Keep motor power off. Do not start Reset or Run.", 32, 563, 0.75, AMBER)
        text("Read only. Q closes the window.", 32, 612, 0.59, MUTED)
        return im

    text("SO-101    /    LIFT HOME", 32, 50, 0.97, TEAL, 2)
    text(source, 705, 48, 0.65, AMBER)
    text("Side view    /    approximate", 30, 112, 0.65, MUTED)

    def arm(angles, color, width):
        t = transform(np.eye(3), [22.36485, 0, 2.4])
        coords = [[61.2, 0]]
        for (fixed, axis), angle in zip(ARM, np.deg2rad(angles[:5]), strict=True):
            t = t @ fixed
            t[:3, :3] = t[:3, :3] @ cv.Rodrigues(axis * angle)[0]
            coords.append(t[[0, 2], 3])
        coords.append((t @ [-11.11, 3.09, -102.2, 1.0])[[0, 2]])
        pts = np.rint(np.array(coords) * [1.42, -1.42] + [104, 480]).astype(np.int32)
        cv.polylines(im, [pts], False, color, width, cv.LINE_AA)
        for pt in pts[1:-1]:
            cv.circle(im, pt, 7, color, -1, cv.LINE_AA)
            cv.circle(im, pt, 3, (37, 27, 19), -1, cv.LINE_AA)

    cv.line(im, (28, 481), (419, 481), MUTED, 2)
    color = TEAL if show_ranges and within.all() else AMBER
    arm(q, color, 5)
    text("Measured", 53, 523, 0.63, color)
    if show_ranges:
        ranges = reset_ranges()
        columns = ("NOW", "RESET LOW", "RESET HIGH")
    else:
        arm(target, TEAL, 3)
        label = "Verified hold" if supported else "Staged target" if target is STAGED else "Course target"
        text(label, 218, 523, 0.63, TEAL)
        columns = ("SETTLED", "HOLD", "HOLD - SETTLED") if snapshot else ("NOW", "TARGET", "CHANGE")
    for x, s in zip((454, 665, 815, 957), ("JOINT", *columns), strict=True):
        text(s, x, 111, 0.54, MUTED)
    for i, (name, actual, goal) in enumerate(zip(NAMES, q, target, strict=True)):
        y = 160 + 61 * i
        c = TEAL if indicators[i] else AMBER
        if supported:
            actual, goal = ticks[i], RESET_REST[i]
        cv.circle(im, (460, y - 6), 6, c, -1, cv.LINE_AA)
        text(f"{i + 1}   {name}", 478, y, 0.57)
        decimals = 0 if supported else 2
        text(f"{actual:7.{decimals}f}", 660, y, 0.62)
        if show_ranges:
            lo, hi = ranges[i]
            text(f"{lo:7d}", 809, y, 0.62, c)
            text(f"{hi:7d}", 962, y, 0.62, c)
        else:
            text(f"{goal:7.{decimals}f}", 809, y, 0.62, TEAL)
            text(f"{goal - actual:+7.{decimals}f}", 962, y, 0.62, c)
        cv.line(im, (454, y + 18), (1116, y + 18), (65, 53, 43), 1)
    text(
        "Encoder ticks. Teal marks a match." if supported else "Angles in degrees. Jaw opening in percent.",
        458,
        527,
        0.57,
        MUTED,
    )
    status = (
        f"Verified hold   {indicators.sum()}/6"
        if supported and snapshot
        else f"Lift start range   {accepted.sum()}/6"
    )
    text(
        f"Course reset range   {within.sum()}/6       {status}",
        32,
        585,
        0.69,
        TEAL if indicators.all() else TEXT,
    )
    text(
        "Saved readings only. Keep motor power off. The drawing cannot verify table clearance."
        if snapshot
        else "Read only. No exact match needed. This cannot verify physical support. Q closes the window."
        if supported
        else "Read only. Stop at contact or resistance. C switches target. Q closes the window.",
        32,
        619,
        0.55,
        MUTED,
    )
    return im


def live(ref, *, supported=False):
    from scservo_sdk import PacketHandler, PortHandler

    port = PortHandler(PORT)
    packet = PacketHandler(0)
    try:
        if not port.setBaudRate(1_000_000):
            raise OSError("Home USB port unavailable")
        verify(packet, port, ref)
        cv.namedWindow(WINDOW, cv.WINDOW_AUTOSIZE)
        target = SUPPORTED if supported else STAGED
        end = time.monotonic() + 180
        while time.monotonic() < end:
            since = time.monotonic()
            ticks = positions(packet, port)
            if time.monotonic() - since > 0.15:
                raise RuntimeError("Stale position reading")
            issue = outside_limits(ticks)
            if issue and not supported:
                raise RuntimeError(issue)
            cv.imshow(
                WINDOW, display(normalized(PROFILE, ticks), "LIVE    /    TORQUE OFF", target, ticks=ticks)
            )
            key = cv.waitKey(40) & 255
            if not supported and key == ord("c"):
                target = GOAL if target is STAGED else STAGED
            if key in (27, ord("q")) or cv.getWindowProperty(WINDOW, cv.WND_PROP_VISIBLE) < 1:
                print("Last encoder readings", ticks)
                if issue:
                    print(issue)
                break
    finally:
        if port.is_open:
            port.closePort()
        cv.destroyAllWindows()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--live", action="store_true", help="Encoder display only")
    mode.add_argument(
        "--supported", action="store_true", help="Display acceptable reset ranges in ticks, reads only"
    )
    mode.add_argument("--simulate", action="store_true", help="Rehearse the staged Lift home in software")
    mode.add_argument(
        "--stock", action="store_true", help="Run the original Reset on a virtual follower (requires PyAV)"
    )
    mode.add_argument("--preview", type=Path, help="Render a labeled example from the saved reading")
    args = parser.parse_args()
    ref = validate()
    if args.live or args.supported:
        live(ref, supported=args.supported)
    elif args.simulate:
        print(json.dumps(rehearsal(), indent=2))
    elif args.stock:
        print(json.dumps(simulate(SAVED), indent=2))
    elif not cv.imwrite(
        str(args.preview), display(normalized(PROFILE, SAVED), "SAVED    /    16:51 READING")
    ):
        raise OSError("Preview could not be saved")


if __name__ == "__main__":
    try:
        main()
    except (OSError, ValueError, RuntimeError) as err:
        raise SystemExit(f"Stopped. {err}") from err
