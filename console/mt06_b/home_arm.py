"""Home right SO-101. Compare effective offsets with a fixed USB wrist mount. Manual read-only or supervised TA console scan."""

import argparse
import json
import sys
import tempfile
import time
from pathlib import Path

import cv2 as cv
import numpy as np

from scripts import measure_follower as bus
from scripts import verify_follower_pose as geo
from scripts.align_iphone import LocalVideo
from scripts.mt01_wrist_projection import FIT, aligned_offset

from . import calibrate as c
from . import stationary as front
from .stationary import single_front_points
from .arm_limits import LIMITS
from .arm_limits import snapshot as save_limits

FIT_LIMITS = LIMITS.fit

PORT = "/dev/cu.usbmodem5B901009721"
WINDOW = "Home wrist | SPACE capture | Q stop"
NAMES = geo.JOINTS[:4]
GUIDE = [
    "Center the board in the wrist view from above.",
    "Try a slightly higher view.",
    "Try a lower view, well clear of the paper.",
    "View the grid from the left.",
    "View the grid from the right.",
    "Bring the wrist nearer the base and change the elbow bend.",
    "View from farther away from the base.",
    "Change wrist tilt and elbow bend together.",
    "Try another height and viewing angle.",
]


def read(path):
    return json.loads(path.read_text())


def settings():
    fit = read(FIT)
    base = read(geo.ROOT / "configs/mt01_home_angles.json")
    manual = aligned_offset(np.r_[base["console_to_policy_deg"], 0.0, 0.0], fit)
    lens = read(geo.OUT / "wrist.json")
    if lens["size"] != [640, 480]:
        raise ValueError("Expected the calibrated 640 x 480 USB lens.")
    return {
        "manual_deg": manual[:4].tolist(),
        "lens": lens,
        "mount": fit["gripper_from_opencv_camera_mm"],
    }


def camera(q, offsets, cfg):
    angles = np.r_[offsets, 0.0] if len(offsets) == 4 else np.asarray(offsets)
    return geo.gripper(np.asarray(q)[:5] + angles) @ np.asarray(cfg["mount"])


def match(bgr, q, xyz, cfg):
    lens = cfg["lens"]
    k = np.array(lens["K"])
    image = cv.undistort(bgr, k, np.array(lens["D"]), None, k)
    t = camera(q, cfg["manual_deg"], cfg)
    uv = geo.project(t, xyz, k, None)
    matched = c.match_wrist_grid(cv.cvtColor(image, cv.COLOR_BGR2RGB), q, xyz, uv)
    if matched is None or len(matched[1]) < LIMITS.wrist.min_corners:
        raise ValueError("Too few reliable corners. Try showing more of the grid.")
    _, world, pixels = matched
    for px in pixels:
        cv.drawMarker(
            image, tuple(np.rint(px).astype(int)), (0, 255, 255), cv.MARKER_CROSS, 11, 2
        )
    return {"q": q.tolist(), "xyz": world.tolist(), "pixels": pixels.tolist()}, image


def residual(sample, offsets, cfg):
    t = camera(sample["q"], offsets, cfg)
    k = np.array(cfg["lens"]["K"])
    pixels = np.array(sample["pixels"])
    rays = np.c_[pixels, np.ones(len(pixels))] @ np.linalg.inv(k).T @ t[:3, :3].T
    if np.max(rays[:, 2]) >= -FIT_LIMITS.downward:
        raise ValueError("Grid is too oblique. Check the wrist angle.")
    return (
        t[:2, 3] - t[2, 3] * rays[:, :2] / rays[:, 2:] - np.array(sample["xyz"])[:, :2]
    )


def solve(samples, cfg, *, active=(0, 1, 2, 3)):
    # Equal pose weight and robust point weights. No penalty toward the manual offsets.
    prior = np.array(cfg["manual_deg"], float)
    if 4 in active:
        # Offline sensitivity test only. The mount remains fixed.
        prior = np.r_[prior, 0.0]
    x = prior.copy()
    directions = np.eye(len(x))[list(active)] * 1e-4

    def errors(a):
        return np.vstack([residual(s, a, cfg) for s in samples])

    scale = np.concatenate(
        [np.full(len(s["xyz"]), 1 / np.sqrt(len(s["xyz"]))) for s in samples]
    )
    # Robust reweighting can take >50 iterations on inconsistent views.
    # Keep the step tolerance and test the result on unseen poses.
    for _ in range(FIT_LIMITS.iterations):
        e = errors(x)
        w = np.repeat(
            scale / (1 + np.sum(e**2, axis=1) / FIT_LIMITS.robust_mm**2) ** 0.25, 2
        )
        jac = np.column_stack([(errors(x + h) - e).ravel() / 1e-4 for h in directions])
        step, _, rank, sv = np.linalg.lstsq(
            jac * w[:, None], -e.ravel() * w, rcond=None
        )
        if rank < len(active) or sv[0] / sv[-1] > FIT_LIMITS.condition:
            raise ValueError("Cannot separate the angles. Collect more varied poses.")
        x[list(active)] += step
        if not np.isfinite(x).all() or np.max(abs(x - prior)) > FIT_LIMITS.offset_deg:
            raise ValueError("Unstable fit. Check the base, board and mount.")
        if np.max(abs(step)) < FIT_LIMITS.convergence_deg:
            return x
    raise ValueError("Fit hit the iteration limit. Keep the saved poses for diagnosis.")


def report(samples, cfg):
    if len(samples) < FIT_LIMITS.min_views:
        raise ValueError(f"Need at least {FIT_LIMITS.min_views} views.")
    span = np.ptp([row["q"][:4] for row in samples], axis=0)
    if np.any(span < FIT_LIMITS.span_deg):
        raise ValueError(
            f"Too little variation in joint readings {span.round(1)}. Vary pan, lift, elbow and wrist."
        )
    manual = np.array(cfg["manual_deg"])
    fitted = solve(samples, cfg)
    folds = []
    scores = []
    for i, sample in enumerate(samples):
        other = solve(samples[:i] + samples[i + 1 :], cfg)
        folds.append(other)
        scores.append(
            [np.linalg.norm(residual(sample, a, cfg), axis=1) for a in [manual, other]]
        )
    rms = np.array([[np.sqrt(np.mean(err**2)) for err in pose] for pose in scores])
    print(
        "Joint                 manual   fitted   change   leave-one-out range (degrees)"
    )
    for name, m, x, lo, hi in zip(
        NAMES, manual, fitted, np.min(folds, 0), np.max(folds, 0), strict=True
    ):
        print(f"{name:20} {m:+7.2f} {x:+8.2f} {x - m:+8.2f}    {lo:+.2f} to {hi:+.2f}")
    print("Held-out mean pose RMS in mm (manual, fitted)", rms.mean(0).round(3))
    improves = bool(rms[:, 1].mean() < rms[:, 0].mean())
    if not improves:
        print(
            "Reject this fit. It did not improve held-out error over the manual offsets."
        )
    print(
        "Effective offsets only. Matching uses the manual prior. Base and camera mount are fixed."
    )
    print("Wrist roll and gripper unchanged. No settings applied.")
    return {
        "joints": list(NAMES),
        "manual_deg": manual.tolist(),
        "fitted_deg": fitted.tolist(),
        "difference_deg": (fitted - manual).tolist(),
        "leave_one_out_deg": np.array(folds).tolist(),
        "span_deg": span.tolist(),
        "score_columns": ["manual", "fitted_leave_one_out"],
        "per_pose_rms_mm": rms.tolist(),
        "mean_pose_rms_mm": rms.mean(0).tolist(),
        "improves_held_out_mean": improves,
        "assumptions": "Manual prior for corner matching. Fixed base, wrist lens, mount and roll. Optical comparison only.",
    }


def board_capture(root, bar, *, partial=False):
    f = front.Front("home", "lift")

    def shot():
        return front.capture(f, "iPhone Camera")

    for step in ("empty", "board"):
        while True:
            folder = Path(tempfile.mkdtemp(prefix=step + "-", dir=root))
            try:
                if step == "empty":
                    front.ask(
                        "Support the arm clear of the tape. Clear the square. Enter for the iPhone photo."
                    )
                    front.uncovered(f, folder, shot(), "lift", "right")
                    ref = folder
                    front.preview(folder / "square.png", True)
                    if front.ask("Cyan lines on the inside edges? [y/N]") == "y":
                        break
                else:
                    print(
                        "Center the uncut grid. Long axis away from the base, two black end corners nearest it."
                    )
                    front.ask(
                        "Secure the margins flat without moving the tape. Enter for the iPhone photo."
                    )
                    result, pose = front.covered(
                        f, folder, shot(), "lift", "right", bar, ref
                    )
                    for name in ("overlay.png", "square_overlay.png"):
                        front.preview(folder / name, True)
                    if (
                        front.ask(
                            "Red crosses on corners and cyan lines on tape? [y/N]"
                        )
                        == "y"
                    ):
                        quality = result["checker_fit"]
                        if quality["visible_corners"] != 54 and not partial:
                            raise ValueError(
                                "Show all 54 corners before starting the wrist scan."
                            )
                        xy = c.checker_world(quality)
                        xyz = np.c_[xy, np.zeros(len(xy))]
                        c.save_json(
                            root / "accepted_board.json", {"folder": folder.name}
                        )
                        return xyz - front.HOME_ORIGIN, f.project(xyz, pose)
            except ValueError as exc:
                print(exc)


def front_camera(cfg):
    return front.Front("home", "lift", cfg.get("front_profile", front.HOME_PROFILE))


def check_board(uv, image, bar, *, resting=False, quiet=False, cfg=None):
    # Re-detect the grid independently. cornerSubPix alone returns the
    # original coordinates on blank paper, which could falsely pass.
    f = front_camera(cfg or {})
    pose, quality = c.fit_checker(
        image,
        f.prior,
        "right",
        bar,
        project_fn=f.project,
        rays_fn=f.rays,
        height_mm=f.height,
    )
    count = quality["visible_corners"]
    if count != 54 and not resting:
        raise ValueError("Clear the entire grid for the final board check.")
    # fit_checker anchors the last rows to the far edge and checks polarity.
    # Compare only visible corners. Never score extrapolated, hidden rows.
    xyz = np.c_[c.checker_xy(c.checker_pitch(bar), "right"), np.zeros(54)]
    ref = np.asarray(uv, float)
    if ref.shape != (54, 2) or not np.isfinite(ref).all() or not 36 <= count <= 54:
        raise ValueError(
            "Expected a complete saved grid and at least six visible rows."
        )
    delta = f.project(xyz[-count:], pose) - ref[-count:]
    p95 = float(np.percentile(np.linalg.norm(delta, axis=1), 95))
    summary = f"Front grid {count}/54 corners, P95 shift {p95:.2f} px."
    if not np.isfinite(p95) or p95 > LIMITS.front.shift_px:
        raise ValueError(
            f"{summary} Reference mismatch (limit {LIMITS.front.shift_px:g} px). Re-register the sheet and iPhone."
        )
    if not quiet:
        print(summary)
    return {"visible_corners": count, "p95_shift_px": p95}


def stable(readings, profile):
    ticks = np.asarray(readings)
    if np.any(np.ptp(ticks, axis=0) > LIMITS.position.stable_ticks):
        raise ValueError("Joint readings drifted. Support the arm more steadily.")
    return geo.normalized(profile, np.median(ticks, axis=0))


def snapshot(video, get_ticks, profile):
    # Discard buffered frames. Bracket a fresh frame with torque-checked reads.
    readings = [get_ticks()]
    start = time.monotonic()
    while time.monotonic() - start < FIT_LIMITS.snapshot_s:
        time.sleep(0.04)
        readings.append(get_ticks())
    frame = video.latest
    if frame is None or frame[0] < start + FIT_LIMITS.frame_delay_s:
        raise RuntimeError("Stale wrist stream. Check the USB camera.")
    readings.append(get_ticks())
    return stable(readings, profile), frame[1], readings


def collect(root, cfg, xyz, get_ticks, profile):
    samples = []
    video = LocalVideo(
        cfg["lens"]["device"], 640, 480, "uyvy422", single_thread_output=True
    )
    try:
        start = time.monotonic()
        print(
            "Support the arm throughout. Keep fingers clear of joints. Never force a joint."
        )
        print("Use the wrist window. Space captures, Y accepts, N retries, Q stops.")
        while True:
            n = len(samples)
            if n >= FIT_LIMITS.min_views:
                span = np.ptp([row["q"][:4] for row in samples], axis=0)
                missing = [
                    name
                    for name, small in zip(
                        NAMES, span < FIT_LIMITS.span_deg, strict=True
                    )
                    if small
                ]
                if not missing:
                    break
                print("Need more variation in", ", ".join(missing))
            else:
                hint = GUIDE[n] if n < len(GUIDE) else "Vary the arm angle."
                print(f"View {n + 1}/{FIT_LIMITS.min_views}. {hint}")
            while True:
                frame = video.latest
                now = time.monotonic()
                if frame is None and now - start < FIT_LIMITS.preview_timeout_s:
                    time.sleep(0.05)
                    continue
                if frame is None or now - frame[0] > LIMITS.front.stale_s:
                    raise RuntimeError(
                        "No fresh USB wrist frame. Check camera connection."
                    )
                view = frame[1].copy()
                cv.putText(
                    view,
                    f"View {n + 1}  SPACE capture   Q stop",
                    (8, 26),
                    cv.FONT_HERSHEY_SIMPLEX,
                    0.6,
                    (0, 255, 255),
                    2,
                )
                cv.putText(
                    view,
                    hint if n < FIT_LIMITS.min_views else "Vary " + ", ".join(missing),
                    (6, 461),
                    cv.FONT_HERSHEY_SIMPLEX,
                    0.46,
                    (0, 255, 255),
                    1,
                )
                cv.imshow(WINDOW, view)
                key = cv.waitKey(25) & 255
                if (
                    key in (27, ord("q"), ord("Q"))
                    or cv.getWindowProperty(WINDOW, cv.WND_PROP_VISIBLE) < 1
                ):
                    raise KeyboardInterrupt
                if key == 32:
                    break
            try:
                q, image, ticks = snapshot(video, get_ticks, profile)
                if any(
                    np.max(abs(q[:4] - s["q"][:4])) < FIT_LIMITS.separation_deg
                    for s in samples
                ):
                    raise ValueError("View too similar. Vary the arm angle.")
                sample, overlay = match(image, q, xyz, cfg)
                rms = np.sqrt(
                    np.mean(
                        np.sum(residual(sample, cfg["manual_deg"], cfg) ** 2, axis=1)
                    )
                )
                print(
                    f"{len(sample['xyz'])} corners, manual RMS {rms:.2f} mm. Check yellow crosses."
                )
            except ValueError as exc:
                print(exc)
                continue
            cv.putText(
                overlay,
                "Corners aligned? Y accept  N retry  Q stop",
                (5, 25),
                cv.FONT_HERSHEY_SIMPLEX,
                0.55,
                (0, 255, 255),
                2,
            )
            cv.imshow(WINDOW, overlay)
            while True:
                key = cv.waitKey(50) & 255
                if (
                    key in (27, ord("q"), ord("Q"))
                    or cv.getWindowProperty(WINDOW, cv.WND_PROP_VISIBLE) < 1
                ):
                    raise KeyboardInterrupt
                if key in (ord("Y"), ord("N")):
                    key += 32
                if key in (ord("y"), ord("n")):
                    break
            if key == ord("y"):
                sample["ticks"] = ticks
                path = root / f"pose-{n + 1:02d}"
                path.mkdir()
                c.save_rgb(path / "wrist.png", cv.cvtColor(image, cv.COLOR_BGR2RGB))
                c.save_rgb(path / "overlay.png", cv.cvtColor(overlay, cv.COLOR_BGR2RGB))
                c.save_json(path / "sample.json", sample)
                samples.append(sample)
        return samples
    finally:
        video.close()
        cv.destroyAllWindows()


POSITION_ROOT = Path("runs/home-position")


def scan_position(root=POSITION_ROOT):
    """Prefer a newly accepted registration over a previous console selection."""
    selected = root / "selected.json"
    newest = max(
        root.glob("session-*/settings.json"),
        key=lambda f: f.stat().st_mtime_ns,
        default=None,
    )
    if selected.exists() and (
        newest is None or selected.stat().st_mtime_ns >= newest.stat().st_mtime_ns
    ):
        session = Path(read(selected)["session"])
    elif newest is not None:
        session = newest.parent
    else:
        raise ValueError(
            "No saved position. Run --position first or use --fresh for the original scan."
        )
    if not all(
        (session / f"reference-{i:02d}" / "measurement.json").is_file() for i in (1, 2)
    ):
        raise ValueError(
            f"{session} needs two saved references. Finish --position before scanning."
        )
    return session


def remember_position(session, root=POSITION_ROOT):
    root.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile(mode="w", dir=root, delete=False) as file:
        json.dump({"session": str(session.resolve())}, file)
    Path(file.name).replace(root / "selected.json")


def validated_angles(report):
    """Load a completed home_right comparison in the aligned home table frame."""
    if (
        report.get("joints") != list(NAMES)
        or report.get("improves_held_out_mean") is not True
    ):
        raise ValueError("Expected a passing home_right comparison.json")
    manual = np.asarray(settings()["manual_deg"])
    angles = np.asarray(report["fitted_deg"], dtype=float)
    scores = np.asarray(report["per_pose_rms_mm"], dtype=float)
    span = np.asarray(report["span_deg"], dtype=float)
    if (
        angles.shape != (4,)
        or not np.isfinite(angles).all()
        or np.shape(report["manual_deg"]) != (4,)
        or not np.allclose(report["manual_deg"], manual, atol=0.001, rtol=0)
        or np.max(abs(angles - manual)) > FIT_LIMITS.offset_deg
        or span.shape != (4,)
        or not np.isfinite(span).all()
        or np.any(span < FIT_LIMITS.span_deg)
        or scores.ndim != 2
        or scores.shape[1] != 2
        or len(scores) < FIT_LIMITS.min_views
        or not np.isfinite(scores).all()
        or np.any(scores < 0)
        or scores[:, 1].mean() >= scores[:, 0].mean()
    ):
        raise ValueError(
            "Invalid home fit, changed baseline or insufficient validation"
        )
    return angles


ACTIVE_FIT = geo.ROOT / "runs/home-arm/active-fit.json"


def select_fit(root):
    report_path = root.resolve() / "comparison.json"
    validated_angles(read(report_path))
    cfg = read(root / "settings.json")
    if any(cfg[k] != value for k, value in settings().items()):
        raise ValueError("Home lens, mount or manual baseline has changed")
    relative = report_path.relative_to(ACTIVE_FIT.parent.resolve())
    save_selection({"report": str(relative)})


def save_selection(selection):
    with tempfile.NamedTemporaryFile(mode="w", dir=ACTIVE_FIT.parent, delete=False) as file:
        json.dump(selection, file)
    Path(file.name).replace(ACTIVE_FIT)


def export_station(root, output):
    """One calibrated home_right. Native home imagery differs from the lab lens."""
    from . import roll_fit

    cfg = read(root / "settings.json")
    comparison = read(root / "comparison.json")
    angles = validated_angles(comparison)
    if any(cfg[k] != value for k, value in settings().items()):
        raise ValueError("Home lens, mount or manual baseline has changed")
    check_board(cfg["board_pixels"], c.read_rgb(root / "final.png"), cfg["bar_mm"], cfg=cfg)
    physical = roll_fit.home_camera(root, cfg)
    if physical["setup"] != "home" or physical["size"] != [1280, 720]:
        raise ValueError("Expected home iPhone calibration")
    # Home coordinates are relative to the right arm centerline.
    camera = front_camera(cfg)
    pose = np.r_[
        np.array(physical["camera_center_mm"]) + front.HOME_ORIGIN,
        cv.Rodrigues(np.array(physical["world_to_cv_rotation"]).T @ c.CV_FROM_SIM)[
            0
        ].ravel(),
    ]
    pixels = np.indices((480, 640)).reshape(2, -1)[::-1].T
    uv = camera.project(single_front_points(pixels) + front.HOME_ORIGIN, pose)
    # The stock console resizes raw front frames to 640x480 before prediction.
    grid = (
        ((uv + 0.5) * [640 / 1280, 480 / 720] - 0.5)
        .reshape(480, 640, 2)
        .astype(np.float32)
    )
    regs = read(bus.SNAPSHOT)["registers"]
    model = dict(
        root_delta_world_mm=[0.0, 0.0, 0.0],
        joint_delta_deg=[*angles, 0.0],
        mount=cfg["mount"],
        K=cfg["lens"]["K"],
        D=cfg["lens"]["D"],
    )
    meta = dict(
        version=3,
        setup="home",
        task="lift",
        front_pose=pose.tolist(),
        front_K=camera.K.tolist(), front_D=camera.D.tolist(),
        wrists={"right": model},
        fitted_joints=c.JOINTS[:4],
        comparison=comparison,
        spans=[regs[j]["range_max"] - regs[j]["range_min"] for j in c.JOINTS[:5]],
    )
    with output.open("xb") as stream:
        np.savez_compressed(
            stream, metadata=json.dumps(meta, allow_nan=False), front=grid
        )
    print("Saved home right station", output)
    roll_fit.analyze_home(root, root / "front-roll")


def main():
    parser = argparse.ArgumentParser(
        description=__doc__, prog="calibrate_arm.sh", allow_abbrev=False
    )
    parser.add_argument("--port", default=PORT)
    parser.add_argument("--bar-mm", type=float, default=96)
    options = parser.add_mutually_exclusive_group()
    options.add_argument(
        "--export-station",
        type=Path,
        metavar="OUTPUT",
        help="Export home right station offline",
    )
    parser.add_argument(
        "--session", type=Path, help="Home arm session for --export-station"
    )
    options.add_argument(
        "--position",
        action="store_true",
        help="Read-only home positioning and repeatability in the TA console",
    )
    options.add_argument(
        "--position-limits",
        action="store_true",
        help="Check the positioning window against all saved profiles offline",
    )
    options.add_argument(
        "--replay", type=Path, help="Recompute a completed session without devices"
    )
    options.add_argument(
        "--check",
        action="store_true",
        help="Check local files and serial path without opening devices",
    )
    options.add_argument("--pipeline", action="store_true", help="Guide home positioning, nine-view scan and fit selection")
    options.add_argument(
        "--auto",
        action="store_true",
        help="Open TA console using the latest positioning session by default",
    )
    options.add_argument(
        "--simulate",
        action="store_true",
        help="Rehearse the automatic trajectory without devices",
    )
    options.add_argument(
        "--rest",
        type=Path,
        help="Read-only TA check with a saved home board session, including folded poses",
    )
    starts = parser.add_mutually_exclusive_group()
    starts.add_argument(
        "--fresh",
        action="store_true",
        help="Use original scan start and new board setup instead of saved position",
    )
    starts.add_argument(
        "--from-folded",
        action="store_true",
        help="Use the measured home_right elbow-first approach with --simulate or --auto",
    )
    parser.add_argument(
        "--reuse-sheet",
        type=Path,
        metavar="SESSION",
        help="Reuse an accepted position session only if the sheet, phone and base are unchanged",
    )
    starts.add_argument(
        "--from-position",
        type=Path,
        metavar="SESSION",
        help="Start a home scan from two saved positioning references",
    )
    parser.add_argument(
        "--five-seconds",
        action="store_true",
        help="Limit saved-position --auto scan commands to five seconds including engagement. Torque can remain on.",
    )
    parser.add_argument(
        "--ta-scan",
        action="store_true",
        help="Use the nine TA views and TA trajectory controller on home_right with a saved position",
    )
    parser.add_argument(
        "--ta-torque",
        action="store_true",
        help="Keep the existing per-servo runtime torque limits as the TA console does.",
    )
    parser.add_argument("--wide-front", action="store_true",
                        help="Measure the fixed 0.5x iPhone lens and pose, alone or before --pipeline")
    parser.add_argument("--empty-front", type=Path, help="Reuse a native empty photo from this unchanged 0.5x mount")
    args = parser.parse_args()
    if args.empty_front and not args.wide_front:
        parser.error("--empty-front requires --wide-front")
    if args.wide_front and (args.reuse_sheet or any((args.auto, args.position, args.position_limits,
            args.rest, args.export_station, args.replay, args.check, args.simulate, args.session,
            args.from_position, args.from_folded, args.fresh, args.five_seconds))
            or ((args.ta_torque or args.ta_scan) and not args.pipeline)):
        parser.error("Use --wide-front alone or with --pipeline")
    if args.pipeline:
        if args.port != PORT or args.fresh or args.from_folded or args.five_seconds or args.from_position:
            parser.error("--pipeline collects a new position on home_right and runs a full scan")
        args.ta_scan = args.auto = True
    if args.ta_scan and (
        not (args.auto or args.simulate)
        or args.fresh
        or args.from_folded
        or args.five_seconds
    ):
        parser.error(
            "--ta-scan requires --simulate or --auto with a saved home position"
        )
    if bool(args.session) != bool(args.export_station):
        parser.error("Use --export-station OUTPUT with --session SESSION")
    if args.export_station:
        return export_station(args.session, args.export_station)
    if args.ta_torque and (not args.auto or args.fresh or args.from_folded):
        parser.error("--ta-torque requires --auto with a saved position")
    if args.five_seconds and (not args.auto or args.fresh or args.from_folded):
        parser.error("--five-seconds requires --auto with a saved position")
    if (args.fresh or args.from_position) and not (args.auto or args.simulate):
        parser.error("--fresh and --from-position require --auto or --simulate")
    if args.reuse_sheet and not (args.position or args.pipeline):
        parser.error("--reuse-sheet requires --position")
    if args.from_folded and not (args.auto or args.simulate):
        parser.error("--from-folded requires --simulate or --auto")
    if args.wide_front:
        from .wide_front import register
        args.reuse_sheet = register(args.bar_mm, args.empty_front)
        if not args.pipeline:
            if ACTIVE_FIT.is_file():
                selection = read(ACTIVE_FIT)
                validated_angles(read(ACTIVE_FIT.parent / selection["report"]))
                selection["front_session"] = str(args.reuse_sheet)
                save_selection(selection)
                print("Selected camera for the current home arm fit.")
            print("Saved calibrated camera and registered board:", args.reuse_sheet)
            return
    if args.pipeline or args.position or args.position_limits:
        from . import position

        margins = position.verify_limits()
        print(
            "Native target",
            position.TARGET,
            "+/-",
            position.TOL,
            "(degrees then jaw percent)",
        )
        for profile, margin in margins.items():
            print(
                profile,
                "minimum angular margin to saved travel",
                round(min(margin[:5]), 2),
                "degrees",
            )
        if args.position or args.pipeline:
            from .position_ui import launch

            c.checker_pitch(args.bar_mm)
            args.from_position = launch(args.port, args.bar_mm, margins, args.reuse_sheet, pipeline=args.pipeline)
        if not args.pipeline or args.from_position is None:
            return
    if args.auto or args.simulate or args.rest:
        if args.port != PORT:
            parser.error("Automatic calibration is specific to the home_right port.")
        c.checker_pitch(args.bar_mm)
        from . import home_scan

        if args.ta_scan:
            torque = (
                "retain verified RAM values"
                if args.ta_torque
                else f"cap at {home_scan.LIMIT} raw"
            )
            print(
                f"TA scan: {len(c.VIEWS)} views, {c.TA_SCAN.speed_deg_s:g} deg/s, "
                f"{c.TA_SCAN.step_deg:g} deg/step. Home velocity {home_scan.SPEED}, torque {torque}."
            )

        if args.rest:
            sys.exit(home_scan.rest_check(args.rest))
        if not (args.fresh or args.from_folded):
            args.from_position = args.from_position or scan_position()
            print("Using saved position", args.from_position, flush=True)
        if args.simulate:
            home_scan.simulate(
                args.bar_mm,
                ta_scan=args.ta_scan,
                from_folded=args.from_folded,
                from_position=args.from_position,
            )
        else:
            home_scan.launch(
                args.bar_mm,
                pipeline=args.pipeline,
                ta_scan=args.ta_scan,
                five_seconds=args.five_seconds,
                ta_torque=args.ta_torque,
                from_folded=args.from_folded,
                from_position=args.from_position,
            )
        return
    if args.replay:
        root = args.replay
        cfg = read(root / "settings.json")
        check_board(cfg["board_pixels"], c.read_rgb(root / "final.png"), cfg["bar_mm"], cfg=cfg)
        result = report([read(p) for p in sorted(root.glob("pose-*/sample.json"))], cfg)
        output = root / "comparison.json"
        if not output.exists():
            c.save_json(output, result)
            print(output)
        return
    from scservo_sdk import PacketHandler, PortHandler

    cfg = settings()
    reference = read(bus.SNAPSHOT)["registers"]
    profile = {name: dict(row, drive_mode=0) for name, row in reference.items()}
    print("Home right manual offsets in degrees", np.round(cfg["manual_deg"], 3))
    print(f"Scale bar {args.bar_mm:g} mm, pitch {c.checker_pitch(args.bar_mm):g} mm")
    if not Path(args.port).exists():
        raise OSError(
            f"Follower absent at {args.port}. Connect the home follower or specify --port."
        )
    if args.check:
        print("Local files and serial path present. Devices unopened.")
        return
    print(
        "Read-only. No torque control or motion commands. Close robot software and camera previews."
    )
    front.ask(
        "Secure the base, support the stationary arm and keep the power cutoff accessible. Enter to check torque."
    )
    port = PortHandler(args.port)
    packet = PacketHandler(0)
    try:
        if not port.setBaudRate(1_000_000):
            raise OSError(f"Cannot open {args.port}")
        bus.verify(packet, port, reference)
        print(
            "All six joints report torque off. Keep the arm supported. Stop if you feel resistance."
        )
        parent = Path("runs/home-arm")
        parent.mkdir(parents=True, exist_ok=True)
        root = Path(tempfile.mkdtemp(prefix="session-", dir=parent)).resolve()
        print("Session", root)
        save_limits(root)
        xyz, uv = board_capture(root, args.bar_mm)
        cfg.update(board_pixels=uv.tolist(), profile=profile, bar_mm=args.bar_mm)
        c.save_json(root / "settings.json", cfg)
        bus.verify(packet, port, reference)

        def get_ticks():
            try:
                return bus.positions(packet, port)
            except ValueError as exc:
                raise RuntimeError(str(exc)) from exc

        samples = collect(root, cfg, xyz, get_ticks, profile)
        bus.verify(packet, port, reference)
    finally:
        if port.is_open:
            port.closePort()
    front.ask(
        "Support the arm clear of the board again. Leave the sheet fixed. Enter for final iPhone check."
    )
    image = front.capture(front.Front("home", "lift"), "iPhone Camera")
    c.save_rgb(root / "final.png", image)
    check_board(uv, image, args.bar_mm)
    c.save_json(root / "comparison.json", report(samples, cfg))
    print(root / "comparison.json")


if __name__ == "__main__":
    try:
        main()
    except (KeyboardInterrupt, EOFError):
        sys.exit("Stopped. If a powered scan started, torque may remain on.")
    except (ValueError, OSError, RuntimeError, cv.error) as error:
        sys.exit(str(error))
