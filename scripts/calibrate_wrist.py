"""Calibrate only the USB wrist lens. No serial port, robot commands, audio or saved images."""

import argparse
import json
import time
from pathlib import Path

import cv2 as cv
import numpy as np

if __package__:
    from .align_iphone import CYAN, DARK, GREEN, MUTED, ORANGE, TEXT, LocalVideo, cameras, text
else:
    from align_iphone import CYAN, DARK, GREEN, MUTED, ORANGE, TEXT, LocalVideo, cameras, text

ROOT = Path(__file__).resolve().parents[1]
DEVICE = "USB HD Camera"
TITLE = "SO-101   /   USB wrist lens"
SIZE = (640, 480)
PATTERN = (9, 6)
PITCH = 21.12
POINTS = np.column_stack((np.mgrid[0:9, 0:6].T.reshape(-1, 2), np.zeros(54))).astype(np.float32) * PITCH
MIN_VIEWS = 16


def find(frame):
    gray = cv.cvtColor(frame, cv.COLOR_BGR2GRAY)
    found, corners = cv.findChessboardCornersSB(gray, PATTERN, flags=cv.CALIB_CB_NORMALIZE_IMAGE)
    if not found:
        return None
    xy = corners.reshape(54, 2)
    # Choose a consistent endpoint for duplicate detection. Intrinsics can use either.
    return xy if tuple(xy[0]) < tuple(xy[-1]) else xy[::-1].copy()


def distance(a, b):
    return min(np.sqrt(np.mean(np.sum((a - order) ** 2, axis=1))) for order in (b, b[::-1]))


def quality(xy, size=SIZE):
    if xy is None:
        return "Show the complete 10 x 7 grid"
    if np.min(np.minimum(xy, np.array(size) - 1 - xy)) < 6:
        return "Move the sheet away from the border"
    grid = xy.reshape(6, 9, 2)
    steps = np.concatenate([np.linalg.norm(np.diff(grid, axis=i), axis=2).ravel() for i in [0, 1]])
    if np.min(steps) < 9 or np.median(steps) < 17:
        return "Bring the sheet closer"
    if np.max(steps) > 4 * np.min(steps):
        return "Reduce tilt and hold flat"
    return ""


def solve(views, *, size=SIZE, pitch=PITCH, device=DEVICE):
    """Five-fold pose validation, then estimate the final lens using every view."""
    points = POINTS * (pitch / PITCH)
    width, height = size
    imgs = np.asarray(views, dtype=np.float32)
    n = len(imgs)
    if n < MIN_VIEWS or imgs.shape[1:] != (54, 2) or not np.isfinite(imgs).all():
        raise ValueError(f"Need at least {MIN_VIEWS} complete checkerboards")
    if np.max(np.ptp(imgs.mean(axis=1), axis=0)) < 65:
        raise ValueError("Move the board across the frame")
    flags = cv.CALIB_FIX_K3 | cv.CALIB_ZERO_TANGENT_DIST

    def fit(b):
        rms, k, d, rv, _, sd, _, errors = cv.calibrateCameraExtended(
            [points] * len(b), list(b), size, None, None, flags=flags
        )
        if not (
            np.isfinite(k).all()
            and np.isfinite(sd).all()
            and np.isfinite(d).all()
            and 0.1875 * width < k[0, 0] < 2.5 * width
            and 0.9 < k[1, 1] / k[0, 0] < 1.1
            and abs(k[0, 2] - width / 2) < 110 * width / 640
            and abs(k[1, 2] - height / 2) < 90 * height / 480
            and max(sd[:2].ravel()) < 0.08 * k[0, 0]
        ):
            raise ValueError("Unstable lens fit. Add tilts and distances")
        return rms, k, d, rv, sd, errors

    rms, k, d, rv, sd, errors = fit(imgs)
    tilts = np.array([cv.Rodrigues(r)[0][:2, 2] for r in rv])
    # Some captures sweep mostly one axis. Test actual calibration stability
    # instead of requiring a large range on each individual image axis.
    extent = np.linalg.svd(tilts - tilts.mean(0), compute_uv=False)
    if extent[0] < 0.35 or extent[1] < 0.075:
        raise ValueError("Tilt the top edge toward the camera, then the side")
    checks = np.zeros(n)
    folds = []
    for fold in range(5):
        hold = np.arange(fold, n, 5)
        _, kfold, dfold, *_ = fit(np.delete(imgs, hold, axis=0))
        folds.append({"test": hold.tolist(), "K": kfold.tolist(), "D": dfold.ravel().tolist()})
        for idx in hold:
            ok, r, t = cv.solvePnP(points, imgs[idx], kfold, dfold)
            if not ok or t[2, 0] <= 0:
                raise ValueError("Could not verify a test pose")
            pred = cv.projectPoints(points, r, t, kfold, dfold)[0][:, 0]
            checks[idx] = np.sqrt(np.mean(np.sum((pred - imgs[idx]) ** 2, axis=1)))
    f = np.array([v["K"] for v in folds])
    spread = np.ptp(f[:, [0, 1], [0, 1]], axis=0) / k[[0, 1], [0, 1]]
    if max(spread) > 0.04 or np.max(np.ptp(f[:, :2, 2], axis=0)) > 12:
        raise ValueError("Lens varies across views. Tilt the top edge toward the lens")
    check = float(np.sqrt(np.mean(np.square(checks))))
    if not np.isfinite(check) or check > 1.3 or rms > 1.1 or max(checks) > 2.0:
        raise ValueError(f"Fit {rms:.2f} / test {check:.2f} px. Flatten board and retry")
    return {
        "device": device,
        "size": list(size),
        "inner_corners": list(PATTERN),
        "pitch_mm": pitch,
        "K": k.tolist(),
        "D": d.ravel().tolist(),
        "fit_rms_px": float(rms),
        "test_rms_px": check,
        "views": n,
        "folds": folds,
        "test_errors_px": checks.tolist(),
        "focal_spread": spread.tolist(),
        "tilt_singular_values": extent.tolist(),
        "fit_errors_px": errors.ravel().tolist(),
        "std_fx_fy_cx_cy": sd.ravel()[:4].tolist(),
        "mount_status": "lens only; camera pose unmeasured" if device != DEVICE else "lens only; camera-to-gripper pose unmeasured",
    }


def save(path, data):
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(data, indent=2, allow_nan=False) + "\n")
    tmp.replace(path)


def panel(frame, corners, n, status, done=False):
    im = np.full((632, 908, 3), DARK, np.uint8)
    im[66:546, 12:652] = frame
    if corners is not None:
        cv.drawChessboardCorners(im[66:546, 12:652], PATTERN, corners[:, None].copy(), True)
    text(im, "SO-101    /    Wrist lens", 18, 41, TEXT, 0.8, 2)
    text(im, "USB HD Camera    /    640 x 480", 570, 39, MUTED, 0.56)
    text(im, "BOARD VIEWS", 672, 94, CYAN, 0.54)
    text(im, f"{n} / {MIN_VIEWS}", 672, 142, GREEN if done else TEXT, 1.05, 2)
    cv.rectangle(im, (673, 163), (882, 170), MUTED, -1)
    if n:
        cv.rectangle(im, (673, 163), (673 + round(209 * min(n / MIN_VIEWS, 1)), 170), GREEN, -1)
    for i, line in enumerate(
        (
            "Keep the arm still.",
            "Move the sheet only.",
            "",
            "Show every square",
            "above the fingers.",
            "",
            "Tilt left and right,",
            "then up and down.",
            "",
            "Vary the distance.",
            "Pause at each pose.",
        )
    ):
        text(im, line, 672, 208 + 28 * i, TEXT, 0.5)
    text(im, "21.12 mm squares", 672, 536, MUTED, 0.49)
    text(im, status, 18, 582, GREEN if done else (CYAN if corners is not None else ORANGE), 0.63, 2, 868)
    text(
        im,
        "Auto capture   /   U  Undo last   /   Q  Quit      Only numeric corner data is saved",
        18,
        616,
        MUTED,
        0.51,
    )
    return im


def live(out):
    if cameras().count(DEVICE) != 1:
        raise RuntimeError(f"Connect one {DEVICE}. No other camera will be opened.")
    out.mkdir(parents=True, exist_ok=False)
    camera = LocalVideo(DEVICE, *SIZE, "uyvy422")
    last = None
    seen = time.monotonic()
    views = []
    anchor = None
    stable_since = 0.0
    last_add = -1.0
    message = ""
    result = None
    cv.setNumThreads(3)
    try:
        cv.namedWindow(TITLE, cv.WINDOW_AUTOSIZE)
        while True:
            now = time.monotonic()
            if now - seen > 12 or not camera.thread.is_alive():
                raise RuntimeError("No fresh USB wrist frames")
            latest = camera.latest
            if latest is not None and latest[0] != last and now - latest[0] < 0.6:
                seen, frame = latest
                last = seen
                xy = find(frame)
                note = quality(xy)
                if note:
                    anchor = None
                elif anchor is None or distance(anchor, xy) > 4.0:
                    anchor = xy
                    stable_since = seen
                    note = "Pause here for a moment"
                elif seen - stable_since < 0.28 or seen - last_add < 0.65:
                    note = "Hold still"
                elif any(distance(xy, old) < 24 for old in views):
                    note = "Move or tilt to a different view"
                else:
                    views.append(xy)
                    last_add = seen
                    save(
                        out / "corners.json",
                        {
                            "device": DEVICE,
                            "size": SIZE,
                            "pitch_mm": PITCH,
                            "inner_corners": PATTERN,
                            "views": np.asarray(views).tolist(),
                        },
                    )
                    print("Accepted", len(views), "center", xy.mean(0).round().tolist(), flush=True)
                    note = "Accepted. Move or tilt the sheet"
                    if len(views) >= MIN_VIEWS:
                        try:
                            result = solve(views)
                        except (ValueError, cv.error) as error:
                            message = str(error).splitlines()[0][:64]
                            print("More views needed:", message, flush=True)
                if result:
                    save(out / "lens.json", result)
                    note = f"Lens saved   /   Test error {result['test_rms_px']:.2f} px"
                    print(note, out, flush=True)
                im = panel(frame, xy, len(views), note, bool(result))
                if message and not result:
                    cv.rectangle(im, (12, 6), (896, 60), DARK, -1)
                    text(im, message, 18, 40, ORANGE, 0.61, 2, 855)
                cv.imshow(TITLE, im)
                if result:
                    cv.waitKey(1800)
                    break
            key = cv.waitKey(16) & 255
            if key in (27, ord("q"), ord("Q")) or cv.getWindowProperty(TITLE, cv.WND_PROP_VISIBLE) < 1:
                break
            if key in (ord("u"), ord("U")) and views:
                views.pop()
                save(
                    out / "corners.json",
                    {
                        "device": DEVICE,
                        "size": SIZE,
                        "pitch_mm": PITCH,
                        "inner_corners": PATTERN,
                        "views": np.asarray(views).tolist(),
                    },
                )
                message = ""
                last_add = now
    finally:
        camera.close()
        cv.destroyAllWindows()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--out", type=Path, default=ROOT / "runs/mt01-wrist" / time.strftime("lens-%Y%m%d-%H%M%S")
    )
    parser.add_argument(
        "--refit", type=Path, help="Recompute from a saved 640 x 480 corners.json without opening a camera"
    )
    args = parser.parse_args()
    if args.refit:
        data = json.loads(args.refit.read_text())
        if (
            data["device"] != DEVICE
            or data["size"] != list(SIZE)
            or data["pitch_mm"] != PITCH
            or data["inner_corners"] != list(PATTERN)
        ):
            parser.error("Wrong camera or board metadata")
        fit = solve(data["views"])
        args.out.mkdir(exist_ok=False, parents=True)
        save(args.out / "lens.json", fit)
        print(
            f"Lens saved in {args.out}  /  {fit['views']} views  /  {fit['test_rms_px']:.3f} px validation RMS"
        )
    else:
        print("Numeric output folder", args.out, flush=True)
        try:
            live(args.out)
        except KeyboardInterrupt:
            pass
