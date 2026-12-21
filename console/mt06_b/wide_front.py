"""Guided, camera-only registration of the regular 0.5x iPhone feed."""

import tempfile
import time
from pathlib import Path

import cv2 as cv
import numpy as np

from scripts import calibrate_wrist as lens
from scripts.align_iphone import LocalVideo
from . import calibrate as c, stationary

SIZE = (1280, 720)
DEVICE = "iPhone Camera"
WINDOW = "Home iPhone 0.5x"
CORNERS = ("near right", "near left", "far left", "far right")


def profile_from_tape(fit, clicks):
    xy = c.square_corners("right")
    k, dist = np.asarray(fit["K"]), np.asarray(fit["D"])
    pts = np.c_[xy, np.zeros(4)]
    ok, rv, tv = cv.solvePnP(pts, np.asarray(clicks, float), k, dist)
    if not ok:
        raise ValueError("Could not locate the tape. Check the four corner labels.")
    rot = cv.Rodrigues(rv)[0]
    center = -rot.T @ tv.ravel()
    if center[2] <= 0 or np.any((pts @ rot.T + tv.ravel())[:, 2] <= 0):
        raise ValueError("Invalid tape order. Read left and right from behind the arm.")
    transform = np.eye(4)
    transform[:3, :3] = rot.T @ np.array([[0, 0, -1], [0, 1, 0], [1, 0, 0]])
    transform[:3, 3] = (center - stationary.HOME_ORIGIN) / 1000
    return dict(
        profile="home-iphone-0.5x",
        size=list(SIZE),
        raw_K=fit["K"],
        raw_distortion_k1_k2_p1_p2_k3=fit["D"],
        camera_to_table_sapien_m=transform.tolist(),
        height_mm=[
            max(1.0, center[2] - c.FRONT.prior_mm),
            center[2] + c.FRONT.prior_mm,
        ],
    )


def display(frame, lines):
    panel = cv.copyMakeBorder(frame, 0, 65, 0, 0, cv.BORDER_CONSTANT)
    for i, line in enumerate(lines):
        cv.putText(
            panel,
            line,
            (12, SIZE[1] + 25 + i * 26),
            cv.FONT_HERSHEY_SIMPLEX,
            0.60,
            (255, 255, 255),
            1,
            cv.LINE_AA,
        )
    cv.imshow(WINDOW, panel)
    key = cv.waitKey(20) & 255
    if key in (27, ord("q")) or cv.getWindowProperty(WINDOW, cv.WND_PROP_VISIBLE) < 1:
        raise KeyboardInterrupt
    return key


def register(bar, empty_path=None):
    pitch = c.checker_pitch(bar)
    parent = Path("runs/home-position")
    parent.mkdir(parents=True, exist_ok=True)
    folder = Path(tempfile.mkdtemp(prefix="wide-", dir=parent)).resolve()
    print("0.5x camera session", folder, flush=True)
    empty = c.read_rgb(empty_path) if empty_path else None
    if empty is not None and empty.shape != (720, 1280, 3):
        raise ValueError(
            "Expected a native 1280 x 720 empty reference from this fixed mount."
        )
    camera = LocalVideo(DEVICE, *SIZE, "nv12", single_thread_output=True)
    clicks, views = [], []
    stage = "empty" if empty is None else "lens"
    message = "Space saves the current view. Q cancels."
    try:
        cv.namedWindow(WINDOW, cv.WINDOW_AUTOSIZE)

        def click(event, x, y, flags, data):
            if (
                stage == "corners"
                and event == cv.EVENT_LBUTTONDOWN
                and y < SIZE[1]
                and len(clicks) < 4
            ):
                clicks.append((x, y))

        cv.setMouseCallback(WINDOW, click)
        start = time.monotonic()
        while True:
            sample = camera.latest
            if (
                time.monotonic() - (sample[0] if sample else start) > 10
                or camera.process.poll() is not None
            ):
                raise RuntimeError("No fresh 1280 x 720 iPhone frames")
            if sample is None:
                time.sleep(0.02)
                continue
            stamp, frame = sample
            if stage == "corners":
                shown = cv.cvtColor(empty, cv.COLOR_RGB2BGR)
                for i, pt in enumerate(clicks):
                    cv.circle(shown, pt, 5, (30, 240, 240), 2)
                    cv.putText(
                        shown,
                        CORNERS[i],
                        pt,
                        cv.FONT_HERSHEY_SIMPLEX,
                        0.6,
                        (30, 240, 240),
                        1,
                    )
                prompt = (
                    "Click inside "
                    + CORNERS[len(clicks)]
                    + " corner, looking from behind the base."
                    if len(clicks) < 4
                    else "Check labels. Space accepts. U undoes."
                )
                key = display(
                    shown,
                    [
                        prompt,
                        message,
                    ],
                )
                if key == ord("u") and clicks:
                    clicks.pop()
                if len(clicks) == 4 and key == 32:
                    try:
                        profile = profile_from_tape(fit, clicks)
                        front = stationary.Front("home", "lift", profile)
                        ref = folder / "empty"
                        ref.mkdir(exist_ok=True)
                        stationary.uncovered(front, ref, empty, "lift", "right")
                        stage = "flat"
                        message = "Space fits the registered table pose."
                    except (ValueError, cv.error) as error:
                        message = str(error).splitlines()[0]
                        print(message, flush=True)
                        clicks.clear()
                continue
            prompt = {
                "empty": "Clear the taped opening. Space captures the empty table.",
                "lens": f"{len(views)} lens views. Tilt board in both axes. Vary distance and cover image center and edges.",
                "flat": "Lay grid flat over tape, long axis away from base, black end squares nearest base. Space captures.",
            }[stage]
            if display(frame, [prompt, message]) != 32 or time.monotonic() - stamp > 1:
                continue
            rgb = cv.cvtColor(frame, cv.COLOR_BGR2RGB)
            try:
                if stage == "empty":
                    empty = rgb
                    stage = "lens"
                elif stage == "lens":
                    xy = lens.find(frame)
                    message = lens.quality(xy, SIZE)
                    if message:
                        continue
                    if any(lens.distance(xy, prev) < 24 for prev in views):
                        message = "Move or tilt the board to a different position."
                        continue
                    views.append(xy)
                    c.save_json(
                        folder / "corners.json",
                        dict(
                            size=SIZE, pitch_mm=pitch, views=np.asarray(views).tolist()
                        ),
                    )
                    message = f"Accepted. Space captures another pose. At least {lens.MIN_VIEWS} views."
                    if len(views) < lens.MIN_VIEWS:
                        continue
                    fit = lens.solve(views, size=SIZE, pitch=pitch, device=DEVICE)
                    c.save_json(folder / "lens.json", fit)
                    stage = "corners"
                    message = (
                        "Lens fitted. Near means closest to base. U undoes a click."
                    )
                else:
                    board = folder / "board"
                    board.mkdir(exist_ok=True)
                    result, pose = stationary.covered(
                        front, board, rgb, "lift", "right", bar, ref
                    )
                    quality = result["checker_fit"]
                    if quality["visible_corners"] != 54:
                        raise ValueError(
                            "Clear the complete grid for the flat reference."
                        )
                    xyz = np.c_[c.checker_world(quality), np.zeros(54)]
                    c.save_json(
                        folder / "settings.json",
                        dict(
                            front_profile=profile,
                            board_folder=str(board),
                            board_pixels=front.project(xyz, pose).tolist(),
                            board_xyz_mm=(xyz - stationary.HOME_ORIGIN).tolist(),
                            bar_mm=bar,
                        ),
                    )
                    return folder
            except (ValueError, cv.error) as error:
                message = str(error).splitlines()[0]
                print(message, flush=True)
    finally:
        camera.close()
        cv.destroyAllWindows()
