"""Guided front camera calibration. Only the selected video input is opened."""

import argparse
import json
import os
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

import cv2
import numpy as np

if __package__:
    from . import calibrate as c
else:
    import calibrate as c

HERE = Path(__file__).resolve().parent
HOME_PROFILE = HERE / "home_front.json"

# The common checker geometry uses a right-arm centerline at y=119 mm.
HOME_ORIGIN = np.array([0.0, 119.0, 0.0])


def single_front_points(pixels):
    """Home table coordinates of TA Lift pixels on the cube-center plane, in mm."""
    xy = c.intersect(c.rays(pixels), c.reference_pose("single"), z_mm=15)
    return np.c_[xy, np.full(len(xy), 15.0)] - HOME_ORIGIN


class Front:
    def __init__(self, setup, task, profile=HOME_PROFILE):
        self.home = setup == "home"
        if not self.home:
            self.size = (640, 480)
            self.prior = c.reference_pose("sort_B" if task == "sort" else "single")
            self.project = c.project
            self.rays = c.rays
            self.height = c.FRONT.ta_height_mm
            self.profile = "track1-tangent-v1"
            return
        cfg = profile if isinstance(profile, dict) else json.loads(profile.read_text())
        self.size = tuple(cfg["size"])
        self.profile = cfg["profile"]
        self.K = np.array(cfg["raw_K"], float)
        self.D = np.array(cfg["raw_distortion_k1_k2_p1_p2_k3"], float)
        transform = np.array(cfg["camera_to_table_sapien_m"])
        # Raw landscape iPhone has table forward pointing right in the image.
        raw_axes = np.array([[0, 0, -1], [0, 1, 0], [1, 0, 0]])
        world_to_cv = raw_axes @ transform[:3, :3].T
        self.prior = np.r_[
            transform[:3, 3] * 1000 + HOME_ORIGIN,
            cv2.Rodrigues(world_to_cv.T @ c.CV_FROM_SIM)[0].ravel(),
        ]
        self.height = cfg.get("height_mm", c.FRONT.home_height_mm)

    def project(self, points, pose):
        xyz = np.einsum("ni,ji->nj", points - pose[:3], c.rotation(pose))
        return cv2.projectPoints(xyz, np.zeros(3), np.zeros(3), self.K, self.D)[0][:, 0]

    def rays(self, pixels):
        xy = cv2.undistortPoints(np.asarray(pixels, float), self.K, self.D)[:, 0]
        return np.c_[xy, np.ones(len(xy))]


def capture(camera, device):
    w, h = camera.size
    if camera.home:
        exe = shutil.which("ffmpeg") or "/opt/homebrew/bin/ffmpeg"
        result = subprocess.run(
            [
                exe,
                "-nostdin",
                "-hide_banner",
                "-loglevel",
                "error",
                "-f",
                "avfoundation",
                "-framerate",
                "30",
                "-video_size",
                f"{w}x{h}",
                "-pixel_format",
                "nv12",
                "-i",
                device + ":none",
                "-an",
                "-vf",
                r"select=eq(n\,29)",
                "-frames:v",
                "1",
                "-threads:v",
                "1",
                "-pix_fmt",
                "rgb24",
                "-f",
                "rawvideo",
                "pipe:1",
            ],
            capture_output=True,
            check=False,
            timeout=20,
        )
        if result.returncode or len(result.stdout) != w * h * 3:
            raise ValueError(
                result.stderr.decode(errors="replace")
                or "No frame from the regular iPhone camera."
            )
        return np.frombuffer(result.stdout, np.uint8).reshape(h, w, 3)
    cam = cv2.VideoCapture(device, cv2.CAP_V4L2)
    try:
        if not cam.isOpened():
            raise ValueError(
                f"Cannot open {device}. Close other previews and check the front camera path."
            )
        cam.set(cv2.CAP_PROP_FOURCC, cv2.VideoWriter_fourcc(*"MJPG"))
        cam.set(cv2.CAP_PROP_FRAME_WIDTH, w)
        cam.set(cv2.CAP_PROP_FRAME_HEIGHT, h)
        for _ in range(20):
            ok, frame = cam.read()
            if not ok:
                raise ValueError("No front frame received")
        return cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
    finally:
        cam.release()


def check_size(camera, image):
    if image.shape != (camera.size[1], camera.size[0], 3):
        raise ValueError(
            f"Expected native {camera.size} pixels, got {image.shape[1::-1]}. Check camera mode."
        )


def outline(camera, image, xy, pose):
    preview = image.copy()
    uv = camera.project(np.c_[xy, np.zeros(4)], pose)
    cv2.polylines(
        preview, [np.rint(uv).astype(np.int32)], True, (0, 235, 255), 2, cv2.LINE_AA
    )
    return preview


def uncovered(camera, folder, image, task, side):
    check_size(camera, image)
    c.save_rgb(folder / "front.png", image)
    xy = c.square_edges(image, camera.prior, side, project_fn=camera.project)
    c.save_rgb(folder / "square.png", outline(camera, image, xy, camera.prior))
    c.save_json(
        folder / "capture.json",
        {"task": task, "uncovered_square": side, "profile": camera.profile},
    )


def covered(camera, folder, image, task, side, bar, reference):
    check_size(camera, image)
    c.save_rgb(folder / "front.png", image)
    if not camera.home:
        c.calibrate(folder, image, task, checker=bar, reference=reference, side=side)
        return c.load_pose(folder)
    provisional, quality = c.fit_checker(
        image,
        camera.prior,
        side,
        bar,
        project_fn=camera.project,
        rays_fn=camera.rays,
        height_mm=camera.height,
    )
    before = c.read_rgb(reference / "front.png")
    observed = c.square_edges(before, provisional, side, project_fn=camera.project)
    pose = c.align_square(observed, provisional, side, quality, reference)
    c.save_rgb(
        folder / "square_overlay.png",
        outline(camera, before, c.square_corners(side), pose),
    )
    xy = c.checker_world(quality)
    preview = image.copy()
    for px in camera.project(np.c_[xy, np.zeros(len(xy))], pose):
        cv2.drawMarker(
            preview,
            tuple(np.rint(px).astype(int)),
            (255, 60, 70),
            cv2.MARKER_CROSS,
            12,
            2,
        )
    c.save_rgb(folder / "overlay.png", preview)
    edges = np.linalg.norm(observed - np.roll(observed, 1, axis=0), axis=1)
    delta = pose[:3] - camera.prior[:3]
    turn = np.rad2deg(
        np.linalg.norm(cv2.Rodrigues(c.rotation(pose) @ c.rotation(camera.prior).T)[0])
    )
    result = {
        "setup": "home",
        "reference": camera.profile,
        "size": camera.size,
        "raw_K": camera.K.tolist(),
        "distortion": camera.D.tolist(),
        "checker_fit": quality,
        "table_frame": "mm from chair edge on arm centerline, x away, y left, z up",
        "camera_center_mm": (pose[:3] - HOME_ORIGIN).tolist(),
        "world_to_cv_rotation": c.rotation(pose).tolist(),
        "delta_from_saved_mm": delta.tolist(),
        "rotation_change_deg": float(turn),
        "opening_depth_width_mm": [float(edges[::2].mean()), float(edges[1::2].mean())],
    }
    # Separate name prevents the TA policy exporter from treating raw home pixels as TA input.
    c.save_json(folder / "home_calibration.json", result)
    print(
        f"Change from {camera.profile} in mm {delta.round(2)}, rotation {turn:.2f} degrees."
    )
    print(
        "Estimated opening depth and width in mm",
        np.round(result["opening_depth_width_mm"], 2),
    )
    return result, pose


def ask(prompt):
    answer = input(prompt + " ").strip()
    if answer.lower() in ("q", "quit"):
        raise KeyboardInterrupt
    return answer.lower()


def preview(path, show):
    print(path)
    viewer = shutil.which("open" if sys.platform == "darwin" else "xdg-open")
    if show and viewer:
        subprocess.Popen(
            [viewer, str(path)], stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL
        )


def main():
    parser = argparse.ArgumentParser(prog="calibrate.sh", description=__doc__)
    parser.add_argument("--setup", required=True, choices=("home", "ta"))
    parser.add_argument(
        "--device", help="Regular iPhone camera name or Linux front video device"
    )
    parser.add_argument("--task", choices=("lift", "stack", "sort"), default="lift")
    parser.add_argument("--side", choices=("left", "right"), default="right")
    parser.add_argument(
        "--bar-mm", type=float, help="Measured length of the 100 mm bar"
    )
    parser.add_argument(
        "--out",
        type=Path,
        default=Path(os.getenv("SO101_CALIB_DIR", "runs/stationary")),
    )
    parser.add_argument(
        "--no-preview",
        action="store_true",
        help="Print image paths without opening a viewer",
    )
    parser.add_argument(
        "--images",
        nargs="+",
        type=Path,
        help="Offline test with empty image then one or more board images",
    )
    args = parser.parse_args()
    if (
        args.side == "left"
        and args.task != "sort"
        or args.setup == "home"
        and args.task == "sort"
    ):
        parser.error("Left requires TA Sort. Home has one right arm.")
    if args.images and len(args.images) < 2:
        parser.error("Supply an uncovered image followed by the checkerboard image(s).")
    camera = Front(args.setup, args.task)
    device = args.device or ("iPhone Camera" if camera.home else "/dev/video4")
    args.out.mkdir(parents=True, exist_ok=True)
    root = Path(tempfile.mkdtemp(prefix=args.setup + "-", dir=args.out.resolve()))
    print("Stationary calibration. No robot or wrist access. Press q to quit.")
    print(
        "Input", "saved images" if args.images else device, camera.size, camera.profile
    )
    print("Session", root)
    bar = args.bar_mm
    while bar is None:
        text = ask(
            "Measured length of the 100 mm bar in mm"
            + (" [96 for the same home print]" if camera.home else "")
            + "?"
        )
        try:
            bar = float(text or "96") if camera.home else float(text)
            c.checker_pitch(bar)
        except ValueError:
            print(f"Enter a number from {c.FRONT.bar_mm[0]} to {c.FRONT.bar_mm[1]}.")
            bar = None
    print(f"Using {bar:g} mm bar, {c.checker_pitch(bar):.2f} mm squares.")
    frames = iter(args.images or [])

    def shot():
        return c.read_rgb(next(frames)) if args.images else capture(camera, device)

    def folder(prefix):
        return Path(tempfile.mkdtemp(prefix=prefix + "-", dir=root))

    first = None
    accepted = []
    while True:
        try:
            if first is None:
                print(
                    f"1. Clear the {args.side} taped square. Keep the arm and front camera still."
                )
                if not args.images:
                    ask("Press Enter for the uncovered photo.")
                ref = folder("empty")
                uncovered(camera, ref, shot(), args.task, args.side)
                preview(ref / "square.png", not args.no_preview)
                if (
                    not args.images
                    and ask("Do the cyan lines follow all four inside edges? [y/N]")
                    != "y"
                ):
                    continue
                first = ref
            print(
                "2. Center the uncut grid over the square, long axis away from the base."
            )
            print(
                "Put the short edge with black squares at both ends nearest the base. Show the far white margin."
            )
            if not args.images:
                ask("Press Enter for the checkerboard photo.")
            run = folder("board")
            result, pose = covered(
                camera, run, shot(), args.task, args.side, bar, first
            )
            for name in ("overlay.png", "square_overlay.png"):
                preview(run / name, not args.no_preview)
            print(
                f"Held-out 95th percentile error {result['checker_fit']['p95_mm']:.2f} mm."
            )
            if (
                not args.images
                and ask("Do red crosses match corners and cyan lines match tape? [y/N]")
                != "y"
            ):
                continue
            xy = c.square_corners(args.side)
            points = camera.project(np.c_[xy, np.zeros(4)], pose)
            if accepted:
                print(
                    f"Max projected corner shift from first fit {np.linalg.norm(points - accepted[0][1], axis=1).max():.2f} px."
                )
            accepted.append((run, points))
            print("Accepted", run)
            if args.images:
                if len(accepted) == len(args.images) - 1:
                    break
            elif ask("Capture the sheet again without moving the camera? [y/N]") != "y":
                break
        except (ValueError, OSError, cv2.error, subprocess.TimeoutExpired) as exc:
            if args.images:
                raise
            print("Capture failed.", exc)
            answer = ask(
                "Enter to retry, r to restart with an empty square, q to quit."
            )
            if answer == "r":
                first = None
                accepted = []
    print(f"Finished {len(accepted)} fit(s) in {root}. No settings changed.")


if __name__ == "__main__":
    try:
        main()
    except (KeyboardInterrupt, EOFError):
        sys.exit("Stopped. No settings changed.")
    except (ValueError, OSError, cv2.error) as error:
        sys.exit(str(error))
