"""Replay an automatic calibration in the two-arm simulator."""

import json
import time
from dataclasses import dataclass
from pathlib import Path

import cv2
import numpy as np

from scripts.view_ta import Camera, render
from so101.simulator.wrist import OPTICAL

from .automatic import OUTPUT, SIDES, SimFollower, make_scene

TITLE = "SO-101 automatic calibration"
# Set to a run directory to replay a particular experiment.
RUN = None
STAGES = ("pilot", "recovery", "fit", "validation")
ESTIMATES = {
    "initial": ((165, 38, 255), "Initial prediction"),
    "fitted": ((255, 217, 31), "Fitted prediction"),
}
FRAME_PERIOD = 0.9


@dataclass
class Capture:
    side: str
    stage: str
    path: Path
    raw: np.ndarray
    pixels: np.ndarray
    target: str


def load_run():
    if RUN is None:
        reports = sorted(
            OUTPUT.glob("run-*/report.json"),
            key=lambda path: path.stat().st_mtime_ns,
            reverse=True,
        )
    else:
        reports = [Path(RUN) / "report.json"]
    for report in reports:
        results = json.loads(report.read_text())
        if results.get("reference") == "tape_grid":
            break
    else:
        raise SystemExit("Run calibration.automatic to record a tape-grid calibration.")
    captures = []
    for side in SIDES:
        for stage in STAGES:
            manifest = report.parent / side / f"{stage}.json"
            if not manifest.is_file():
                continue
            for row in json.loads(manifest.read_text()):
                if row["status"] == "accepted":
                    captures.append(
                        Capture(
                            side,
                            stage,
                            manifest.parent / row["image"],
                            np.array(row["q"]),
                            np.array(row["pixels"]),
                            row["target"],
                        )
                    )
    if not captures:
        raise SystemExit(f"No accepted poses in {report.parent}")
    print(f"Replaying {report.parent}", flush=True)
    return captures, results


def text(frame, value, point, color=(244, 242, 237), size=0.55):
    cv2.putText(
        frame, value, point, cv2.FONT_HERSHEY_SIMPLEX, size, color, 1, cv2.LINE_AA
    )


class Playback:
    def __init__(self, env, captures, results):
        self.world = env.world
        self.followers = {
            side: SimFollower(self.world, env.station, side) for side in SIDES
        }
        self.captures = captures
        self.results = results
        self.camera = Camera(env.config.operator_view, overview=True)
        self.eye = self.world.scene.add_camera(
            "Calibration overview", 720, 480, np.deg2rad(44), 0.005, 5
        )
        self.predictions = {}
        self.index = 0
        self.wrist = None
        self.set_pose(0)

    def set_pose(self, index):
        self.index = index % len(self.captures)
        capture = self.captures[self.index]
        for follower in self.followers.values():
            follower.park()
        follower = self.followers[capture.side]
        if not follower.set_raw_pose(capture.raw):
            raise ValueError(f"Recorded pose exceeds simulator limits: {capture.path}")

        for name in ESTIMATES:
            offsets = self.results[capture.side][f"{name}_joint_deg_and_base_mm"]
            self.predictions[name] = follower.geometry.hand(
                capture.raw, np.array(offsets)
            )[:3, 3]

        self.wrist = cv2.imread(str(capture.path))
        if self.wrist is None:
            raise OSError(f"Could not read {capture.path}")
        quad = np.rint(capture.pixels).astype(np.int32)
        cv2.polylines(self.wrist, [quad], True, (125, 246, 130), 2, cv2.LINE_AA)
        for px in quad:
            cv2.circle(self.wrist, tuple(px), 4, (125, 246, 130), -1, cv2.LINE_AA)

    def mark_predictions(self, overview):
        pose = self.eye.get_global_pose().to_transformation_matrix()
        projection = self.eye.get_intrinsic_matrix()
        visible = {}
        for name, position in self.predictions.items():
            optical = (position - pose[:3, 3]) @ pose[:3, :3] @ OPTICAL
            if optical[2] <= 0.005:
                continue
            pixel = (projection @ optical)[:2] / optical[2]
            if np.all(pixel >= 0) and np.all(pixel < overview.shape[:2][::-1]):
                visible[name] = tuple(np.rint(pixel).astype(int))
        if len(visible) == len(ESTIMATES):
            cv2.line(overview, *visible.values(), (40, 36, 32), 2, cv2.LINE_AA)
        for name, pixel in visible.items():
            cv2.circle(overview, pixel, 6, (40, 36, 32), -1, cv2.LINE_AA)
            cv2.circle(overview, pixel, 4, ESTIMATES[name][0], -1, cv2.LINE_AA)

    def draw(self, playing):
        capture = self.captures[self.index]
        metrics = self.results[capture.side]
        overview = render(self.world, self.eye, self.camera.pose(), "free")
        overview = cv2.cvtColor(overview, cv2.COLOR_RGB2BGR)
        self.mark_predictions(overview)
        wrist = cv2.resize(self.wrist, (640, 480), interpolation=cv2.INTER_AREA)
        frame = cv2.copyMakeBorder(
            np.hstack((overview, wrist)),
            36,
            76,
            0,
            0,
            cv2.BORDER_CONSTANT,
            value=(29, 26, 24),
        )
        text(frame, "TA simulator", (16, 24), size=0.66)
        label = (
            "Validation"
            if capture.stage == "validation"
            else capture.stage.capitalize() + " scan"
        )
        text(
            frame,
            f"{capture.side.capitalize()} wrist  |  {label}  |  {capture.target}",
            (736, 24),
            size=0.66,
        )

        for x, (color, label) in zip((17, 205), ESTIMATES.values(), strict=True):
            cv2.circle(frame, (x + 5, 534), 5, color, -1, cv2.LINE_AA)
            text(frame, label, (x + 17, 540))
        before = metrics["initial_vs_wrist_mm"]["rms"]
        after = metrics["estimated_position_error_mm"]["rms"]
        text(
            frame,
            f"Held-out wrist RMS  {before:.2f} to {after:.2f} mm",
            (736, 540),
            size=0.6,
        )
        action = "Pause" if playing else "Play"
        text(
            frame,
            f"Space {action}   J/L Step   Drag Look   Shift-drag Orbit   R Reset   Esc Exit",
            (17, 573),
            (198, 193, 186),
        )
        text(frame, f"Pose {self.index + 1} / {len(self.captures)}", (736, 573))
        return frame


def main():
    captures, results = load_run()
    env = make_scene()
    try:
        env.reset(seed=3)
        player = Playback(env, captures, results)
        cv2.namedWindow(TITLE, cv2.WINDOW_NORMAL)
        cv2.resizeWindow(TITLE, 1360, 592)
        cv2.setMouseCallback(TITLE, player.camera.mouse)
        playing, changed = True, True
        deadline = time.monotonic() + FRAME_PERIOD
        while True:
            now = time.monotonic()
            if playing and now >= deadline:
                player.set_pose(player.index + 1)
                changed = True
                deadline = now + FRAME_PERIOD
            if changed or player.camera.changed:
                cv2.imshow(TITLE, player.draw(playing))
                changed = player.camera.changed = False
            code = cv2.waitKey(25) & 255
            if code == 27 or cv2.getWindowProperty(TITLE, cv2.WND_PROP_VISIBLE) < 1:
                return
            key = chr(code).lower()
            if key == " ":
                playing = not playing
                deadline = time.monotonic() + FRAME_PERIOD
                changed = True
            elif key in "jl":
                playing, changed = False, True
                player.set_pose(player.index + (1 if key == "l" else -1))
            elif key in "wasdqer+-=":
                player.camera.move(key)
    finally:
        cv2.destroyAllWindows()
        env.close()


if __name__ == "__main__":
    main()
