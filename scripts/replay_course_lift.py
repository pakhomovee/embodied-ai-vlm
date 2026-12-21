"""Test the reset pose and three red placements in SAPIEN via the course policy interface."""

import argparse
import json
from pathlib import Path
from subprocess import PIPE, Popen

import cv2 as cv
import numpy as np

from scripts import replay_lift_control as r
from scripts.check_course_home import POLICY, Controller
from scripts.lift_home import CONFIG, validate
from so101.simulator.cameras import look_at


class Replay:
    def __init__(self, scene, directory, depth):
        self.scene = scene
        self.depth = depth
        self.cam = scene.add_camera("Side view", 960, 608, np.deg2rad(40), 0.005, 3)
        self.cam.entity.pose = look_at([0.365, -0.46, 0.21], [0.163, 0.0, 0.122])
        directory.mkdir(parents=True, exist_ok=True)
        self.path = directory / f"lift-{depth}.mp4"
        self.process = Popen(
            [
                "ffmpeg",
                "-nostdin",
                "-loglevel",
                "error",
                "-f",
                "rawvideo",
                "-pix_fmt",
                "rgb24",
                "-video_size",
                "1440x800",
                "-framerate",
                "30",
                "-i",
                "pipe:0",
                "-c:v",
                "libx264",
                "-crf",
                "17",
                "-preset",
                "veryfast",
                "-pix_fmt",
                "yuv420p",
                "-movflags",
                "+faststart",
                "-n",
                str(self.path),
            ],
            stdin=PIPE,
        )

    def capture(self, images, info, row):
        self.scene.update_render()
        self.cam.take_picture()
        frame = np.full((800, 1440, 3), (18, 28, 40), np.uint8)
        frame[88:696, :960] = (self.cam.get_picture("Color")[:, :, :3].clip(0, 1) * 255).astype(np.uint8)

        def label(t, x, y, size, color=(244, 248, 249), bold=1):
            cv.putText(frame, t, (x, y), cv.FONT_HERSHEY_DUPLEX, size, color, bold, cv.LINE_AA)

        mint = (117, 235, 201)
        label("MT-01   /   LIFT", 30, 57, 1.05, mint, 2)
        label("SIMULATION" + row.get("phase", ""), 391, 55, 0.75)
        label(f"Cube depth    {self.depth} mm", 790, 55, 0.75)
        label(f"{row['steps'] / 30:05.2f} s", 1253, 55, 0.88, mint)
        for name, y in (("front", 88), ("wrist", 394)):
            frame[y : y + 300, 1000:1400] = cv.resize(images[name], (400, 300), interpolation=cv.INTER_AREA)
            cv.rectangle(frame, (1000, y), (1185, y + 34), (18, 28, 40), -1)
            label(name.upper() + " INPUT", 1010, y + 23, 0.52, mint)
        height = max(0, 1000 * info["bottom_height_m"])
        label(f"Cube clearance    {height:4.1f} mm", 30, 749, 0.81)
        label(f"Peak    {row['lift_mm']:4.1f} mm", 530, 749, 0.81)
        status = info["reason"] or ("grasped" if info["grasped"] else "running")
        label(status.upper(), 1156, 749, 0.84, mint if status != "timeout" else (255, 190, 89), 2)
        cv.rectangle(frame, (30, 774), (1408, 779), (65, 82, 100), -1)
        cv.rectangle(frame, (30, 774), (30 + round(1378 * row["steps"] / 390), 779), mint, -1)
        self.process.stdin.write(frame.tobytes())

    def close(self):
        self.process.stdin.close()
        if self.process.wait() != 0:
            raise RuntimeError(f"Unable to encode {self.path}")


def main():
    import robot_console

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--video-dir", type=Path)
    group = parser.add_mutually_exclusive_group()
    group.add_argument(
        "--course-home", action="store_true", help="Use the calibrated course Lift home target"
    )
    group.add_argument("--staged-home", action="store_true", help="Use the proposed higher Lift reset pose")
    args = parser.parse_args()
    q0 = np.array([2059, 1125, 2868, 2733, 2092, 2361])
    if args.course_home or args.staged_home:
        validate()
        q0 = np.asarray(CONFIG["staged_ticks" if args.staged_home else "target_ticks"])
    p = r.read("installed-home-right.json")
    state = r.normalized(p, q0)
    bias = r.estimated_angle_difference(p, q0, r.read("anchored/fit.json"))
    ctrl = Controller({}, {}, submission=POLICY, normalized=False)
    ctrl.policy.reset("lift")
    for xy in ([250, 2], [253, 2], [247, 2]):
        ctrl.policy.policy.reset()
        env = r.LiftEnv()
        env.config.max_steps = 390
        env.capture_images = False
        env.station.arm.right_home_deg = (state[:5] + bias[:5]).tolist()
        env.station.arm.right_open_pct = float(state[5])
        video = None
        try:
            r.home.reset_home(env, {"red": xy})
            env.drives["right"] = r.SimulatedReadout(env.drives["right"], bias)
            obs = env.observe()
            camera = r.extra_views(env, r.read("anchored/sim-camera.json"))["fitted"]
            if args.video_dir:
                video = Replay(env.world.scene, args.video_dir, xy[0])
            row = {"xy": xy, "lift_mm": 0.0, "grasp": False}
            while not env.done:
                ticks = r.encoders(p, obs["state"]["right_arm"])
                q = r.normalized(p, ticks)
                if env.steps % 5 == 0:
                    front = env.world.images()["front"]  # Update the scene before sampling either view.
                    camera.take_picture()
                    wrist = (camera.get_picture("Color")[:, :, :3].clip(0, 1) * 255).astype(np.uint8)
                    images = {"front": front, "wrist": r.home.balance(wrist)}
                target = ctrl.action(
                    {
                        "images": images,
                        "state": {"right_arm": q},
                        "task": {"prompt": robot_console.TASKS["lift"].prompt},
                    },
                    1,
                )[0]
                if env.steps == 0:
                    row.update(ticks=ticks.tolist(), first=(r.encoders(p, target) - ticks).tolist())
                obs, _, _, _, info = env.step(target)
                row.update(
                    steps=env.steps,
                    reason=info["reason"],
                    lift_mm=round(max(row["lift_mm"], 1000 * float(info["bottom_height_m"])), 2),
                    grasp=bool(row["grasp"] or info["grasped"]),
                )
                if video:
                    video.capture(images, info, row)
            print(json.dumps(row), flush=True)
        finally:
            if video:
                video.close()
            env.close()


if __name__ == "__main__":
    main()
