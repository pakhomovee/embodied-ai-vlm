"""Explore the calibrated TA station, optionally during a recorded demonstration."""

import argparse
import time
from pathlib import Path

import cv2
import numpy as np

from scripts.replay_ta_fixed import ENVS, cases, initialize, replay_env, replay_frames
from so101.simulator import fingers
from so101.simulator.cameras import Orbit


class Camera(Orbit):
    """Translate the eye and target together. Drag to look around a fixed eye."""

    def __init__(self, config, *, overview=False):
        super().__init__(config)
        if overview:
            # Frame the full two-arm rig including the boom.
            self.target[2] = 0.15
            self.distance = 1.0
            self.yaw, self.elevation = np.deg2rad([-40, 30])
        self.home = (self.target.copy(), self.distance, self.yaw, self.elevation)
        self.changed = True

    def move(self, key):
        if key == "r":
            target, self.distance, self.yaw, self.elevation = self.home
            self.target = target.copy()
        elif key in ("+", "=", "-"):
            self.zoom(1.15 if key == "-" else 1 / 1.15)
        else:
            axes = self.pose().to_transformation_matrix()
            forward, left, up = axes[:3, 0], axes[:3, 1], np.array([0, 0, 1])
            moves = {
                "w": forward,
                "s": -forward,
                "a": left,
                "d": -left,
                "q": -up,
                "e": up,
            }
            if key not in moves:
                return
            self.target += moves[key] * min(0.035, self.distance * 0.06)
        self.changed = True

    def mouse(self, event, x, y, flags, param):
        if event == cv2.EVENT_MOUSEWHEEL:
            self.zoom(1 / 1.12 if 0 < (flags >> 16) < 32768 else 1.12)
            return
        # Shift-drag orbits the target. An ordinary drag rotates in place.
        look = (
            event == cv2.EVENT_MOUSEMOVE
            and flags & cv2.EVENT_FLAG_LBUTTON
            and not flags & cv2.EVENT_FLAG_SHIFTKEY
        )
        if look:
            eye = self.pose().p.copy()
        super().mouse(event, x, y, flags, param)
        if look:
            self.target += eye - self.pose().p


def render(world, camera, pose, view):
    if view != "free":
        return world.images(dual_arm=view.endswith("_wrist"))[view]
    camera.entity.pose = pose
    world.scene.update_render()
    camera.take_picture()
    color = camera.get_picture("Color")[:, :, :3]
    return (color.clip(0, 1) * 255).astype(np.uint8)


def explore(env, title, frames, snapshot=None):
    camera = Camera(env.config.operator_view, overview=env.task == "sort")
    scene = env.world.scene
    eye = scene.add_camera("Free", 1152, 720, np.deg2rad(45), 0.005, 5)
    views = ["free", "front"]
    views.extend(["left_wrist", "right_wrist"] if env.task == "sort" else ["wrist"])
    if snapshot:
        image = render(env.world, eye, camera.pose(), "free")
        if not cv2.imwrite(str(snapshot), cv2.cvtColor(image, cv2.COLOR_RGB2BGR)):
            raise OSError(f"Could not write {snapshot}")
        return

    view = "free"
    playing = step = False
    next_frame = 0.0
    status = "Paused" if frames is not None else "Seeded scene"
    cv2.namedWindow(title, cv2.WINDOW_AUTOSIZE)
    cv2.setMouseCallback(title, camera.mouse)
    try:
        while True:
            now = time.monotonic()
            if frames is not None and (step or (playing and now >= next_frame)):
                outcome = next(frames, "End of recording")
                if outcome:
                    frames, playing = None, False
                    status = (
                        "Miss" if outcome == "End of recording" else outcome.title()
                    )
                next_frame = now + 1 / env.config.control_hz
                step, camera.changed = False, True
            if camera.changed:
                rgb = render(env.world, eye, camera.pose(), view)
                frame = cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR)
                if view != "free":
                    frame = cv2.resize(
                        frame, (960, 720), interpolation=cv2.INTER_LINEAR
                    )
                frame = cv2.copyMakeBorder(
                    frame, 0, 66, 0, 0, cv2.BORDER_CONSTANT, value=(35, 29, 21)
                )
                seconds = env.physics_ticks / env.station.scene.physics_hz
                state = "Playing" if playing else status
                line = f"{view.replace('_', ' ').title()}    /    {state}    {seconds:.2f} s"
                if frames is not None:
                    line += "     Space  play/pause     .  step"
                line += "     " + "   ".join(
                    f"{i} {v.replace('_', ' ')}" for i, v in enumerate(views)
                )
                help_text = "WASD fly   Q/E down/up   Drag look   Shift-drag orbit   +/- zoom   R recenter   Esc exit"
                for y, text in enumerate((line, help_text)):
                    cv2.putText(
                        frame,
                        text,
                        (16, 745 + y * 27),
                        cv2.FONT_HERSHEY_SIMPLEX,
                        0.55,
                        (221, 240, 231),
                        1,
                        cv2.LINE_AA,
                    )
                cv2.imshow(title, frame)
                camera.changed = False
            code = cv2.waitKey(8 if playing else 20)
            if code == 27 or cv2.getWindowProperty(title, cv2.WND_PROP_VISIBLE) < 1:
                break
            if code < 0:
                continue
            key = chr(code & 255).lower()
            if key in (" ", ".") and frames is not None:
                step = key == "."
                playing = not step and not playing
                next_frame = 0.0
                camera.changed = True
            elif key in "0123" and int(key) < len(views):
                view = views[int(key)]
                camera.changed = True
            elif key in "wasdqer+-=":
                view = "free"
                camera.move(key)
    finally:
        cv2.destroyAllWindows()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--setup", choices=["ta_contact", "ta_refined"], default="ta_refined")
    parser.add_argument("--task", choices=ENVS, default="sort")
    group = parser.add_mutually_exclusive_group()
    group.add_argument(
        "--seed", type=int, help="Randomized starting scene, no archive needed"
    )
    group.add_argument(
        "--episode", type=int, help="Recorded TA episode, requires lerobot-data"
    )
    parser.add_argument("--snapshot", type=Path, help="Write the initial view and exit")
    parser.add_argument("--refit-green", action="store_true", help="Experimental Sort replay placement")
    parser.add_argument("--finger-model", choices=fingers.MODELS, default="baseline")
    args = parser.parse_args()
    if args.finger_model != "baseline" and args.setup != "ta_contact":
        parser.error("Experimental fingers require --setup ta_contact")
    if args.refit_green and (args.setup != "ta_contact" or args.task not in (None, "sort")):
        parser.error("--refit-green requires ta_contact and Sort recordings")
    task, episode = args.task, args.episode
    if args.refit_green and episode is None:
        parser.error("--refit-green requires --episode")
    seed = 3 if args.seed is None else args.seed
    if episode is not None:
        row = cases(args.setup, green_fit=args.refit_green).get((task, episode))
        if row is None:
            parser.error(f"No {task} episode {episode} in the TA archive")
    env = replay_env(task, episode, args.setup)
    try:
        fingers.configure(env, args.finger_model)
        env.capture_images = False
        if episode is None:
            env.reset(seed=seed)
            frames, label = None, f"seed {seed}"
        else:
            frames = replay_frames(env, *initialize(env, row))
            label = f"episode {episode}"
        if args.finger_model != "baseline":
            label += f"  /  fingers {args.finger_model}"
        explore(env, f"TA  /  {task.title()}  /  {label}", frames, args.snapshot)
    finally:
        env.close()


if __name__ == "__main__":
    main()
