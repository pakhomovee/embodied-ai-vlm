"""Home TA console. Live camera preview on launch, real follower on operator commands."""

import argparse
import logging
import os
import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
PROJECT = HERE.parent
TA = PROJECT / "simulator-ta-interface"
sys.path[:0] = [
    str(TA / "src"),
    str(TA / "guidance/track1_details/robot_console2/scripts"),
    str(PROJECT),
]
# The pilot's LeRobot environment and the scripted policy's dependencies are separate.
for extra in (
    PROJECT / "runs/team-console-deps",
    PROJECT / "scripts/h0/.venv/lib/python3.12/site-packages",
    PROJECT / ".venv" / "lib" / f"python{sys.version_info.major}.{sys.version_info.minor}" / "site-packages",
):
    if extra.is_dir():
        sys.path.append(str(extra))

import robot_console as console
from scripts.align_iphone import LocalVideo
from recording import Take

SIDE = "right_arm"
POLICY = HERE / "scripted_policy/scripted_policy_eval.py"
LUCA_POLICY = HERE / "home_luca/luca_policy_eval.py"
WALL = HERE / "home_wall.py"
PORT = "/dev/cu.usbmodem5B901009721"


def capture(device, pixel_format, frames, stop):
    """AVFoundation camera producer with the TA console's BGR and timestamp convention."""
    width, height = (1280, 720) if pixel_format == "nv12" else (640, 480)
    while not stop.is_set():
        video = LocalVideo(device, width, height, pixel_format, single_thread_output=True)
        try:
            while not stop.wait(0.003) and video.thread.is_alive():
                sample = video.latest
                if sample is not None:
                    frames[device] = sample
        finally:
            video.close()
            frames.pop(device, None)
        stop.wait(1)


class CopyFinished(Exception):
    """End the console loop while retaining its normal disconnect cleanup."""


class WallFinished(Exception):
    """Stop when Luca reports completion or an unreadable reference."""


class HomeController(console.Controller):
    def __init__(self, args):
        super().__init__(
            {SIDE: (args.port, args.id)},
            {},
            args.policy.resolve(),
            simulation=None,
            normalized=not args.degrees,
        )
        self.camera_ports = {"front": args.phone, "right_wrist": args.wrist}
        self.initial_task = "tower" if getattr(args, "home_copy", False) else "lift"
        if self.submission == WALL:
            self.initial_task = "wall"
        self.record = getattr(args, "record", False)
        self.take = None

    def images(self, task_name):
        if task_name == "wall":
            return {key: console.cv2.cvtColor(frame, console.cv2.COLOR_BGR2RGB)
                    for key, (_, frame) in self.camera_samples(console.TASKS["wall"]).items()}
        if task_name != "tower":
            return super().images(task_name)
        images = {}
        for key, (stamp, bgr) in self.camera_samples(console.TASKS[task_name]).items():
            images[key] = console.cv2.cvtColor(self.prepare_frame(bgr), console.cv2.COLOR_BGR2RGB)
            images[key + "_t"] = stamp
        images["t"] = time.monotonic()
        return images

    def action(self, observation, count):
        if observation["task"]["name"] == "wall":
            targets = super().action(observation, count)
            if self.policy.policy.done:
                raise WallFinished(self.policy.policy.message)
            return targets
        if observation["task"]["name"] != "tower":
            return super().action(observation, count)
        try:
            targets = super().action(observation, count)
        finally:
            # Preserve the last rejection even if this action raises StopMotion.
            adapter = getattr(self.policy, "policy", None)
            tower = getattr(adapter, "tower", None)
            if tower is not None:
                events = tower.controller.log
                for event in events[tower.reported:]:
                    console.log_run("home_copy", phase=tower.controller.phase, message=event)
                tower.reported = len(events)
        if tower is not None and tower.controller.done:
            raise CopyFinished
        return targets

    def execute_operation(self, operation, name):
        if name == "wall" and operation != "release" and (self.submission != WALL or self.normalized):
            raise RuntimeError("Use Home Luca Wall.command with the Wall policy in degree mode")
        if name == "tower" and operation != "release" and self.submission != LUCA_POLICY:
            raise RuntimeError("Select the home Luca policy for Tower")
        take = None
        if self.record and operation == "run":
            take = Take(name, self.frames, self.camera_ports)
            take.start()
            self.take = take
        try:
            result = super().execute_operation(operation, name)
            if name == "tower" and operation == "run":
                return "Tower timed out without camera confirmation. Follower holding its last target."
            return result
        except WallFinished as finished:
            return f"Wall controller: {finished}. Follower holding its last target."
        except CopyFinished:
            return "Copy confirmed by camera. Follower holding its last target."
        finally:
            if take is not None:
                take.finish()

    def camera_workers(self):
        return console.CameraWorkers(self.frames, capture)

    def open_robots(self, sides, robots, *, normalized=False):
        super().open_robots(sides, robots, normalized=normalized)
        # Match the simulator adapter for Lift as well as Stack.
        if normalized and self.policy is not None and self.policy.policy is not None:
            self.policy.set_normalized_scales(self.scales)


class HomeConsole(console.Console):
    def select_task(self, _event=None):
        if self.controller.initial_task is not None:
            self.task.set(self.controller.initial_task)
            self.controller.initial_task = None
        super().select_task(_event)

    def build_port_controls(self, card):
        # The TA port picker is Linux-specific. Select Mac devices with the CLI.
        self.port_inputs = {}
        self.arm_ids = {}
        port, ident = self.controller.arms[SIDE]
        for message in ("Home  /  Right follower", port, f"Calibration   {ident}"):
            console.ttk.Label(card, text=message, style="Meta.TLabel").pack(anchor="w")

        if self.controller.submission == WALL:
            console.ttk.Label(card, text="Wall · no time limit · Esc to stop", style="Meta.TLabel").pack(anchor="w")
        if self.controller.record:
            self.video_status = console.ttk.Label(card, style="Meta.TLabel")
            self.video_status.pack(anchor="w", pady=(6, 0))

    def tick(self):
        if self.controller.record:
            take = self.controller.take
            self.video_status.configure(text=take.status if take else "Video ready · records on Run")
        super().tick()

    def selected_ports(self):
        return self.controller.camera_ports, self.controller.arms


def probe(controller):
    """Read the actual calibration and encoders. No torque, target, or configuration writes."""
    robots = {}
    try:
        controller.open_robots([SIDE], robots, normalized=controller.normalized)
        robot = robots[SIDE]
        print("Calibration", robot.calibration_fpath, flush=True)
        print("Torque", robot.bus.sync_read("Torque_Enable", normalize=False), flush=True)
        print("Measured", controller.read_state(robots)[SIDE], flush=True)
        print("Scales", controller.scales, flush=True)
    finally:
        for robot in robots.values():
            if robot.bus.is_connected:
                robot.bus.disconnect(disable_torque=False)


STANDARD_TASKS = {name: console.TASKS[name] for name in ("lift", "stack")}


def configure(luca=False, wall=False):
    console.TASKS = STANDARD_TASKS.copy()
    if wall:
        from src.so101.simulator.home_copy import START
        console.TASKS = {"wall": console.Task("copy the reference wall", {SIDE: tuple(START)},
                                             run_seconds=float("inf"))}
    if luca:
        from home_luca.tower import PROMPT, START
        console.TASKS["tower"] = console.Task(PROMPT, {SIDE: tuple(START)}, run_seconds=195)
    console.ARM_LABELS = {SIDE: "Right arm"}
    console.CAMERA_ROLES = {
        "front": ("iPhone Camera", "Home overhead", "nv12"),
        "right_wrist": ("USB HD Camera", "Right wrist", "uyvy422"),
    }


def parse_args(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--port", default=os.getenv("SO101_PORT", PORT))
    parser.add_argument("--id", default="home_right")
    parser.add_argument("--phone", default="iPhone Camera")
    parser.add_argument("--wrist", default="USB HD Camera")
    selection = parser.add_mutually_exclusive_group()
    selection.add_argument("--policy", type=Path, default=POLICY)
    selection.add_argument("--luca", dest="policy", action="store_const", const=LUCA_POLICY,
                           help="Use Luca’s Lift, Stack and Tower with home calibration")
    parser.add_argument("--degrees", action="store_true")
    parser.add_argument("--record", action="store_true", help="Save both cameras for each policy run")
    parser.add_argument(
        "--probe", action="store_true", help="Read calibration and encoders, then exit"
    )
    parser.add_argument("--cameras", action="store_true", help="Check RGB feeds only, then exit")
    parser.add_argument("--home-copy", action="store_true", help="Open Luca’s controller with Tower selected")
    args = parser.parse_args(argv)
    if args.home_copy:
        if args.policy.resolve() not in (POLICY, LUCA_POLICY):
            parser.error("--home-copy requires the home Luca policy")
        args.policy = LUCA_POLICY
    if args.policy.resolve() == WALL:
        args.degrees = True
    return args


def main():
    args = parse_args()
    configure(luca=args.policy.resolve() == LUCA_POLICY, wall=args.policy.resolve() == WALL)
    controller = HomeController(args)
    if args.probe:
        probe(controller)
        return
    if args.cameras:
        workers = controller.camera_workers()
        try:
            workers.update(controller.camera_ports)
            deadline = time.monotonic() + 15
            while time.monotonic() < deadline and len(controller.frames) < 2:
                time.sleep(0.05)
            images = controller.images(controller.initial_task)
            for name in ("front", "wrist"):
                img = images[name]
                print(name, img.shape, img.dtype, float(img.std()))
        finally:
            workers.close()
        return
    if console.GUI_IMPORT_ERROR:
        raise RuntimeError(console.GUI_IMPORT_ERROR)
    log = HERE / "outputs" / time.strftime("console-%Y%m%d-%H%M%S.jsonl")
    log.parent.mkdir(exist_ok=True)
    console.RUN_LOG.setLevel(logging.INFO)
    console.RUN_LOG.propagate = False
    console.RUN_LOG.addHandler(logging.FileHandler(log, encoding="utf-8"))
    print(f"Physical SO-101  /  {args.port}  /  {args.id}  /  {log}", flush=True)
    root = console.tk.Tk()
    window = HomeConsole(root, controller)
    try:
        root.mainloop()
    finally:
        controller.gate.latched.set()
        window.cameras.close()


if __name__ == "__main__":
    main()
