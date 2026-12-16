"""Track 1 desktop console for the local SO-101 followers."""

import json
import os
from dataclasses import dataclass
from pathlib import Path
import queue
import sys
import threading
import time

import cv2
import numpy as np

from camera_monitor import CAMERAS, capture
RATE = 30
PROMPT = "lift the cube"
JOINTS = ("shoulder_pan", "shoulder_lift", "elbow_flex", "wrist_flex", "wrist_roll", "gripper")

try:
    import tkinter as tk
    from tkinter import font as tkfont, ttk

    from PIL import Image, ImageTk

    from arm_port_finder import ArmPortFinder
except ImportError as error:
    GUI_IMPORT_ERROR = str(error)
else:
    GUI_IMPORT_ERROR = None

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from policy_adapter import PolicyFileAdapter

CAMERA_MAX_AGE = 0.4
CAMERA_START_TIMEOUT = 8.0
HOME_TOLERANCE = np.array([20, 18, 12, 12, 15, 8])
RESET_GRIPPER_OPEN = 50.0
RESET_TOLERANCE = np.full(6, 3.0)
RESET_STEP = np.array([1.5, 1.5, 1.5, 1.5, 1.5, 4.0])
RESET_PROGRESS = 0.5
RESET_STALL_READS = 30
ALL_JOINTS = slice(None)
CAMERA_ROLES = dict(zip(("left_wrist", "front", "right_wrist"), CAMERAS))
ARM_LABELS = {"left_arm": "Left arm", "right_arm": "Right arm"}


@dataclass(frozen=True)
class Task:
    prompt: str
    homes: dict
    seconds: int | None

    @property
    def camera_roles(self):
        if "left_arm" in self.homes:
            return {"front": "front", "left_wrist": "left_wrist", "right_wrist": "right_wrist"}
        return {"front": "front", "wrist": "right_wrist"}


@dataclass(frozen=True)
class ActionValues:
    raw: np.ndarray
    limited: np.ndarray
    sent: np.ndarray | None = None


# Mean first-frame joint positions from the local demonstrations, in policy order.
TASKS = {
    "lift": Task(PROMPT, {
        "right_arm": (8.16, -89.46, 88.48, 71.62, 7.98, 22.41),
    }, None),
    "stack": Task("stack the red cube on the green cube", {
        "right_arm": (3.14, -93.87, 92.35, 71.37, 3.92, 22.72),
    }, 13),  # The longest Stack demonstration is 384 frames at 30 Hz.
    "sort": Task("sort the cubes by color", {
        "left_arm": (-4.34, -93.55, 91.68, 70.69, -2.18, 14.37),
        "right_arm": (8.83, -87.42, 89.96, 70.31, 3.60, 22.48),
    }, 12),
}


options = json.loads(os.environ["TRACK1"])
selected = options["task"]
if selected == "manual":
    selected = "sort" if options["side"] == "left" else "lift"
    prompt = "Manual calibration of the " + options["side"] + " arm"
elif selected == "sort":
    prompt = "Sort with " + options["color"] + " on the right"
else:
    prompt = TASKS[selected].prompt
# Multi-view scanning takes longer than the console's recorded demo clips.
TASKS = {selected: Task(prompt, TASKS[selected].homes, 120)}

class Stopped(Exception):
    pass


def pose_mismatches(state, targets, joints, tolerance):
    problems = []
    for side, target in targets.items():
        position = state[side][joints]
        excess = np.abs(position - target) - tolerance
        index = int(np.argmax(excess))
        if excess[index] > 0:
            joint = JOINTS[joints][index]
            unit = "%" if joint == "gripper" else "°"
            problems.append(
                f"{ARM_LABELS[side]} {joint.replace('_', ' ')} is {position[index]:.1f}{unit}, "
                f"target {target[index]:.1f}{unit} (±{tolerance[index]:g}{unit})"
            )
    return problems


class CommandGate:
    def __init__(self):
        self.latched = threading.Event()
        self.lock = threading.Lock()
        self.stop_requested = False

    def check(self):
        if self.stop_requested or self.latched.is_set():
            raise Stopped()

    def call(self, operation, *args, **kwargs):
        # A transaction already admitted may finish. No queue of commands is kept.
        with self.lock:
            self.check()
            return operation(*args, **kwargs)


class CameraWorkers:
    def __init__(self, frames, capture_frame=capture):
        self.frames = frames
        self.capture_frame = capture_frame
        self.workers = {}

    def update(self, ports):
        changed = {
            role: (stop, worker)
            for role, (path, stop, worker) in self.workers.items()
            if ports.get(role) != path
        }
        for stop, _ in changed.values():
            stop.set()
        # A port may be moving to another role. Release all changed ports before opening any.
        if any(worker.is_alive() for _, worker in changed.values()):
            return False
        for role in changed:
            del self.workers[role]
        for role, path in ports.items():
            if role not in self.workers:
                _, _, pixel_format = CAMERA_ROLES[role]
                stop = threading.Event()
                worker = threading.Thread(
                    target=self.capture_frame, args=(path, pixel_format, self.frames, stop), daemon=True
                )
                self.workers[role] = (path, stop, worker)
                worker.start()
        return True

    def close(self):
        for _, stop, _ in self.workers.values():
            stop.set()
        for _, _, worker in self.workers.values():
            worker.join(timeout=0.5)


class Controller:
    def __init__(self, arms, frames, submission=None):
        self.arms = arms
        self.frames = frames
        self.camera_ports = {
            role: path for role, (path, _, _) in CAMERA_ROLES.items()
        }
        self.gate = CommandGate()
        self.set_submission(submission)
        self.action_values = {}

    def set_submission(self, path):
        self.submission = path
        self.policy = PolicyFileAdapter(path) if path else None

    def camera_workers(self):
        return CameraWorkers(self.frames, capture)

    def open_robots(self, sides, robots):
        from lerobot.robots import make_robot_from_config
        from lerobot.robots.so_follower.config_so_follower import SOFollowerRobotConfig

        configs = [self.arms[side] for side in sides]
        for side, (port, ident) in zip(sides, configs):
            if not port or not ident:
                raise RuntimeError(f"Configure the {ARM_LABELS[side].lower()} port and calibration ID.")
        if len({Path(port).resolve() for port, _ in configs}) != len(configs):
            raise RuntimeError("Each follower must use a different serial port.")
        for side, (port, ident) in zip(sides, configs):
            self.gate.check()
            if not Path(port).exists():
                raise RuntimeError(f"{side} serial port is missing: {port}")
            robot = make_robot_from_config(SOFollowerRobotConfig(
                port=port, id=ident, disable_torque_on_disconnect=False,
                num_read_retries=0,
            ))
            robots[side] = robot
            if not robot.calibration:
                raise RuntimeError(f"No saved calibration for {side} ({ident}).")
            self.gate.call(robot.bus.connect)
            if not self.gate.call(lambda: robot.is_calibrated):
                raise RuntimeError(f"Motor calibration differs from the saved file for {side}.")
            modes = self.gate.call(robot.bus.sync_read, "Operating_Mode", normalize=False)
            if any(mode != 0 for mode in modes.values()):
                raise RuntimeError(f"Configure {side} for Feetech position mode before using the console.")

    def read_state(self, robots):
        state = {}
        for side, robot in robots.items():
            raw = self.gate.call(robot.get_observation)
            vector = np.asarray([raw[f"{joint}.pos"] for joint in JOINTS], dtype=np.float32)
            if not np.isfinite(vector).all():
                raise RuntimeError(f"Invalid position from {side}.")
            state[side] = vector
        return state

    def camera_samples(self, task):
        paths = {name: self.camera_ports[role] for name, role in task.camera_roles.items()}
        samples = {name: self.frames.get(path) for name, path in paths.items()}
        now = time.monotonic()
        for name, sample in samples.items():
            if sample is None or now - sample[0] > CAMERA_MAX_AGE:
                raise RuntimeError(f"No fresh frame from {name} ({paths[name]}).")
        return samples

    def images(self, task):
        images = {}
        for name, (_, frame) in self.camera_samples(task).items():
            if frame.shape[:2] != (480, 640):
                frame = cv2.resize(frame, (640, 480))
            images[name] = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        return images

    def observation(self, name, task, robots, *, require_home=False):
        images = self.images(task)
        state = self.read_state(robots)
        if require_home:
            problems = pose_mismatches(state, task.homes, ALL_JOINTS, HOME_TOLERANCE)
            if problems:
                raise RuntimeError("Starting pose mismatch. " + ". ".join(problems) + ". Use Reset.")
        return {"images": images, "state": state, "task": {"name": name, "prompt": task.prompt}}

    def action(self, observation, count):
        self.gate.check()
        raw = None

        def capture_raw(values):
            nonlocal raw
            raw = values

        action = self.policy.get_action(observation, strict=True, on_raw=capture_raw)
        expected_shape = (count * len(JOINTS),)
        if raw is None or raw.shape != expected_shape or action.shape != expected_shape:
            raise RuntimeError("Policy returned invalid joint targets.")
        targets = action.reshape(count, len(JOINTS))
        self.action_values = {
            side: ActionValues(original, limited)
            for side, original, limited in zip(observation["state"], raw.reshape(targets.shape), targets)
        }
        if not np.isfinite(raw).all() or not np.isfinite(action).all():
            raise RuntimeError("Policy returned non-finite joint targets.")
        return targets

    def send(self, robot, target):
        return self.gate.call(robot.send_action, {
            f"{joint}.pos": float(value) for joint, value in zip(JOINTS, target)
        })

    def send_policy_target(self, side, robot, target):
        written = self.send(robot, target)
        sent = np.asarray([written[f"{joint}.pos"] for joint in JOINTS])
        # The follower bus clamps normalized gripper commands before encoding.
        sent[-1] = np.clip(sent[-1], 0.0, 100.0)
        values = self.action_values[side]
        self.action_values = {**self.action_values, side: ActionValues(values.raw, values.limited, sent)}

    def enable_hold(self, robots, state):
        for side, robot in robots.items():
            self.send(robot, state[side])
            for joint in JOINTS:
                self.gate.call(robot.bus.enable_torque, joint)

    def move_to_reset_targets(self, robots, targets, joints, phase, *, stall_tolerance=None):
        best_errors = {}
        stalled_reads = 0
        while True:
            tick = time.monotonic()
            state = self.read_state(robots)
            positions = {side: values[joints] for side, values in state.items()}
            errors = {side: targets[side] - positions[side] for side in robots}
            if all(np.all(np.abs(error) <= RESET_TOLERANCE[joints]) for error in errors.values()):
                return

            progressed = False
            for side, error in errors.items():
                remaining = np.abs(error)
                best = best_errors.setdefault(side, np.full_like(remaining, np.inf))
                improved = remaining <= best - RESET_PROGRESS
                if improved.any():
                    best[improved] = remaining[improved]
                    progressed = True
            stalled_reads = 0 if progressed else stalled_reads + 1
            if stalled_reads >= RESET_STALL_READS:
                tolerance = RESET_TOLERANCE[joints] if stall_tolerance is None else stall_tolerance
                problems = pose_mismatches(state, targets, joints, tolerance)
                if not problems:
                    return
                raise RuntimeError(f"Reset stalled while {phase}. " + ". ".join(problems) + ".")

            step = RESET_STEP[joints]
            for side, robot in robots.items():
                target = positions[side] + np.clip(errors[side], -step, step)
                self.gate.call(robot.send_action, {
                    f"{joint}.pos": float(value) for joint, value in zip(JOINTS[joints], target)
                })
            self.gate.latched.wait(max(0, 1 / RATE - (time.monotonic() - tick)))

    def home(self, task, robots):
        state = self.read_state(robots)
        self.enable_hold(robots, state)
        if not pose_mismatches(state, task.homes, ALL_JOINTS, RESET_TOLERANCE):
            return
        gripper = slice(-1, None)
        arm = slice(None, -1)
        self.move_to_reset_targets(
            robots, dict.fromkeys(robots, np.array([RESET_GRIPPER_OPEN])), gripper, "opening the gripper"
        )
        self.move_to_reset_targets(
            robots, {side: pose[arm] for side, pose in task.homes.items()}, arm, "returning the arm",
            stall_tolerance=HOME_TOLERANCE[arm],
        )
        self.move_to_reset_targets(
            robots, task.homes, ALL_JOINTS, "settling into the starting pose",
            stall_tolerance=HOME_TOLERANCE,
        )

    def release_torque(self, robots):
        sides = [side for side, (port, _) in self.arms.items() if port]
        if not sides:
            raise RuntimeError("Configure an arm port before releasing torque.")
        self.open_robots(sides, robots)
        released = []
        failures = []
        for side, robot in robots.items():
            label = ARM_LABELS[side]
            try:
                self.gate.call(robot.bus.disable_torque)
            except ConnectionError as error:
                failures.append(f"{label}: {error}")
            else:
                released.append(label.lower())
        status = f"Torque released on {' and '.join(released)}." if released else ""
        if failures:
            raise RuntimeError(" ".join(filter(None, [status, "Torque release failed.", *failures])))
        return f"{status} Move the joints by hand."

    def execute(self, operation, name):
        task = TASKS[name]
        robots = {}
        try:
            if operation == "release":
                return self.release_torque(robots)
            if operation != "home":
                if self.policy is None:
                    raise RuntimeError("Choose a policy file before checking readiness.")
                self.images(task)
                self.policy.reset(task_name=name)
            self.open_robots(task.homes, robots)
            if operation == "home":
                self.home(task, robots)
                return "Starting pose verified. Check readiness before running."

            observation = self.observation(name, task, robots, require_home=True)
            action = self.action(observation, len(robots))
            self.images(task)
            if operation == "check":
                return "Readiness checks passed. Ready to run."

            self.enable_hold(robots, self.read_state(robots))
            deadline = time.monotonic() + task.seconds if task.seconds is not None else None
            tick = time.monotonic()
            while True:
                # Capture time may advance while the model is running. Abort on feed loss.
                self.images(task)
                for (side, robot), target in zip(robots.items(), action):
                    self.send_policy_target(side, robot, target)
                if self.policy.policy.finished:
                    return "Motion complete. Verify the result. Followers hold the last targets."
                self.gate.latched.wait(max(0, 1 / RATE - (time.monotonic() - tick)))
                self.gate.check()
                if deadline is not None and time.monotonic() >= deadline:
                    return "Time limit reached. Followers are holding their last targets."
                tick = time.monotonic()
                observation = self.observation(name, task, robots)
                action = self.action(observation, len(robots))
                if deadline is not None and time.monotonic() >= deadline:
                    return "Time limit reached. Followers are holding their last targets."
        finally:
            if self.policy and self.policy.policy:
                self.policy.policy.reset()
            for robot in robots.values():
                robot.bus.disconnect(disable_torque=False)


class Console:
    def __init__(self, root, controller):
        self.root = root
        self.controller = controller
        self.results = queue.SimpleQueue()
        self.busy = False
        self.ready = False
        self.closing = False
        self.task = tk.StringVar(value=selected)
        self.status = tk.StringVar(value="Select a task, then check readiness.")
        self.prompt = tk.StringVar()
        self.feed_keys = {}
        self.feed_images = {}
        self.displayed_actions = None
        self.cameras = controller.camera_workers()
        self.camera_switching = False
        self.port_finder = None
        self.update_title()
        root.geometry("1450x845")
        root.minsize(1080, 725)
        root.protocol("WM_DELETE_WINDOW", self.close)
        root.bind("<Escape>", lambda _: self.stop())
        self.configure_styles()

        panel = ttk.Frame(root, padding=(24, 20))
        panel.pack(fill="both", expand=True)

        top = ttk.Frame(panel)
        top.pack(fill="x", pady=(0, 18))
        heading = "SO-101   /   Real robot   /   " + options["profile"]
        ttk.Label(top, text=heading, style="Title.TLabel").pack(side="left")
        self.stop_button = ttk.Button(top, text="Emergency stop (Esc)",
                                      style="Stop.TButton", command=self.stop)
        self.stop_button.pack(side="right")
        self.reset = ttk.Button(top, text="Reset stop", command=self.reset_stop)
        self.reset.pack(side="right", padx=(0, 8))

        feeds = ttk.Frame(panel)
        feeds.pack(fill="both", expand=True)
        self.tiles = {}
        self.feed_states = {}
        self.feed_ports = {}
        feeds.rowconfigure(0, weight=1)
        for column, (role, (_, name, _)) in enumerate(CAMERA_ROLES.items()):
            feeds.columnconfigure(column, weight=1, uniform="feed")
            card = ttk.Frame(feeds, style="Card.TFrame", padding=1)
            card.grid(row=0, column=column, sticky="nsew",
                      padx=(0 if column == 0 else 6, 0 if column == 2 else 6))
            header = ttk.Frame(card, style="Card.TFrame", padding=(12, 8))
            header.pack(fill="x")
            ttk.Label(header, text=name, style="CardTitle.TLabel").pack(anchor="w")
            self.feed_ports[role] = ttk.Label(header, text=self.feed_label(role),
                                             style="Meta.TLabel")
            self.feed_ports[role].pack(anchor="w")
            canvas = tk.Canvas(card, bg="#182230", bd=0, highlightthickness=0,
                               width=1, height=1)
            canvas.pack(fill="both", expand=True)
            image = canvas.create_image(0, 0)
            placeholder = canvas.create_text(0, 0, text="Waiting for camera",
                                             fill="#d0dae6", font=self.body_font)
            self.tiles[role] = (canvas, image, placeholder)
            footer = ttk.Frame(card, style="Card.TFrame", padding=(12, 7))
            footer.pack(fill="x")
            self.feed_states[role] = ttk.Label(footer, text="Offline", style="Offline.TLabel")
            self.feed_states[role].pack(anchor="w")

        actions = ttk.Frame(feeds, style="Card.TFrame", padding=(14, 12))
        actions.grid(row=0, column=3, sticky="nsew", padx=(12, 0))
        ttk.Label(actions, text="Policy actions", style="CardTitle.TLabel").pack(anchor="w")
        table_panel = ttk.Frame(actions, style="Card.TFrame")
        table_panel.pack(fill="both", expand=True, pady=(8, 6))
        self.action_table = ttk.Treeview(
            table_panel, columns=("joint", "raw", "limited", "target"), show="headings",
            height=5, selectmode="none", style="Action.Treeview",
        )
        scrollbar = ttk.Scrollbar(table_panel, orient="vertical", command=self.action_table.yview)
        scrollbar.pack(side="right", fill="y")
        self.action_table.configure(yscrollcommand=scrollbar.set)
        for key, heading, width in (
            ("joint", "Joint", 146), ("raw", "Raw", 54), ("limited", "Limited", 67),
            ("target", "Target", 67),
        ):
            anchor = "w" if key == "joint" else "e"
            self.action_table.heading(key, text=heading, anchor=anchor)
            self.action_table.column(key, width=width, minwidth=width, stretch=key == "joint", anchor=anchor)
        self.action_table.tag_configure("limited", foreground="#9b1c2b", background="#fff0f1")
        self.action_table.pack(side="left", fill="both", expand=True)
        ttk.Label(actions, text="Target shows the reset pose or policy command.\nAngles in ° · gripper in %.",
                  style="Meta.TLabel").pack(anchor="w")
        self.port_widgets = []
        ttk.Separator(actions).pack(fill="x", pady=12)
        self.build_port_controls(actions)

        task_panel = ttk.Frame(panel, style="Card.TFrame", padding=(14, 12))
        task_panel.pack(fill="x", pady=(14, 0))
        task_panel.columnconfigure(0, weight=1)
        task_info = ttk.Frame(task_panel, style="Card.TFrame")
        task_info.grid(row=0, column=0, sticky="w", padx=(0, 8))
        selector_row = ttk.Frame(task_info, style="Card.TFrame")
        selector_row.pack(anchor="w")
        ttk.Label(selector_row, text="Task", style="CardTitle.TLabel").pack(side="left", padx=(0, 10))
        self.selectors = []
        for name in TASKS:
            selector = ttk.Radiobutton(selector_row, text=options["task"].capitalize(), value=name,
                                       variable=self.task, command=self.select_task,
                                       style="Task.TRadiobutton")
            selector.pack(side="left", padx=(0, 4))
            self.selectors.append(selector)
        ttk.Label(task_info, textvariable=self.prompt, style="Meta.TLabel").pack(anchor="w", pady=(6, 0))

        self.buttons = {}
        for column, (key, label) in enumerate(
            (("release", "Release torque"), ("home", "Reset"),
             ("check", "Check readiness"), ("run", "Run policy")), start=1
        ):
            style = "Run.TButton" if key == "run" else "TButton"
            button = ttk.Button(task_panel, text=label, style=style,
                                command=lambda op=key: self.start(op))
            button.grid(row=0, column=column, padx=(7, 0))
            self.buttons[key] = button

        status_row = ttk.Frame(panel)
        status_row.pack(fill="x", pady=(12, 0))
        self.indicator = ttk.Label(status_row, width=13, anchor="w", style="Indicator.TLabel")
        self.indicator.pack(side="left", anchor="n")
        status_text = ttk.Label(status_row, textvariable=self.status, style="Status.TLabel", justify="left")
        status_text.pack(side="left", fill="x", expand=True)
        status_row.bind("<Configure>", lambda event: status_text.configure(
            wraplength=max(200, event.width - self.indicator.winfo_reqwidth())))
        self.cameras.update(controller.camera_ports)
        self.select_task()
        self.tick()

    def update_title(self):
        title = "SO-101 Robot Console"
        if self.controller.submission:
            title += f" · {self.controller.submission.name}"
        self.root.title(title)

    def feed_label(self, role):
        path = self.controller.camera_ports.get(role)
        return path

    def build_port_controls(self, card):
        ports = ttk.Frame(card, style="Card.TFrame")
        ports.pack(fill="x")
        ports.columnconfigure(1, weight=1)
        ttk.Label(ports, text="Device ports", style="CardTitle.TLabel").grid(
            row=0, column=0, columnspan=2, sticky="w", pady=(0, 5)
        )
        self.port_inputs = {}
        self.arm_ids = {}
        labels = {role: name for role, (_, name, _) in CAMERA_ROLES.items()} | ARM_LABELS
        for row, (role, name) in enumerate(labels.items(), start=1):
            camera = role in CAMERA_ROLES
            current = self.controller.camera_ports[role] if camera else self.controller.arms[role][0]
            value = tk.StringVar(value=current or "")
            self.port_inputs[role] = value
            ttk.Label(ports, text=name, style="Meta.TLabel").grid(row=row, column=0, sticky="w", padx=(0, 6))
            dropdown = ttk.Combobox(ports, textvariable=value, width=16, font=self.body_font)
            dropdown.configure(postcommand=lambda box=dropdown, is_camera=camera:
                               self.list_ports(box, is_camera))
            dropdown.grid(row=row, column=1, sticky="ew", pady=2)
            self.port_widgets.append(dropdown)
            if not camera:
                ident = tk.StringVar(value=self.controller.arms[role][1] or "")
                self.arm_ids[role] = ident
                entry = ttk.Entry(ports, textvariable=ident, width=10, font=self.body_font)
                entry.grid(row=row, column=2, padx=(6, 0), pady=2)
                self.port_widgets.append(entry)
        ttk.Label(ports, text="Calibration ID", style="Meta.TLabel").grid(
            row=3, column=2, padx=(6, 0), sticky="s"
        )
        buttons = ttk.Frame(ports, style="Card.TFrame")
        buttons.grid(row=len(labels) + 1, column=0, columnspan=3, sticky="ew", pady=(5, 0))
        for side in ARM_LABELS:
            button = ttk.Button(buttons, text=f"Find {side.split('_')[0]}",
                                command=lambda role=side: self.find_arm_port(role))
            button.pack(side="left", padx=(0, 4))
            self.port_widgets.append(button)
        self.apply_ports_button = ttk.Button(buttons, text="Apply ports", command=self.apply_ports)
        self.apply_ports_button.pack(side="right")
        self.port_widgets.append(self.apply_ports_button)

    def list_ports(self, dropdown, camera):
        dev = Path("/dev")
        patterns = ("video[0-9]*",) if camera else ("serial/by-id/*", "ttyACM*", "ttyUSB*")
        discovered = [str(path) for pattern in patterns for path in sorted(dev.glob(pattern))]
        configured = (self.controller.camera_ports.values() if camera
                      else (port for port, _ in self.controller.arms.values()))
        dropdown.configure(values=tuple(dict.fromkeys(
            path for path in (*configured, *discovered, dropdown.get()) if path
        )))

    @property
    def changing_ports(self):
        return self.camera_switching or self.port_finder is not None

    def find_arm_port(self, side):
        if self.busy or self.changing_ports:
            return

        def finish(port):
            self.port_finder = None
            self.select_task()
            if port and not self.controller.gate.latched.is_set():
                self.status.set(f"{ARM_LABELS[side]} port detected. Click Apply ports.")
            if port:
                self.port_inputs[side].set(port)

        try:
            self.port_finder = ArmPortFinder(self.root, ARM_LABELS[side], finish)
        except OSError as error:
            self.status.set(f"Could not start lerobot-find-port. {error}")
            return
        self.select_task()

    def apply_ports(self):
        if self.busy or self.changing_ports:
            return
        cameras = {role: self.port_inputs[role].get().strip() for role in CAMERA_ROLES}
        arms = {
            role: (self.port_inputs[role].get().strip(), self.arm_ids[role].get().strip())
            for role in ARM_LABELS
        }
        camera_paths = {Path(path).resolve() for path in cameras.values() if path}
        if len(camera_paths) != len(cameras):
            self.status.set("Choose a different port for each camera.")
            return
        arm_ports = [Path(port).resolve() for port, _ in arms.values() if port]
        if len(set(arm_ports)) != len(arm_ports):
            self.status.set("Choose a different serial port for each arm.")
            return
        self.controller.camera_ports = cameras
        self.controller.arms = arms
        for role, label in self.feed_ports.items():
            label.configure(text=cameras[role])
        self.camera_switching = not self.cameras.update(cameras)
        self.select_task()
        if self.camera_switching and not self.controller.gate.latched.is_set():
            self.status.set("Switching camera ports…")

    def configure_styles(self):
        style = ttk.Style(self.root)
        style.theme_use("clam")
        surface, card, text, muted = "#edf1f6", "#ffffff", "#172334", "#42536a"
        border, accent = "#ccd6e3", "#2056a2"
        families = {name.casefold() for name in tkfont.families(self.root)}
        family = next((name for name in ("Inter", "Noto Sans", "DejaVu Sans")
                       if name.casefold() in families),
                      tkfont.nametofont("TkDefaultFont", root=self.root).actual("family"))
        self.body_font = tkfont.Font(root=self.root, family=family, size=-16)
        heading = (family, -17, "bold")
        self.root.option_add("*TCombobox*Listbox.font", self.body_font)
        self.root.configure(background=surface)
        style.configure(".", font=self.body_font)
        style.configure("TFrame", background=surface)
        style.configure("TLabel", background=surface, foreground=text)
        style.configure("Card.TFrame", background=card)
        style.configure("CardTitle.TLabel", background=card, foreground=text, font=heading)
        style.configure("Meta.TLabel", background=card, foreground=muted)
        style.configure("Live.TLabel", background=card, foreground="#136340")
        style.configure("Offline.TLabel", background=card, foreground="#875417")
        style.configure("Indicator.TLabel", foreground=accent, font=(family, -19, "bold"))
        style.configure("Title.TLabel", font=(family, -28, "bold"))
        style.configure("Status.TLabel", foreground=text, font=(family, -19))
        style.configure("TSeparator", background=border)
        style.configure("Action.Treeview", background=card, fieldbackground=card, foreground=text,
                        bordercolor=border, relief="flat", rowheight=self.body_font.metrics("linespace") + 8)
        style.configure("Action.Treeview.Heading", background=surface, foreground=text,
                        bordercolor=border, relief="flat", font=heading, padding=(5, 5))
        style.configure("TButton", background=card, foreground=text, bordercolor=border,
                        lightcolor=card, darkcolor=card, focuscolor=accent, padding=(10, 7))
        style.map("TButton", background=[("disabled", surface), ("active", "#e0ebf9")],
                  foreground=[("disabled", "#596b82")],
                  bordercolor=[("focus", accent)])
        style.configure("Run.TButton", background=accent, foreground=card, bordercolor=accent,
                        lightcolor=accent, darkcolor=accent, font=heading)
        style.map("Run.TButton", background=[("disabled", surface), ("active", "#184683")],
                  foreground=[("disabled", "#596b82")])
        style.configure("Stop.TButton", background="#a12232", foreground=card, bordercolor="#a12232",
                        lightcolor="#a12232", darkcolor="#a12232", focuscolor=card, font=heading)
        style.map("Stop.TButton", background=[("active", "#84182a")])
        style.configure("Task.TRadiobutton", background=card, foreground=text, padding=(6, 5),
                        indicatorbackground=card, indicatorforeground=accent, focuscolor=accent)
        style.map("Task.TRadiobutton", background=[("active", "#e0ebf9")],
                  foreground=[("disabled", "#596b82"), ("selected", accent)],
                  indicatorbackground=[("selected", "#dbe9fb")])
        for field in ("TEntry", "TCombobox"):
            style.configure(field, background=surface, fieldbackground=card, foreground=text,
                            bordercolor=border, lightcolor=card, darkcolor=card, padding=(4, 3))
            style.map(field, bordercolor=[("focus", accent)],
                      fieldbackground=[("disabled", surface)],
                      foreground=[("disabled", "#596b82")])

    def select_task(self, _event=None):
        name = self.task.get()
        self.ready = False
        self.controller.action_values = {}
        self.prompt.set(TASKS[name].prompt.capitalize())
        if not self.controller.gate.latched.is_set():
            self.status.set("Use Reset if needed, then Check readiness.")
        self.refresh()

    def refresh(self):
        stopped = self.controller.gate.latched.is_set()
        changing = self.busy or self.changing_ports
        available = not changing and not stopped
        for widget in self.port_widgets:
            widget.configure(state="disabled" if changing else "normal")
        for selector in self.selectors:
            selector.configure(state="disabled" if changing else "normal")
        self.indicator.configure(text=("Stop latched" if stopped else "Working" if changing
                                       else "Ready" if self.ready else "Standby"))
        for key, button in self.buttons.items():
            enabled = available
            if key == "run":
                enabled = enabled and self.ready
            button.configure(state="normal" if enabled else "disabled")
        self.reset.configure(state="normal" if stopped and not self.busy else "disabled")

    def start(self, operation):
        if self.busy or self.changing_ports or self.controller.gate.latched.is_set():
            return
        if operation == "run" and not self.ready:
            return
        self.busy = True
        self.ready = False
        self.controller.action_values = {}
        self.status.set({"release": "Releasing torque on the configured arms…",
                         "home": "Opening grippers, then returning to the starting pose…",
                         "check": "Checking cameras, followers and policy…",
                         "run": "Running policy…"}[operation])
        self.refresh()
        name = self.task.get()
        threading.Thread(target=self.work, args=(operation, name), daemon=True).start()

    def work(self, operation, name):
        try:
            result = self.controller.execute(operation, name)
            self.results.put((operation == "check", result))
        except Stopped:
            self.results.put((False, "Stopped."))
        except (Exception, SystemExit) as error:
            self.results.put((False, str(error) or type(error).__name__))

    def stop(self):
        self.controller.gate.latched.set()
        self.ready = False
        self.status.set("Stop latched. An in-flight transaction may finish and followers may hold their last targets.")
        self.refresh()

    def reset_stop(self):
        if self.busy:
            return
        self.controller.gate.latched.clear()
        self.select_task()

    def close(self):
        self.stop()
        self.closing = True
        if self.port_finder:
            self.port_finder.close()
        if not self.busy:
            self.root.destroy()

    def show_actions(self):
        values = self.controller.action_values
        if values is self.displayed_actions:
            return
        self.displayed_actions = values
        table = self.action_table
        active_rows = []
        for side, targets in TASKS[self.task.get()].homes.items():
            action = values.get(side)
            prefix = "L" if side == "left_arm" else "R"
            for index, (joint, target) in enumerate(zip(JOINTS, targets)):
                row = f"{side}:{joint}"
                active_rows.append(row)
                policy_fields = ("—", "—")
                tags = ()
                if action is not None:
                    raw, limited = action.raw[index], action.limited[index]
                    sent = action.sent[index] if action.sent is not None else None
                    policy_fields = (f"{raw:.1f}", f"{limited:.1f}")
                    target = limited if sent is None else sent
                    if (not np.isfinite(raw) or not np.isfinite(limited)
                            or not np.isclose(raw, limited)
                            or (joint == "gripper" and not 0 <= limited <= 100)
                            or (sent is not None and not np.isclose(limited, sent))):
                        tags = ("limited",)
                fields = (f"{prefix} {joint.replace('_', ' ')}", *policy_fields, f"{target:.1f}")
                if table.exists(row):
                    table.item(row, values=fields, tags=tags)
                else:
                    table.insert("", "end", iid=row, values=fields, tags=tags)
        for row in table.get_children():
            if row not in active_rows:
                table.delete(row)

    def tick(self):
        if self.camera_switching and self.cameras.update(self.controller.camera_ports):
            self.camera_switching = False
            self.select_task()
        try:
            self.ready, message = self.results.get_nowait()
        except queue.Empty:
            pass
        else:
            self.busy = False
            if self.closing:
                self.root.destroy()
                return
            if self.controller.gate.latched.is_set():
                self.ready = False
            else:
                self.status.set(message)
            self.refresh()
        self.show_actions()
        now = time.monotonic()
        for role, (canvas, image, placeholder) in self.tiles.items():
            path = self.controller.camera_ports.get(role)
            sample = self.controller.frames.get(path)
            live = sample is not None and now - sample[0] <= CAMERA_MAX_AGE
            width, height = canvas.winfo_width(), canvas.winfo_height()
            key = (sample[0] if live else None, path, width, height)
            if self.feed_keys.get(role) == key or min(width, height) < 2:
                continue
            was_live = self.feed_keys.get(role, (None,))[0] is not None
            self.feed_keys[role] = key
            if live != was_live:
                self.feed_states[role].configure(
                    text="Live" if live else "Offline",
                    style="Live.TLabel" if live else "Offline.TLabel")
            canvas.coords(image, width // 2, height // 2)
            canvas.coords(placeholder, width // 2, height // 2)
            if live:
                frame = sample[1]
                source_height, source_width = frame.shape[:2]
                scale = min(width / source_width, height / source_height)
                size = (max(1, round(source_width * scale)), max(1, round(source_height * scale)))
                pixels = cv2.resize(frame, size, interpolation=cv2.INTER_AREA if scale < 1 else cv2.INTER_LINEAR)
                photo = ImageTk.PhotoImage(Image.fromarray(cv2.cvtColor(pixels, cv2.COLOR_BGR2RGB)))
                canvas.itemconfigure(image, image=photo)
                self.feed_images[role] = photo
            else:
                canvas.itemconfigure(image, image="")
                self.feed_images.pop(role, None)
            canvas.itemconfigure(placeholder, state="hidden" if live else "normal")
        self.root.after(15, self.tick)


def main():
    if GUI_IMPORT_ERROR:
        raise RuntimeError(GUI_IMPORT_ERROR)
    controller = Controller({side: ("", "") for side in ARM_LABELS}, {}, ROOT / "real.py")
    root = tk.Tk()
    console = Console(root, controller)
    try:
        root.mainloop()
    finally:
        controller.gate.latched.set()
        if console.port_finder:
            console.port_finder.close()
        console.cameras.close()


if __name__ == "__main__":
    main()
