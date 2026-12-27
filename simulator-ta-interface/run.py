"""Run a robot_console2 submission against Track 1 physics."""
import argparse
from concurrent.futures import Future
from importlib.util import find_spec
import logging
import os
import queue
import sys
import sysconfig
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent


def use_local_tk():
    """Use the home console's matching Tk build with this venv's simulator packages."""
    if sys.platform != "darwin" or find_spec("_tkinter") is not None:
        return
    python = HERE.parent / "runs/home-arm-python/cpython-3.12-macos-aarch64-none/bin/python3"
    if sys.version_info[:2] != (3, 12) or not python.is_file() or python.samefile(sys.executable):
        return
    paths = [sysconfig.get_path("purelib"), str(HERE.parent / "runs/team-console-deps")]
    if os.environ.get("PYTHONPATH"):
        paths.append(os.environ["PYTHONPATH"])
    env = dict(os.environ, PYTHONPATH=os.pathsep.join(paths))
    os.execve(python, [str(python), "-u", *sys.argv], env)


if __name__ == "__main__":
    use_local_tk()

import cv2
import numpy as np

sys.path[:0] = [
    str(HERE / "src"),
    str(HERE / "guidance/track1_details/robot_console2/scripts"),
]

import robot_console as console
from so101.config import compose_run
from so101.simulator.lift_env import LiftEnv
from so101.simulator.sort_env import SortEnv
from so101.simulator.stack_env import StackEnv

POLICY = HERE / "scripted_policy" / "scripted_policy_eval.py"
LUCA_POLICY = HERE / "luca_policy" / "luca_policy_eval.py"
NORMALIZED = True
STATION = "station_8490"
SHOW_3D = True

ENVS = {"lift": LiftEnv, "stack": StackEnv, "sort": SortEnv}


def report_delay(stage, started):
    elapsed = time.monotonic() - started
    if elapsed >= 0.25:
        print(f"[sim] {stage} took {elapsed:.3f}s", flush=True)


class SimController(console.Controller):
    """Policy work runs on the TA worker. Only the GUI thread touches SAPIEN."""

    def __init__(self, policy=None):
        simulation = Station()
        super().__init__({}, simulation.frames, (policy or POLICY).resolve(), simulation, NORMALIZED)
        self.requests = queue.SimpleQueue()
        self.running_policy = False

    def camera_workers(self):
        return self.simulation

    def transact(self, operation, *args):
        self.gate.check()
        result = Future()
        self.requests.put((result, operation, args))
        value = result.result()
        self.gate.check()
        return value

    def execute_operation(self, operation, name):
        station = self.simulation
        task = console.TASKS[name]
        if operation == "home":
            self.transact(station.reset, name)
            return "Scene reset. Check readiness before running."
        if operation not in ("check", "run"):
            raise ValueError("Manual torque release is unavailable in simulation.")
        if station.sample is None or station.env.done:
            raise RuntimeError("Use Reset before checking readiness.")
        self.policy.reset(name, normalized=self.normalized)
        self.scales = station.scales if self.normalized else {}
        self.policy.set_normalized_scales(self.scales)
        observation = self.observation(name, task, task.homes, require_home=True)
        while True:
            started = time.monotonic()
            targets = self.action(observation, len(task.homes))
            report_delay("policy action", started)
            if operation == "check":
                return "Readiness checks passed. Ready to run."
            commands = {}
            for side, target in zip(task.homes, targets, strict=True):
                degrees = target * self.scales.get(side, 1.0)
                degrees[-1] = np.clip(degrees[-1], 0, 100)
                commands[side] = degrees
            reason = self.transact(station.step, commands)
            self.action_values = {
                side: console.ActionValues(values.raw, values.limited, commands[side] / self.scales.get(side, 1.0))
                for side, values in self.action_values.items()
            }
            if reason:
                return f"{name}: {reason} after {station.env.steps} steps. Use Reset for another episode."
            self.gate.latched.wait(max(0, 1 / console.RATE - (time.monotonic() - started)))
            self.gate.check()
            observation = self.observation(name, task, task.homes)

    def images(self, task_name):
        # SAPIEN already supplies RGB.
        return {key: self.prepare_frame(self.simulation.sample["images"][key]).copy()
                for key in console.TASKS[task_name].camera_roles}

    def read_state(self, robots):
        state = {}
        for side in robots:
            values = self.simulation.sample["state"][side].copy()
            if not np.isfinite(values).all():
                raise RuntimeError(f"Invalid position from {side}")
            values[-1] = np.clip(values[-1], 0, 100)
            if self.normalized:
                values = np.clip(values / self.scales[side], -100, 100).astype(np.float32)
            state[side] = values
        return state


def open_viewer(env):
    import sapien
    from sapien.utils import Viewer
    from sapien.utils.viewer.control_window import ControlWindow

    # Keep the viewer's layout file outside the project.
    layout = Path.home() / ".cache" / "simulator-ta-interface" / "imgui.ini"
    sapien.render.set_imgui_ini_filename(str(layout))
    class ConsoleControls(ControlWindow):
        # Viewer.render normally loops until unpaused, starving Tk and Stop.
        def after_render(self):
            super().after_render()
            self.was_paused = self.viewer.paused
            self.viewer.paused = False

    controls = ConsoleControls()
    viewer = Viewer(resolutions=(1100, 720), plugins=[controls])
    viewer.set_scene(env.world.scene)
    viewer.selected_entity_visibility = 1.0
    controls.show_camera_linesets = False
    controls.move_speed = 0.01
    controls.scroll_speed = 0.05
    center = env.station.layout.working_width_m / 2
    viewer.set_camera_xyz(0.83, center - 0.58, 0.60)
    viewer.set_camera_rpy(0, -0.54, -2.38)
    return viewer


class Station:
    """Supply the console's camera slots directly from the current physics sample."""

    def __init__(self):
        self.task_name = None
        self.frames = {}
        self.env = self.viewer = self.sample = None

    def select_task(self, name, task):
        self.task_name = name
        return {role: key for key, role in task.camera_roles.items()}

    def update(self, ports):
        # No camera threads or physical ports to open.
        return True

    def close(self):
        if self.viewer is not None and not self.viewer.closed:
            self.viewer.close()
        if self.env is not None:
            self.env.close()
        self.env = self.viewer = self.sample = None
        self.frames.clear()

    def reset(self, name):
        self.close()
        config = compose_run(name + "_env", [f"setup={STATION}"])
        config.control_hz = console.RATE
        config.max_steps = console.TASK_RUN_SECONDS * console.RATE
        self.env = ENVS[name](config)
        self.scales = {
            side + "_arm": console.normalized_scale(self.env.station.arm.ta[side].span_ticks[:5])
            for side in self.env.arms
        }
        sample, info = self.env.reset()
        print(f"[sim] {name} episode seed={info['seed']}", flush=True)
        if SHOW_3D:
            self.viewer = open_viewer(self.env)
        self.publish(sample)

    def publish(self, sample):
        self.sample = sample
        for key, rgb in sample["images"].items():
            self.frames[key] = (time.monotonic(), cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR))

    def step(self, commands):
        action = np.concatenate([commands[side + "_arm"] for side in self.env.arms])
        started = time.monotonic()
        sample, _, terminated, truncated, info = self.env.step(action)
        self.publish(sample)
        report_delay("physics and camera capture", started)
        return info["reason"] if terminated or truncated else None


class SimConsole(console.Console):
    def feed_label(self, role):
        return "SAPIEN" if role in self.controller.camera_ports else "Unused for this task"

    def refresh(self):
        super().refresh()
        self.buttons["release"].configure(state="disabled")
        if self.controller.gate.latched.is_set():
            for selector in self.selectors:
                selector.configure(state="disabled")

    def select_task(self, _event=None):
        changed = self.controller.simulation.task_name != self.task.get()
        super().select_task(_event)
        if changed:
            self.start("home")

    def start(self, operation):
        self.controller.running_policy = operation == "run"
        super().start(operation)
        if self.busy and operation == "home":
            self.status.set("Loading simulated station…")
        elif self.busy and operation == "run":
            self.status.set("Running policy for up to 45 simulated seconds. Press Esc to stop.")

    def tick(self):
        started = time.monotonic()
        super().tick()
        report_delay("TA console redraw", started)

    def pump(self):
        station = self.controller.simulation
        viewer = station.viewer
        if viewer is not None and not self.closing:
            try:
                started = time.monotonic()
                viewer.render()
                report_delay("3D viewer", started)
                if not viewer.closed:
                    viewer.paused = viewer.plugins[0].was_paused
            except Exception as error:
                station.viewer = None
                self.stop()
                self.status.set(f"Viewer failed: {error}. Reset stop, then Reset.")
                viewer = None
            if viewer is not None and viewer.closed:
                station.viewer = None
                self.stop()
        paused = (viewer is not None and not viewer.closed and viewer.paused
                  and self.controller.running_policy and not self.controller.gate.latched.is_set())
        if not paused:
            self.process_request()
        # While physics is paused the current sample remains valid.
        now = time.monotonic()
        for key, (timestamp, frame) in station.frames.items():
            if now - timestamp > console.CAMERA_MAX_AGE / 2:
                station.frames[key] = (now, frame)
        self.root.after(5, self.pump)

    def process_request(self):
        try:
            result, operation, args = self.controller.requests.get_nowait()
        except queue.Empty:
            pass
        else:
            try:
                result.set_result(self.controller.gate.call(operation, *args))
            except Exception as error:
                result.set_exception(error)


def run(policy=None):
    if console.GUI_IMPORT_ERROR:
        raise RuntimeError(console.GUI_IMPORT_ERROR)
    log_path = HERE / "outputs" / "console.jsonl"
    log_path.parent.mkdir(exist_ok=True)
    console.RUN_LOG.setLevel(logging.INFO)
    console.RUN_LOG.propagate = False
    console.RUN_LOG.addHandler(logging.FileHandler(log_path, encoding="utf-8"))
    print(f"Console log: {log_path}", flush=True)
    root = console.tk.Tk()
    controller = SimController(policy)
    try:
        window = SimConsole(root, controller)
        root.after(20, window.pump)
        root.mainloop()
    finally:
        controller.gate.latched.set()
        controller.simulation.close()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--policy", choices=("jonas", "luca"), default="jonas")
    args = parser.parse_args()
    run(LUCA_POLICY if args.policy == "luca" else POLICY)
