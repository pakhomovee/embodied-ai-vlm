"""Run a robot_console2 submission against Track 1 physics."""
import sys
from pathlib import Path

import cv2
import numpy as np

HERE = Path(__file__).resolve().parent
sys.path[:0] = [
    str(HERE / "src"),
    str(HERE / "guidance/track1_details/robot_console2/scripts"),
]

import robot_console as console
from so101.config import compose_run
from so101.simulator.lift_env import LiftEnv
from so101.simulator.sort_env import SortEnv
from so101.simulator.stack_env import StackEnv

TASK = "lift"
POLICY = HERE / "dummy_eval.py"
NORMALIZED = True
SEED = 0
STATION = "station_8490"
SHOW_WINDOW = True
SHOW_3D = True
WINDOW = "Track 1 simulator"

ENVS = {"lift": LiftEnv, "stack": StackEnv, "sort": SortEnv}


class SimController(console.Controller):
    """Replace only the console's camera and follower reads."""

    def images(self, task_name):
        # SAPIEN already supplies RGB.
        return {key: self.prepare_frame(self.sample["images"][key]).copy()
                for key in console.TASKS[task_name].camera_roles}

    def read_state(self, robots):
        state = {}
        for side in robots:
            values = self.sample["state"][side].copy()
            if not np.isfinite(values).all():
                raise RuntimeError(f"Invalid position from {side}")
            values[-1] = np.clip(values[-1], 0, 100)
            if self.normalized:
                values = np.clip(values / self.scales[side], -100, 100).astype(np.float32)
            state[side] = values
        return state


def preview(step, images=None):
    roles = console.TASKS[TASK].camera_roles
    width = 1200 // len(roles)
    height = width * 3 // 4
    frame = np.full((height + 72, 1200, 3), 30, dtype=np.uint8)
    status = "Loading scene..." if images is None else f"Step {step}   |   {step / console.RATE:.1f} s"
    cv2.putText(frame, f"{TASK.title()}   |   {status}   |   Q or Esc to stop",
                (14, 26), cv2.FONT_HERSHEY_SIMPLEX, 0.65, (255, 255, 255), 1, cv2.LINE_AA)
    for index, role in enumerate(roles):
        x = index * width
        cv2.putText(frame, role.replace("_", " ").title(), (x + 14, 59),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.55, (220, 220, 220), 1, cv2.LINE_AA)
        if images is not None:
            rgb = cv2.resize(images[role], (width, height), interpolation=cv2.INTER_AREA)
            frame[72:, x:x + width] = cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR)
    cv2.imshow(WINDOW, frame)
    key = cv2.waitKey(10)
    return key in (27, ord("q")) or cv2.getWindowProperty(WINDOW, cv2.WND_PROP_VISIBLE) < 1


def open_viewer(env):
    import sapien
    from sapien.utils import Viewer
    from sapien.utils.viewer.control_window import ControlWindow

    # Keep the viewer's layout file outside the project.
    layout = Path.home() / ".cache" / "simulator-ta-interface" / "imgui.ini"
    sapien.render.set_imgui_ini_filename(str(layout))
    controls = ControlWindow()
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


def run():
    task = console.TASKS[TASK]
    config = compose_run(TASK + "_env", [f"setup={STATION}"])
    config.control_hz = console.RATE
    config.max_steps = console.TASK_RUN_SECONDS * console.RATE
    env = ENVS[TASK](config)
    controller = SimController({}, {}, POLICY.resolve(), normalized=NORMALIZED)
    controller.policy.reset(TASK, normalized=NORMALIZED)
    if NORMALIZED:
        controller.scales = {
            side + "_arm": console.normalized_scale(env.station.arm.ta[side].span_ticks[:5])
            for side in env.arms
        }
    controller.policy.set_normalized_scales(controller.scales)
    viewer = None
    try:
        if SHOW_WINDOW and preview(0):
            return
        controller.sample, _ = env.reset(seed=SEED)
        if SHOW_3D:
            viewer = open_viewer(env)
        while True:
            if viewer is not None:
                viewer.render()
                if viewer.closed:
                    return
            observation = controller.observation(TASK, task, task.homes, require_home=env.steps == 0)
            if SHOW_WINDOW and preview(env.steps, observation["images"]):
                return
            targets = controller.action(observation, len(task.homes))
            commands = {}
            for side, row in zip(task.homes, targets, strict=True):
                degrees = row * controller.scales.get(side, 1.0)
                degrees[-1] = np.clip(degrees[-1], 0, 100)
                commands[side] = degrees
            action = np.concatenate([commands[side + "_arm"] for side in env.arms])
            controller.sample, _, terminated, truncated, info = env.step(action)
            if terminated or truncated:
                print(f"{TASK}: {info['reason']} after {env.steps} steps")
                return info
    finally:
        if viewer is not None and not viewer.closed:
            viewer.close()
        if SHOW_WINDOW:
            cv2.destroyAllWindows()
        env.close()


if __name__ == "__main__":
    run()
