import cv2
import json
import numpy as np
from backend import Backend, BIAS, ROOT
from grasp import OPEN_RAD, PickupController
from joint_calibration import seeded_perturbation
from so101.simulator.cameras import Orbit
from station import scene
from vision import capture
from tasks import MotionStalled, TargetUnavailable, run

SEEDS = {"lift": 2, "stack": 75, "sort": 75}
WINDOW_TITLE = "Track 1  |  Front, active wrist, robot overview  |  Esc stops"
LIFT_STACK_ATTEMPTS = 4


class Simulation(Backend):
    def __init__(self, task, profile, color, seed, display=True):
        super().__init__(task, "sim", profile)
        settings = json.loads((ROOT / "calibration" / "profiles" / "sim" / (profile + ".json")).read_text())
        self.front_delta = np.asarray(settings.get("front_camera_delta_world_mm", [0, 0, 0]), dtype=float)
        if self.front_delta.shape != (3,) or not np.all(np.isfinite(self.front_delta)) or np.any(abs(self.front_delta) > 100):
            raise ValueError("Invalid front camera calibration")
        self.env = scene(task, seed, color)
        self.hz = self.env.station.scene.physics_hz
        self.display = display
        self.world = self.env.world
        if self.display:
            view = self.env.config.operator_view
            cameras = self.env.station.cameras
            size = 2 * cameras.width_px
            self.overview = self.world.scene.add_camera(
                "Robot overview", size, size,
                np.deg2rad(view.fovy_deg), cameras.rig.near_m, cameras.rig.far_m,
            )
            orbit = Orbit(view)
            orbit.yaw, orbit.elevation = np.deg2rad([-15, 24])
            self.overview.entity.pose = orbit.pose()
            cv2.namedWindow(WINDOW_TITLE, cv2.WINDOW_NORMAL)
            cv2.resizeWindow(WINDOW_TITLE, 1040, 1560)
        self.bias["right"] -= BIAS
        self.reason = None

    def read(self, side):
        q = getattr(self.world, side).get_qpos().astype(float)
        q[:5] += np.deg2rad(self.bias[side])
        return q

    def view(self, side):
        camera = {
            "left": self.world.left_wrist,
            "right": self.world.wrist,
            "front": self.world.front,
        }[side]
        view = capture(self.world.scene, camera)
        if side == "front":
            view.pose[:3, 3] += self.front_delta / 1000
        return view

    def stride(self, step):
        return self.arm_speed_multiplier * step

    def root_view(self, side):
        view = capture(self.world.scene, self.overview)
        position = getattr(self.world, side).get_root_pose().p
        pixel = tuple(np.rint(view.project(position)).astype(int))
        cv2.drawMarker(view.rgb, pixel, (255, 230, 80), cv2.MARKER_CROSS, 18, 2)
        x, y, z = position * 1000
        label = f"{side.title()} root (mm)  X {x:.1f}  Y {y:.1f}  Z {z:.1f}"
        cv2.putText(view.rgb, label, (12, 25), cv2.FONT_HERSHEY_SIMPLEX, 0.55,
                    (255, 230, 80), 2, cv2.LINE_AA)
        return view.rgb

    def camera_tile(self, side):
        rgb = self.view(side).rgb
        height, width = rgb.shape[:2]
        padding = width - height
        return cv2.copyMakeBorder(
            rgb, padding // 2, padding - padding // 2, 0, 0, cv2.BORDER_CONSTANT
        )

    def step(self, side, q=None, jaw=None):
        arm = getattr(self.world, side)
        joints = arm.get_active_joints()
        if q is not None:
            for joint, value in zip(
                joints[:5], q - np.deg2rad(self.bias[side]), strict=True
            ):
                joint.set_drive_target(float(value))
        if jaw is not None:
            joints[-1].set_drive_target(float(jaw))
        force = arm.compute_passive_force(gravity=True, coriolis_and_centrifugal=False)
        force[-1] = 0
        arm.set_qf(force)
        self.world.scene.step()
        self.env.physics_ticks += 1
        self.metrics, self.reason = self.env.measure_tick()
        if self.display and self.env.physics_ticks % 20 == 1:
            cameras = np.hstack((self.camera_tile("front"), self.camera_tile(side)))
            rgb = np.vstack((cameras, self.root_view(side)))
            cv2.imshow(WINDOW_TITLE, cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR))
            if cv2.waitKey(1) == 27:
                raise InterruptedError("Stopped")


def run_lift_stack(io, task, color, mode):
    arm = PickupController(io, "right", recover_motion=True)
    neutral = arm.joints_now()
    for attempt in range(LIFT_STACK_ATTEMPTS):
        arm.retry = attempt
        failure = None
        try:
            run(io, task, color, mode, arm=arm)
        except (MotionStalled, TargetUnavailable) as exc:
            failure = exc
        io.hold("right", 1.0)
        if io.reason == "success":
            return
        if attempt + 1 == LIFT_STACK_ATTEMPTS:
            if failure is not None:
                raise failure
            return
        print(f"  attempt {attempt + 1}: {failure or 'task goal not reached'}. Releasing and returning to neutral")
        arm.set_jaw(OPEN_RAD)
        if not arm.follow([neutral], tolerance_deg=2.5, step_rad=0.004):
            raise MotionStalled("Could not return to neutral for recovery") from failure
        io.hold("right", 0.30)


def simulate(
    task,
    profile="default",
    color="red",
    mode="auto",
    seed=None,
    display=True,
    *,
    joint_calibration_error_deg=None,
    front_camera_position_error_mm=None,
):
    if front_camera_position_error_mm is not None:
        camera_error = np.asarray(front_camera_position_error_mm, dtype=float)
        if camera_error.shape != (3,) or not np.all(np.isfinite(camera_error)):
            raise ValueError("Expected three finite camera position offsets in millimeters")
    seed = SEEDS[task] if seed is None else seed
    if task == "sort":
        print(f"Sort seed {seed}, {color} on the right")
    io = Simulation(task, profile, color, seed, display)
    try:
        if front_camera_position_error_mm is not None:
            io.front_delta += camera_error
        if joint_calibration_error_deg is not None:
            offsets = np.asarray(joint_calibration_error_deg, dtype=float)
            if offsets.shape != (5,) or not np.all(np.isfinite(offsets)):
                raise ValueError("Expected five finite joint calibration offsets in degrees")
            io.bias["right"] += offsets
        if task == "sort":
            try:
                run(io, task, color, mode)
            except TargetUnavailable as exc:
                print(f"Sort stopped: {exc}")
            io.hold("right", 1.0)
        else:
            run_lift_stack(io, task, color, mode)
        print(io.metrics)
        return io.reason == "success"
    finally:
        io.env.close()
        cv2.destroyAllWindows()


if __name__ == "__main__":
    import os
    import json

    options = json.loads(os.environ["TRACK1"])
    seed = options.get("seed") if options["random"] else None
    if options["random"] and seed is None:
        seed = int(np.random.SeedSequence().entropy)
    noise = options.get("joint_noise_bound_deg", 0)
    offsets = None
    if noise:
        trial_seed = options["seed"]
        scene_seed, offsets = seeded_perturbation(trial_seed, noise)
        if options["random"]:
            seed = scene_seed
        print(f"Seed {trial_seed}, joint offsets (deg): {offsets.tolist()}")
    try:
        passed = simulate(
            options["task"], options["profile"], options["color"], options["mode"], seed,
            joint_calibration_error_deg=offsets,
        )
    except (MotionStalled, TargetUnavailable) as exc:
        if not noise:
            raise
        print(exc)
        passed = False
    except InterruptedError:
        raise SystemExit(3)
    raise SystemExit(0 if passed else 2)
