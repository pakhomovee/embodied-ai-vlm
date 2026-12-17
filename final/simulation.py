import cv2
import json
import numpy as np
from backend import Backend, BIAS, ROOT
from station import scene
from vision import capture
from tasks import TargetUnavailable, run

SEEDS = {"lift": 2, "stack": 75, "sort": 75}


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
        return step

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
            rgb = np.hstack([self.view(k).rgb for k in ("front", side)])
            cv2.imshow(
                "Track 1  |  Front and active wrist  |  Esc stops",
                cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR),
            )
            if cv2.waitKey(1) == 27:
                raise InterruptedError("Stopped")


def simulate(
    task, profile="default", color="red", mode="auto", seed=None, display=True
):
    seed = SEEDS[task] if seed is None else seed
    if task == "sort":
        print(f"Sort seed {seed}, {color} on the right")
    io = Simulation(task, profile, color, seed, display)
    try:
        try:
            run(io, task, color, mode)
        except TargetUnavailable as exc:
            if task != "sort":
                raise
            print(f"Sort stopped: {exc}")
        for _ in range(io.hz):
            io.step("right")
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
    try:
        passed = simulate(
            options["task"], options["profile"], options["color"], options["mode"], seed
        )
    except InterruptedError:
        raise SystemExit(3)
    raise SystemExit(0 if passed else 2)
