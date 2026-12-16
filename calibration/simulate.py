"""Right follower with an undisclosed encoder bias."""

import time

import cv2
import numpy as np

from experiments.lerobot_kinematics.interactive import (
    VIEWS,
    OrbitCamera,
    render,
    replay_env,
)

from .manual import Panel

TITLE = "SO-101   /   Calibration practice"


PRACTICE_BIAS = np.array([3.0, -2.0, -3.0, 1.0, 5.0])


def simulation_geometry(arm):
    limits = np.rad2deg(
        [joint.get_limits()[0] for joint in arm.get_active_joints()[:5]]
    )
    return PRACTICE_BIAS, limits


def main():
    bias = PRACTICE_BIAS
    env = replay_env("lift", None, "ta_refined")
    panel = None
    try:
        env.capture_images = False
        env.reset(seed=3)
        arm = env.world.right
        for link in arm.get_links():
            link.disable_gravity = True
        joints = arm.get_active_joints()[:5]

        def read():
            return np.rad2deg(arm.get_qpos()[:5].astype(float)) - bias

        panel = Panel(read(), "sim", simulation_geometry(arm))
        camera = OrbitCamera(env.config.operator_view)
        eye = env.world.scene.add_camera(
            "Calibration", 1152, 720, np.deg2rad(45), 0.005, 5
        )
        cv2.namedWindow(TITLE)
        cv2.setMouseCallback(TITLE, camera.mouse)
        view = "free"
        while panel.proc.poll() is None:
            start = time.monotonic()
            target = panel.step(read(), 1 / env.config.control_hz)
            for joint, angle in zip(joints, np.deg2rad(target + bias), strict=True):
                joint.set_drive_target(float(angle))
            for _ in range(env.substeps):
                env.world.scene.step()
            frame = cv2.cvtColor(
                render(env.world, eye, camera.pose(), view), cv2.COLOR_RGB2BGR
            )
            cv2.putText(
                frame,
                "J Free    K Front    L Wrist    |    Drag to orbit    R Reset view    Esc Exit",
                (14, 28),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.5,
                (255, 255, 255),
                1,
                cv2.LINE_AA,
            )
            cv2.imshow(TITLE, frame)
            code = cv2.waitKey(
                max(
                    1,
                    int(1000 * (1 / env.config.control_hz - time.monotonic() + start)),
                )
            )
            if code == 27 or cv2.getWindowProperty(TITLE, cv2.WND_PROP_VISIBLE) < 1:
                break
            key = chr(code & 255).lower()
            if key in VIEWS:
                view = VIEWS[key][0]
            elif key in "wasdqer+-=":
                view = "free"
                camera.move(key)
    finally:
        if panel:
            panel.close()
        cv2.destroyAllWindows()
        env.close()


if __name__ == "__main__":
    main()
