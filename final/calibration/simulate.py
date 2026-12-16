"""Interactive calibration of either simulated follower."""

import time

import cv2
import numpy as np

from station import scene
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


VIEWS = {
    "j": ("free", "Free-fly camera"),
    "k": ("front", "Front camera"),
    "l": ("wrist", "Right wrist camera"),
}


class OrbitCamera(Camera):
    def mouse(self, event, x, y, flags, param):
        if event == cv2.EVENT_MOUSEMOVE and flags & cv2.EVENT_FLAG_LBUTTON:
            flags ^= cv2.EVENT_FLAG_SHIFTKEY
        super().mouse(event, x, y, flags, param)


from .manual import Panel, SIDE
from backend import BIAS

TITLE = "SO-101   /   Calibration practice"


PRACTICE_BIAS = BIAS if SIDE == "right" else np.zeros(5)


def simulation_geometry(arm):
    limits = np.rad2deg(
        [joint.get_limits()[0] for joint in arm.get_active_joints()[:5]]
    )
    return PRACTICE_BIAS, limits


def main():
    bias = PRACTICE_BIAS
    env = scene("lift" if SIDE == "right" else "sort", 3)
    panel = None
    try:
        env.capture_images = False
        arm = getattr(env.world, SIDE)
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
                view = "left_wrist" if key == "l" and SIDE == "left" else VIEWS[key][0]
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
