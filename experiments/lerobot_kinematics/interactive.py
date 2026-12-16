"""Move the simulated right arm to Cartesian targets with LeRobot IK."""
import time
from pathlib import Path

import cv2
import numpy as np
from lerobot.model.kinematics import RobotKinematics

from scripts.replay_ta_fixed import replay_env
from scripts.view_ta import Camera, render

ROOT = Path(__file__).resolve().parents[2]
URDF = ROOT / 'guidance/track1_details/track1_reference_scripts/assets/SO101/so101.urdf'
# Four corners of a 6 cm square. Z is fingertip height above the table.
CORNERS = {'1': (0.16, -0.03), '2': (0.22, -0.03),
           '3': (0.22, 0.03), '4': (0.16, 0.03)}
HEIGHTS = {'low': 0.035, 'high': 0.07}
VIEWS = {
    'j': ('free', 'Free-fly camera'),
    'k': ('front', 'Front camera'),
    'l': ('wrist', 'Right wrist camera'),
}
TITLE = 'LeRobot IK'
HELP = '1-4 corners   H toggle height   WASD fly   Q/E down/up   R recenter   Esc exit'
MOUSE_HELP = 'Drag orbit   Shift-drag look   Scroll or +/- zoom'


class OrbitCamera(Camera):
    def mouse(self, event, x, y, flags, param):
        if event == cv2.EVENT_MOUSEMOVE and flags & cv2.EVENT_FLAG_LBUTTON:
            flags ^= cv2.EVENT_FLAG_SHIFTKEY
        super().mouse(event, x, y, flags, param)


def move_to_target(ik, arm, joints, key, height):
    # SAPIEN returns float32, but Placo's bindings require double precision.
    current = np.rad2deg(np.asarray(arm.get_qpos()[:len(joints)], dtype=np.float64))
    x, y = CORNERS[key]
    yaw = np.arctan2(y, x) + np.pi
    c, s = np.cos(yaw), np.sin(yaw)
    pose = np.array([[c, s, 0, x], [s, -c, 0, y],
                     [0, 0, -1, height - arm.get_root_pose().p[2]], [0, 0, 0, 1]])
    try:
        solution = ik.inverse_kinematics(current, pose, orientation_weight=0.1, max_iters=100)
    except RuntimeError:
        return f'Target {key} rejected (IK solver failed)'
    angles = np.deg2rad(solution)
    limits = np.array([joint.get_limits()[0] for joint in joints])
    if not np.isfinite(angles).all() or np.any(angles < limits[:, 0]) or np.any(angles > limits[:, 1]):
        return f'Target {key} rejected (invalid joint angles)'
    achieved = ik.forward_kinematics(solution)
    error = np.linalg.norm(achieved[:3, 3] - pose[:3, 3])
    tilt = np.rad2deg(np.arccos(np.clip(-achieved[2, 2], -1, 1)))
    if not np.isfinite(error) or error > 0.01 or not np.isfinite(tilt) or tilt > 5:
        return f'Target {key} rejected (IK error {error:.3f} m, tilt {tilt:.1f} deg)'
    for joint, angle in zip(joints, angles, strict=True):
        joint.set_drive_target(float(angle))
    return f'Corner {key}   height {height * 100:.1f} cm   tilt {tilt:.1f} deg'


def main():
    env = replay_env('lift', None, 'ta_refined')
    try:
        env.capture_images = False
        env.reset(seed=3)
        arm = env.world.right
        joints = arm.get_active_joints()[:5]
        names = [j.name for j in joints]
        ik = RobotKinematics(str(URDF), target_frame_name='gripper_frame_link', joint_names=names)
        camera = OrbitCamera(env.config.operator_view)
        eye = env.world.scene.add_camera('IK free', 1152, 720, np.deg2rad(45), 0.005, 5)
        cv2.namedWindow(TITLE)
        cv2.setMouseCallback(TITLE, camera.mouse)
        status = 'Press 1-4 to move'
        view = 'free'
        height = 'low'
        corner = None
        while True:
            start = time.monotonic()
            for _ in range(env.substeps):
                env.world.scene.step()
            rgb = render(env.world, eye, camera.pose(), view)
            frame = cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR)
            if view != 'free':
                frame = cv2.resize(frame, (960, 720), interpolation=cv2.INTER_LINEAR)
            frame = cv2.copyMakeBorder(frame, 0, 100, 0, 0, cv2.BORDER_CONSTANT, value=(35, 29, 21))
            camera_labels = '    '.join(
                f'{key} {label}' + (' [active]' if name == view else '')
                for key, (name, label) in VIEWS.items()
            )
            for y, line in enumerate((camera_labels, status, HELP, MOUSE_HELP)):
                cv2.putText(frame, line, (16, 741 + 23 * y), cv2.FONT_HERSHEY_SIMPLEX,
                            0.54, (221, 240, 231), 1, cv2.LINE_AA)
            cv2.imshow(TITLE, frame)
            code = cv2.waitKey(max(1, int((1 / env.config.control_hz - (time.monotonic() - start)) * 1000)))
            if code == 27 or cv2.getWindowProperty(TITLE, cv2.WND_PROP_VISIBLE) < 1:
                break
            if code < 0:
                continue
            key = chr(code & 255).lower()
            if key in CORNERS:
                corner = key
                status = move_to_target(ik, arm, joints, corner, HEIGHTS[height])
            elif key == 'h':
                height = 'high' if height == 'low' else 'low'
                status = f'{height.title()} height selected'
                if corner is not None:
                    status = move_to_target(ik, arm, joints, corner, HEIGHTS[height])
            elif key in VIEWS:
                view, _ = VIEWS[key]
            elif key in 'wasdqer+-=':
                view = 'free'
                camera.move(key)
    finally:
        cv2.destroyAllWindows()
        env.close()


if __name__ == '__main__':
    main()
