import json

import numpy as np

from experiments.lerobot_kinematics.interactive import replay_env

from .manual import (
    FRONT_LINE,
    HERE,
    INNER_FACE_TIP,
    MIDDLE_LINE,
    ROOT_XYZ,
    TAPE_HEIGHT,
    Motion,
)
from .panel import FOLDED, POSES, convert
from .simulate import PRACTICE_BIAS, simulation_geometry


def main():
    env = replay_env("lift", None, "ta_refined")
    try:
        env.capture_images = False
        env.reset(seed=3)
        arm = env.world.right
        for link in arm.get_links():
            link.disable_gravity = True

        def read():
            return np.rad2deg(arm.get_qpos()[:5].astype(float))

        bias = PRACTICE_BIAS
        perfect = json.loads((HERE / "profiles/sim/perfect.json").read_text())
        perfect_bias = np.array(perfect["right_arm"][:5])
        perfect_base = np.array(perfect["root_delta_world_mm"]["right"])
        np.testing.assert_array_equal(perfect_bias, bias)
        m = Motion(read() - bias, simulation_geometry(arm))
        # A wrong shoulder estimate at reset must not block an in-range pan jog.
        start = read() - bias
        estimate = np.array([0.0, -16.0, 13.0, -1.0, 1.0])
        jog = start + estimate
        jog[0] += 1
        m.select(jog, estimate)
        assert m.step(start, 0.04)[0] > start[0]
        m.select(np.full(5, 180.0), estimate)
        assert m.status.startswith("Blocked")
        m.command = start.copy()

        front_points = {"Right": -0.040, "Center": 0.0, "Left": 0.040}
        middle_points = {"Near": -0.025, "Center": 0.0, "Far": 0.025}
        tape = [(FRONT_LINE, point) for point in front_points]
        tape += [(MIDDLE_LINE, point) for point in middle_points]
        joint_poses = [(name, None) for name in POSES]
        layout = env.station.layout
        right = np.array(layout.zones["right"])
        root = arm.get_root_pose().to_transformation_matrix()
        np.testing.assert_allclose(root[:3, 3], ROOT_XYZ + perfect_base / 1000, atol=1e-6)
        for base_mm in [perfect_base, np.array([5.0, -7.0, 3.0])]:
            corrected_root = root.copy()
            corrected_root[:3, 3] += base_mm / 1000
            for name, point in tape:
                angles = m.select_tape(name, point, bias, base_mm)
                assert angles is not None, (name, point, base_mm)
                frame = corrected_root @ m.model.forward_kinematics(np.array(angles))
                x, y, z, _ = frame @ INNER_FACE_TIP
                np.testing.assert_allclose(z, TAPE_HEIGHT, atol=0.0001)
                np.testing.assert_allclose(frame[:3, 2], [0, 0, -1], atol=0.0001)
                if name == FRONT_LINE:
                    front_center = layout.near_boundary_m + layout.tape_width_m / 2
                    np.testing.assert_allclose(x, front_center, atol=0.0001)
                    y_target = right[:, 1].mean() + front_points[point]
                    np.testing.assert_allclose(y, y_target, atol=0.0001)
                    np.testing.assert_allclose(frame[:3, 1], [0, 1, 0], atol=0.0001)
                else:
                    np.testing.assert_allclose(y, layout.rail_centers[1], atol=0.0001)
                    np.testing.assert_allclose(x, 0.205 + middle_points[point], atol=0.0001)
                    assert right[0, 0] < x < right[1, 0]
                    np.testing.assert_allclose(frame[:3, 1], [-1, 0, 0], atol=0.0001)
        for offset in [np.zeros(5), perfect_bias]:
            for name, point in joint_poses + tape:
                if point is not None:
                    goal = m.select_tape(name, point, offset, perfect_base)
                    assert goal is not None, (name, point)
                else:
                    goal = convert(POSES[name])
                    direction = m.model.forward_kinematics(np.array(goal, float))[:3, 2]
                    np.testing.assert_allclose(
                        direction,
                        [1, 0, 0]
                        if name == "Front"
                        else [0, 0, 1 if name in ("Vertical", FOLDED) else -1],
                        atol=0.00003,
                    )
                    m.select(goal, offset)
                for _ in range(int(15 * env.config.control_hz)):
                    cmd = m.step(read() - bias, 1 / env.config.control_hz)
                    for j, x in zip(
                        arm.get_active_joints()[:5], np.deg2rad(cmd + bias)
                    ):
                        j.set_drive_target(float(x))
                    for _ in range(env.substeps):
                        env.world.scene.step()
                if point is None and np.array_equal(offset, bias):
                    links = {link.name: link.entity_pose.p for link in arm.get_links()}
                    upper_arm = links["lower_arm_link"] - links["upper_arm_link"]
                    forearm = links["wrist_link"] - links["lower_arm_link"]
                    upper_arm = root[:3, :3].T @ (upper_arm / np.linalg.norm(upper_arm))
                    forearm = root[:3, :3].T @ (forearm / np.linalg.norm(forearm))
                    if name == "Front":
                        np.testing.assert_allclose(
                            [upper_arm, forearm], [[1, 0, 0]] * 2, atol=0.001
                        )
                    elif name == "Vertical":
                        np.testing.assert_allclose(
                            [upper_arm, forearm], [[0, 0, 1]] * 2, atol=0.001
                        )
                    elif name == FOLDED:
                        np.testing.assert_allclose(
                            upper_arm[2], np.sin(np.deg2rad(15)), atol=0.001
                        )
                        np.testing.assert_allclose(forearm, [1, 0, 0], atol=0.001)
                    else:
                        pan = np.deg2rad(POSES[name][0])
                        np.testing.assert_allclose(upper_arm, [0, 0, 1], atol=0.001)
                        np.testing.assert_allclose(
                            forearm, [np.cos(pan), -np.sin(pan), 0], atol=0.001
                        )
                error = max(abs(read() - bias + offset - goal))
                label = f"{name} {point}" if point is not None else name
                print(label, m.status, round(error, 3))
                assert error < 0.1
    finally:
        env.close()


if __name__ == "__main__":
    main()
