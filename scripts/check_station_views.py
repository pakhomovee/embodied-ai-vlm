"""Measure runtime optics and compare a single fixed Sort mount with archive fits."""

import argparse
import json

import cv2
import numpy as np
import sapien

from scripts import replay_ta_fixed as replay
from scripts.verify_ta_cameras import measurements, recording, sample_times
from so101.simulator.cameras import wrist_board_pose


def angles(rays):
    a, b = np.column_stack((rays, np.ones(2)))
    return float(np.degrees(np.arctan2(np.linalg.norm(np.cross(a, b)), a @ b)))


def fov(camera, remap=None):
    k = camera.get_intrinsic_matrix()
    w, h = (camera.width, camera.height) if remap is None else remap.shape[:2][::-1]
    # Pixel centers, using the final sensor map rather than the render buffer.
    uv = np.array([[0, h // 2], [w - 1, h // 2], [w // 2, 0], [w // 2, h - 1]])
    if remap is not None:
        assert np.all((remap >= 0) & (remap <= [camera.width - 1, camera.height - 1]))
        uv = remap[uv[:, 1], uv[:, 0]]
    rays = (uv - k[:2, 2]) / k.diagonal()[:2]
    return [angles(rays[:2]), angles(rays[2:])]


def closeup(world, board, out):
    eye = world.scene.add_camera("PCB inspection", 720, 600, 0.54, 0.002, 2)
    eye.entity.pose = board * sapien.Pose([-0.085, 0, 0], [2**-0.5, 2**-0.5, 0, 0])
    world.scene.update_render()
    eye.take_picture()
    rgb = eye.get_picture("Color")[:, :, :3]
    cv2.imwrite(
        str(out / "pcb.png"), (rgb[:, :, ::-1].clip(0, 1) * 255).astype("uint8")
    )


def audit(profile, archive_top=False):
    out = replay.ROOT / "runs/walkthroughs" / profile
    if not archive_top:
        out = out / "aligned"
    out.mkdir(exist_ok=True, parents=True)
    cases = replay.cases(profile)
    result = {}
    for task, ep in [("sort", 43), ("sort", 68), ("lift", 0), ("stack", 13)]:
        env = replay.replay_env(task, ep, profile, archive_top=archive_top)
        try:
            # Keep the pre-supersampling sheets available for the comparison viewer.
            env.station.cameras.high_fidelity = False
            path, requests = replay.initialize(env, cases[task, ep])
            w = env.world
            w.scene.update_render()
            entry = result[f"{task}-{ep}"] = {
                "front": fov(w.front, w.front_map),
                "top_xyz_mm": (w.front.global_pose.p * 1000).tolist(),
                "top_wxyz": w.front.global_pose.q.tolist(),
            }
            arms = {
                "right_wrist": (w.right, w.wrist),
                "left_wrist": (w.left, w.left_wrist),
            }
            if task != "sort":
                arms = {"wrist": (w.right, w.wrist)}

            def gripper(arm):
                return next(
                    l.entity.pose for l in arm.links if l.name == "gripper_link"
                )

            for name, (arm, cam) in arms.items():
                board = gripper(arm) * wrist_board_pose()
                local = gripper(arm).inv() * cam.global_pose
                entry[name] = {
                    "fov": fov(cam),
                    "xyz_mm": (local.p * 1000).tolist(),
                    "board_mm": ((board.inv() * cam.global_pose).p * 1000).tolist(),
                    "focal": float(cam.fx),
                    "quaternion": local.q.tolist(),
                }
                if name == "right_wrist" and ep == 43:
                    closeup(w, board, out)
                    fixed_pose, fixed_focal = local, cam.fx
            state = replay.archive(task)
            times = sample_times(
                np.stack(state["observation.state"][state["episode_index"] == ep])
            )
            videos = {
                v: recording(task, ep, v, times, len(path)) for v in ["front", *arms]
            }
            steps = replay.replay_frames(env, path, requests, stop_at_terminal=False)
            selected = [0, times[2]]
            if task == "sort":
                selected.append(times[7])
            entry["frames"] = selected
            pairs, trial = [], []
            sweep = {name: {} for name in arms}
            for t in range(max(times) + 1):
                if t:
                    next(steps)
                if t not in times:
                    continue
                sim = w.images(dual_arm=task == "sort")
                for name, (arm, cam) in arms.items():
                    pose = gripper(arm).inv() * cam.global_pose
                    np.testing.assert_allclose(
                        pose.p * 1000, entry[name]["xyz_mm"], atol=0.001
                    )
                    assert abs(pose.q @ entry[name]["quaternion"]) > 0.999999
                # Control experiment: change only the focal length at this
                # tick. Keep the scene, optical center, color and focus fixed.
                for setting, scale in (
                    ("fit", 1),
                    ("shorter", 0.9),
                    ("longer", 1.1),
                    ("course_50deg", None),
                ):
                    for name, (_, cam) in arms.items():
                        f = (
                            entry[name]["focal"] * scale
                            if scale
                            else cam.height / (2 * np.tan(np.deg2rad(25)))
                        )
                        cam.set_focal_lengths(f, f)
                    trial_images = (
                        sim if scale == 1 else w.images(dual_arm=task == "sort")
                    )
                    for name, (_, cam) in arms.items():
                        f = entry[name]["focal"]
                        cam.set_focal_lengths(f, f)
                        score = measurements(
                            videos[name][t], trial_images[name][:, :, ::-1], name, task
                        )
                        sweep[name].setdefault(setting, []).append(score["mae80"])
                if task != "sort":
                    cam = w.wrist
                    original, focal = cam.local_pose, cam.fx
                    cam.local_pose = (
                        cam.entity.pose.inv() * gripper(w.right) * fixed_pose
                    )
                    cam.set_focal_lengths(fixed_focal, fixed_focal)
                    alternative = w.images()["wrist"][:, :, ::-1]
                    np.testing.assert_allclose(
                        (gripper(w.right).inv() * cam.global_pose).p,
                        fixed_pose.p,
                        atol=1e-6,
                    )
                    cam.local_pose = original
                    cam.set_focal_lengths(focal, focal)
                    trial.append(
                        [
                            measurements(videos["wrist"][t], im, "wrist", task)["mae80"]
                            for im in (sim["wrist"][:, :, ::-1], alternative)
                        ]
                    )
                if t in selected:
                    pairs.append(
                        np.vstack(
                            [
                                np.hstack([videos[v][t], sim[v][:, :, ::-1]])
                                for v in videos
                            ]
                        )
                    )
            for name, settings in sweep.items():
                entry[name]["focal_trial_mae80"] = {
                    key: float(np.mean(scores)) for key, scores in settings.items()
                }
            if trial:
                entry["archive_vs_fixed_mae80"] = np.mean(trial, axis=0).tolist()
            if not cv2.imwrite(str(out / f"{task}-{ep}-views.jpg"), np.hstack(pairs)):
                raise OSError("Could not save paired station views")
        finally:
            env.close()
    (out / "optics.json").write_text(json.dumps(result, indent=2) + "\n")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--archive-top", action="store_true")
    args = parser.parse_args()
    for station in replay.WALKTHROUGHS:
        audit(station, args.archive_top)
