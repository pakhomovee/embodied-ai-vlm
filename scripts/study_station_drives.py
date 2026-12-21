"""Screen bounded left-arm Sort tracking gains against paired recorded motion, at frozen starts."""

import argparse
import csv
from pathlib import Path

import numpy as np
import sapien

from scripts import replay_ta_fixed as replay
from scripts.verify_ta_cameras import jaw_intervals, primary_hold
from so101.simulator.front import sensor_pixel
from so101.simulator.ta_placement import table_points
from so101.simulator.wrist import OPTICAL


def apply_visual_bevel(cube):
    """Use the extent and 0.45 mm visual edge cut from the catalogue mesh."""
    vertices = []
    for line in (
        (replay.ROOT / "assets/blocks/collection/box.obj").read_text().splitlines()
    ):
        if line.startswith("v "):
            vertices.append([float(v) * 30 for v in line.split()[1:]])
    original = cube.shape
    shape = sapien.physx.PhysxCollisionShapeConvexMesh(
        np.unique(vertices, axis=0), [0.001] * 3, original.physical_material
    )
    shape.local_pose = original.local_pose
    shape.contact_offset = original.contact_offset
    shape.rest_offset = original.rest_offset
    shape.set_collision_groups(original.get_collision_groups())
    body = cube.body
    mass, inertia, cmass = body.mass, body.inertia.copy(), body.cmass_local_pose
    original.set_collision_groups([0, 0, 0, 0])
    body.attach(shape)
    body.mass, body.inertia, body.cmass_local_pose = mass, inertia, cmass
    # The disabled nominal box remains the existing scorer's reference extent.


def sample(row, stiffness, damping, targets, *, bevel=False):
    episode = int(row["episode"])
    env = replay.replay_env("sort", episode, "ta_contact")
    try:
        path, requests = replay.initialize(env, row)
        if bevel:
            apply_visual_bevel(env.cubes["green"])
        drive = env.drives["left"]
        index = list(env.drives).index("left")
        for joint in drive.joints[:5]:
            joint.set_drive_properties(
                stiffness, damping, force_limit=env.station.arm.force_limit
            )
        meta = replay.archive("sort")
        state = np.stack(meta["observation.state"][meta["episode_index"] == episode])
        span = list(jaw_intervals(state, require_closing=True))[-1]
        cam = env.station.cameras
        K = np.array(
            [[cam.fx_px, 0, cam.cx_px], [0, cam.fy_px, cam.cy_px], [0, 0, 1.0]]
        )
        transform = env.world.front.global_pose.to_transformation_matrix()
        rotation = transform[:3, :3] @ OPTICAL
        records = []
        hold = [False]
        heights = [0.0]
        tracking = [[], []]
        first = None
        for frame, event in enumerate(
            replay.replay_frames(env, path, requests, stop_at_terminal=False), 1
        ):
            first = first or event
            cube = env.cubes["green"]
            _, held = env.grasp(env.contacts(cube), "left")
            hold.append(held)
            heights.append(cube.bounds()[0][2])
            carrying = span is not None and span[0] <= frame <= span[1]
            tracking[int(carrying)].append(
                np.rad2deg(drive.arm.qpos[drive.indices[:5]] - path[frame, index, :5])
            )
            if frame in targets and carrying:
                ray = rotation.T @ (cube.pose.p - transform[:3, 3])
                uv = sensor_pixel(
                    ray[:2] / ray[2],
                    K,
                    np.array(cam.distortion),
                    cam.front_edge_radius_px,
                )
                simulated = table_points(uv, env.station, 0.0, rendered=True)[0]
                observed = table_points(targets[frame], env.station, 0.0)[0]
                records.append(1000 * np.linalg.norm(simulated - observed))
        start, end = primary_hold(hold)

        def rms(group):
            return float(np.mean(np.square(group)) ** 0.5) if group else None

        return {
            "episode": episode,
            "bevel_mm": 0.45 if bevel else 0,
            "stiffness": stiffness,
            "damping": damping,
            "free_rms_deg": rms(tracking[0]),
            "loaded_rms_deg": rms(tracking[1]),
            "visible_transfer_samples": len(records),
            "ground_projection_median_mm": float(np.median(records))
            if records
            else None,
            "contact_start": start,
            "contact_end": end,
            "peak_clearance_mm": max(heights) * 1000,
            "success": int(first == "success"),
        }
    finally:
        env.close()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--bevel",
        action="store_true",
        help="Test the catalogue cube bevel at baseline drive gains",
    )
    parser.add_argument("--validation", action="store_true")
    parser.add_argument("--metrics", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    targets = {}
    for r in csv.DictReader(args.metrics.open()):
        if (
            r["task"] == "sort"
            and r["camera"] == "front"
            and float(r["green_real_area"]) >= 350
        ):
            targets.setdefault(int(r["episode"]), {})[int(r["frame"])] = [
                float(r["green_real_u"]),
                float(r["green_real_v"]),
            ]
    # Fixed interleaved selections span both archive camera sessions.
    selection = range(3, 100, 5) if args.validation else range(0, 100, 5)
    cases = replay.cases("ta_contact")
    with args.out.open("w") as stream:
        writer = None
        for episode in selection:
            for stiffness, damping in (
                [(80, 8)] if args.bevel else [(80, 8), (140, 8.5), (210, 9)]
            ):
                result = sample(
                    cases["sort", episode],
                    stiffness,
                    damping,
                    targets.get(episode, {}),
                    bevel=args.bevel,
                )
                if writer is None:
                    writer = csv.DictWriter(stream, fieldnames=result)
                    writer.writeheader()
                writer.writerow(result)
                stream.flush()


if __name__ == "__main__":
    main()
