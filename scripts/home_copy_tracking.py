"""Compare command-only replay against cube motion estimated from the real wrist video.

Run with `uv run --locked --with scipy python -m scripts.home_copy_tracking`.
No observed pose, timing labels or fitted trajectory are injected into the replay.
"""

import argparse
import json

import cv2 as cv
import numpy as np
from scipy.spatial.transform import Rotation

from so101.simulator.home_copy import EDGE, PHYSICAL, REFINED, HomeCopy

from .home_copy_replay import OUT, TAKES, read, replay
from .home_servo_audit import contact_state, intervals
from .home_wrist_pose import measure, silhouette

CUBE_TAKES = list(TAKES)[1:]


def matrix(pose):
    m = pose.to_transformation_matrix().astype(float)
    m[:3, 3] *= 1000
    return m


def measured_cameras(y, times):
    """Use a separate kinematic arm for the camera. Interpolate the encoder log."""
    fk = HomeCopy([], config=REFINED, visuals=False)
    holder = next(link for link in fk.arm.links if link.name == "gripper_link")
    joints = np.stack([np.interp(times, y[:, 0], j) for j in y[:, 1:].T], axis=1)
    cameras = []
    for q in joints:
        fk.arm.set_qpos(np.pad(fk.angles(q), (0, fk.arm.dof - 6)))
        cameras.append(matrix(holder.entity_pose) @ fk.wrist_mount)
    return np.stack(cameras)


def batches(folder, color, times, batch_size=24):
    cap = cv.VideoCapture(str(folder / "wrist.mp4"))
    pending = []
    try:
        for i in range(len(times)):
            ok, image = cap.read()
            if not ok:
                raise OSError(f"Wrist frame {i} unavailable in {folder}")
            hull = silhouette(image, color)
            if hull is not None:
                pending.append((i, image, hull))
            if len(pending) == batch_size:
                yield pending
                pending = []
        if pending:
            yield pending
    finally:
        cap.release()


def observe(label):
    """Measure pose in every usable frame before constructing a simulated scene."""
    folder, meta, _, y = read(label)
    frames = [
        r
        for r in map(json.loads, (folder / "frames.jsonl").read_text().splitlines())
        if r["camera"] == "wrist"
    ]
    if any(r["frame"] != i for i, r in enumerate(frames)):
        raise ValueError("Missing or reordered wrist frames")
    times = np.array([r["t"] for r in frames]) - REFINED["wrist_lag_s"]
    cameras = measured_cameras(y, times)
    rows = []
    for batch in batches(folder, meta["trial"]["color"], times):
        ids, images, masks = zip(*batch)
        ids = np.array(ids)
        pose, error, evidence, offset = measure(images, cameras[ids], masks)
        rows.append(np.c_[ids, pose, error, evidence, offset])
    if not rows:
        raise ValueError("No untruncated cube silhouettes")
    estimated = np.vstack(rows)
    ids = estimated[:, 0].astype(int)
    valid = (
        (estimated[:, 7] < 4.0)
        & (estimated[:, 8] > 28.0)
        & (abs(estimated[:, 9]) < 5.0)
    )
    closed = [(a, b) for a, b in intervals(y[:, 0], y[:, -1] < 18) if a > y[0, 0]]
    return {
        "frame": ids,
        "t": times[ids],
        "camera": cameras[ids],
        "pose": estimated[:, 1:7],
        "valid": valid,
        "hull_error_px": estimated[:, 7],
        "edge_support": estimated[:, 8],
        "hull_offset_px": estimated[:, 9],
        "closed": np.array(closed),
        "n_frames": len(times),
    }


def rotations(pose):
    return Rotation.from_euler("ZYX", pose[:, 3:], degrees=True).as_matrix()


def orientation_error(a, b):
    """Minimum 3D angular distance in degrees over the 24 cube symmetries."""
    relative = a.transpose(0, 2, 1) @ b
    trace = np.einsum(
        "nij,kij->nk", relative, Rotation.create_group("O").as_matrix()
    ).max(1)
    return np.rad2deg(np.arccos(((trace - 1) / 2).clip(-1, 1)))


def yaw_delta(angle):
    return (angle + 45) % 90 - 45


def clearance(pose):
    """Lowest point relative to the nominal tabletop, with rounded corners."""
    radius = REFINED["rounding_mm"]
    return (
        pose[:, 2] - radius - (EDGE / 2 - radius) * np.abs(rotations(pose)[:, 2]).sum(1)
    )


def relative(camera, pose):
    inv = camera[:, :3, :3].transpose(0, 2, 1)
    return (inv @ (pose[:, :3] - camera[:, :3, 3])[..., None])[..., 0], inv @ rotations(
        pose
    )


def predict(label, config, times):
    """Sample both the virtual camera and block at the nearest physics tick."""
    samples = {}
    ticks = np.rint(times * HomeCopy.hz).astype(int)
    wanted = set(ticks)

    def collect(sim, t):
        if sim.tick not in wanted:
            return
        holder = next(link for link in sim.arm.links if link.name == "gripper_link")
        samples[sim.tick] = (
            matrix(sim.cubes[0].pose),
            matrix(holder.entity_pose) @ sim.wrist_mount,
            contact_state(sim),
        )

    replay(label, config, sample=collect, visuals=False, outline=True)
    valid = np.isin(ticks, list(samples))
    if not valid.any():
        raise ValueError("Wrist frames outside the replay interval")
    # Keep the arrays aligned even for exposures just outside the recording.
    # Those frames are masked in all paired summaries.
    fallback = next(iter(samples.values()))
    block, cam, contacts = map(
        np.stack, zip(*(samples.get(i, fallback) for i in ticks))
    )
    pose = np.c_[
        block[:, :3, 3],
        Rotation.from_matrix(block[:, :3, :3]).as_euler("ZYX", degrees=True),
    ]
    return {"pose": pose, "camera": cam, "contacts": contacts, "valid": valid}


def yaw_center(a):
    """Robust circular center in degrees modulo 90."""
    seed = np.rad2deg(np.angle(np.mean(np.exp(4j * np.deg2rad(a))))) / 4
    return yaw_delta(seed + np.median(yaw_delta(a - seed)))


def summarize(obs, sim):
    """Common times for the two traces. The jaw threshold is a proxy for release."""
    t = obs["t"]
    valid = obs["valid"] & sim["valid"]
    closed = obs["closed"]
    start, end = closed[0, 0], closed[-1, 1]
    x, r = relative(obs["camera"], obs["pose"])
    y, s = relative(sim["camera"], sim["pose"])
    mm = np.linalg.norm(x - y, axis=1)
    deg = orientation_error(r, s)
    hold = np.zeros(len(t), bool)
    for a, b in closed:
        hold |= (a + 0.25 < t) & (t < b - 0.25)
    phases = {
        "approach": (t > start - 0.5) & (t < start),
        "hold": hold,
        "opening": abs(t - end) <= 0.20,
        "after": (t >= end + 0.25) & (t < end + 0.75),
    }
    result = {}
    for name, phase in phases.items():
        mask = valid & phase
        record = {"frames": int(mask.sum())}
        if mask.any():
            record.update(
                mean_mm=mm[mask].mean(),
                mean_deg=deg[mask].mean(),
                p95_mm=np.percentile(mm[mask], 95),
                p95_deg=np.percentile(deg[mask], 95),
            )
        result[name] = record
    # The per-take post-release level cancels much of the absolute FK height bias.
    before = valid & (t >= end - 0.145) & (t <= end - 0.045)
    after = valid & phases["after"]
    if before.sum() >= 2 and after.sum() >= 4:
        for name, trace in [("wrist", obs), ("replay", sim)]:
            p = trace["pose"]
            gap = clearance(p)
            pre = yaw_center(p[before, 3])
            post = yaw_center(p[after, 3])
            result[name] = {
                "gap_before_opening_mm": np.median(gap[before]) - np.median(gap[after]),
                "yaw_before_deg": pre,
                "yaw_after_deg": post,
                "yaw_change_deg": yaw_delta(post - pre),
                "shift_xy_mm": np.linalg.norm(
                    np.median(p[before, :2], 0) - np.median(p[after, :2], 0)
                ),
            }
    return result


def run(label):
    obs = observe(label)
    OUT.mkdir(exist_ok=True, parents=True)
    np.savez_compressed(OUT / f"wrist-{label}.npz", **obs)
    result = {
        "take": label,
        "closed_s": obs["closed"].tolist(),
        "wrist_frames": int(obs["n_frames"]),
        "accepted_frames": int(obs["valid"].sum()),
    }
    for name, config in [("physical", PHYSICAL), ("refined", REFINED)]:
        sim = predict(label, config, obs["t"])
        np.savez_compressed(OUT / f"{name}-tracking-{label}.npz", **sim)
        result[name] = summarize(obs, sim)
    (OUT / f"tracking-{label}.json").write_text(
        json.dumps(result, indent=2, allow_nan=False) + "\n"
    )
    print(
        label,
        result["accepted_frames"],
        "accepted frames",
        OUT / f"tracking-{label}.json",
        flush=True,
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("takes", nargs="*", default=CUBE_TAKES)
    args = parser.parse_args()
    cv.setNumThreads(1)
    for label in args.takes:
        if label not in CUBE_TAKES:
            parser.error(f"Expected one of {CUBE_TAKES}")
        run(label)


if __name__ == "__main__":
    main()
