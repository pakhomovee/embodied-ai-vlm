"""Post-hoc blue diagnostics. Never overwrite the original replay or configuration."""

import json

import cv2 as cv
import numpy as np

from .home_copy_replay import BASELINE as CONFIG
from .home_copy_replay import (
    OUT,
    HomeCopy,
    initial,
    phone_pose,
    read,
    replay,
    yaw,
)
from .verify_follower_pose import gripper

# Approximate top corners picked clockwise at 3x from (418,485) on the
# initial.png and final phone frame. Pixel-center correction for the resize.
QUADS = np.array(
    [
        [[96, 121], [210, 132], [196, 245], [84, 236]],
        [[387, 122], [495, 160], [453, 270], [345, 231]],
    ],
    float,
)
DEST = OUT / "blue-diagnosis"


def faces(meta):
    uv = (QUADS - 1) / 3 + [418, 485]
    xy = cv.perspectiveTransform(uv, np.linalg.inv(meta["table_xy_to_uv"]))
    eye = phone_pose(meta)[:3, 3]
    xy += (eye[:2] - xy) * 29 / eye[2]
    # Fit a square to all four edges.
    edges = np.roll(xy, -1, axis=1) - xy
    angles = np.arctan2(edges[:, :, 1], edges[:, :, 0])
    angle = np.degrees(np.angle(np.exp(4j * angles).mean(axis=1))) / 4
    return np.column_stack((xy.mean(axis=1), angle))


def fk(q):
    return gripper(q[:5] + CONFIG["joint_delta_deg"])


def simulate(data, *, cfg=CONFIG, pose=None, correction=None):
    folder, meta, sent, measured = data
    blocks, angles = initial(meta), yaw(folder, meta)
    if pose is not None:
        blocks, angles = [("blue", *pose[:2], 0)], [pose[2]]
    sim = HomeCopy(blocks, measured[0, 1:], pilot=meta, config=cfg, visuals=False, yaw_deg=angles)
    rows = []
    i = 0
    while sim.tick <= 26 * sim.hz:
        t = sim.tick / sim.hz
        while i < len(sent) and sent[i, 0] <= t:
            target = sent[i, 1:].copy()
            if correction is not None:
                # Diagnostic residual injection, only after transport. Never command jaw.
                target[:5] += correction[sim.tick] * np.clip((t - 21.5) / 0.5, 0, 1)
            sim.step(target, 0)
            i += 1
        T = sim.cubes[0].pose.to_transformation_matrix()
        angle = np.degrees(np.arctan2(T[1, 0], T[0, 0]))
        rows.append(np.r_[t, sim.state, T[:3, 3] * 1000, angle])
        sim.step()
    return np.array(rows)


def release_sheet(folder):
    """Match wrist frame receipts to the nearest physics tick. No time alignment fit."""
    rows = [json.loads(line) for line in (folder / "frames.jsonl").read_text().splitlines()]
    frames = [r for r in rows if r["camera"] == "wrist"]
    picks = [min(frames, key=lambda r: abs(r["t"] - t)) for t in (23.65, 23.87, 23.94, 24.17)]
    ticks = {round(r["t"] * HomeCopy.hz): i for i, r in enumerate(picks)}
    image = np.full((640, 1280, 3), (37, 29, 22), np.uint8)

    def title(x, y, text):
        cv.putText(
            image, text, (x, y), cv.FONT_HERSHEY_SIMPLEX, 0.65, (245, 241, 233), 1, cv.LINE_AA
        )

    title(15, 30, "BLUE    /    Recorded wrist    2x brightness")
    title(15, 333, "Simulated wrist    /    Original commands")
    cap = cv.VideoCapture(str(folder / "wrist.mp4"))
    for i, r in enumerate(picks):
        x = i * 320
        cap.set(cv.CAP_PROP_POS_FRAMES, r["frame"])
        ok, raw = cap.read()
        if not ok:
            raise OSError("Missing wrist frame")
        image[45:295, x + 10 : x + 310] = cv.convertScaleAbs(raw[195:445, 170:470], alpha=2)
        title(x + 12, 626, f"{r['t']:.3f} s")
    cap.release()

    def sample(sim, t):
        if sim.tick in ticks:
            x = ticks[sim.tick] * 320
            image[346:596, x + 10 : x + 310] = sim.render("wrist", 12)[195:445, 170:470, ::-1]

    result = replay("5", config=CONFIG, sample=sample)
    if not cv.imwrite(str(DEST / "release.png"), image):
        raise OSError("Could not save release sheet")
    return result


def main():
    DEST.mkdir(exist_ok=True, parents=True)
    data = read("5")
    measured = data[-1]
    video_result = release_sheet(data[0])
    obs = faces(data[1])
    baseline = simulate(data)
    np.testing.assert_allclose(baseline[-1, 7:10], video_result["end_mm"], atol=0.01)
    actual = np.column_stack(
        [np.interp(baseline[:, 0], measured[:, 0], q) for q in measured[:, 1:].T]
    )
    residual = actual[:, :5] - baseline[:, 1:6]
    np.savetxt(
        DEST / "trace.csv",
        np.column_stack((baseline, actual)),
        delimiter=",",
        fmt="%.5f",
        header="seconds,sim_pan,sim_lift,sim_elbow,sim_flex,sim_roll,sim_jaw,x_mm,y_mm,z_mm,yaw_deg,real_pan,real_lift,real_elbow,real_flex,real_roll,real_jaw",
        comments="",
    )
    results = {
        "baseline": video_result,
        "top_faces_xy_yaw": obs.tolist(),
        "snapshots": {},
        "tests": {},
    }
    for t in (12.5, 19, 23.5, 23.75, 23.8, 23.85, 24.5, 26):
        i = round(t * 240)
        q = baseline[i, 1:7]
        p = baseline[i, 7:10]
        local = np.linalg.inv(fk(q)) @ np.r_[p, 1]
        delta = (fk(q) - fk(actual[i])) @ local
        contributions = []
        for j in range(5):
            q2 = q.copy()
            q2[j] = actual[i, j]
            contributions.append(((fk(q) - fk(q2)) @ local)[:3].tolist())
        results["snapshots"][t] = {
            "cube": baseline[i, 7:].tolist(),
            "sim_minus_real": (q - actual[i]).tolist(),
            "carried_offset_mm": delta[:3].tolist(),
            "joint_offsets_mm": contributions,
        }

    def score(name, run):
        # Around jaw opening, evaluate whether intervention really reduced tracking error.
        error = run[:, 1:6] - actual[:, :5]
        pos = run[-1, 7:9]
        results["tests"][name] = {
            "xy": pos.tolist(),
            "yaw": float(run[-1, 10]),
            "diff_mm": float(np.linalg.norm(pos - obs[1, :2])),
            "tracking_deg": float(np.abs(error[round(23.3 * 240) : 24 * 240]).mean()),
        }
        print(
            name,
            np.round([*pos, run[-1, 10], *list(results["tests"][name].values())[2:]], 2),
            flush=True,
        )

    score("original", baseline)
    score("top_face_start", simulate(data, pose=obs[0]))
    for key, values in {
        "delay_s": [0.025, 0.065],
        "cube_density": [400, 700],
        "jaw_contact": [[1.2, 1.04, 0], [1.8, 1.56, 0]],
        "table_contact": [[0.27, 0.21, 0.02], [0.63, 0.49, 0.02]],
        "jaw_drive": [[3, 0.15, 0.38], [5, 0.15, 0.38]],
    }.items():
        for value in values:
            score(f"{key}={value}", simulate(data, cfg={**CONFIG, key: value}))
    for name, mask in zip(
        ["pan", "shoulder", "elbow", "wrist_flex", "roll", "all"],
        [*np.eye(5), np.ones(5)],
        strict=True,
    ):
        score("residual_" + name, simulate(data, correction=residual * mask))
    (DEST / "analysis.json").write_text(json.dumps(results, indent=2) + "\n")


if __name__ == "__main__":
    main()
