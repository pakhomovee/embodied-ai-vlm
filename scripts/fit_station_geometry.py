"""December station fit separate from demos. Hold out entire posture groups."""

import json

import cv2
import numpy as np

from scripts.fit_diagnostic import solve
from scripts.geometry_fit import OUT, boards, c, model
from scripts.geometry_samples import ROOT
from scripts.recover_checker import panel
from scripts.ta_session_audit import fit_lens

# Approximate outer corners traced on the original overhead frames.
CORNERS = np.array(
    [
        [[146, 139], [170, 90], [237, 111], [215, 160]],
        [[146, 139], [170, 90], [237, 111], [215, 160]],
        [[143, 152], [170, 97], [233, 118], [211, 174]],
        [[122, 144], [149, 89], [218, 113], [193, 166]],
        [[122, 144], [149, 89], [218, 113], [193, 166]],
    ]
) / 2.5 + [100, 55]
GROUPS = ((0, 1), (2,), (3, 4))


def fit():
    records = ROOT / "experiments/records/camera-diagnostic"
    session = json.loads((records / "session.json").read_text())
    obs = session["wrist"]["by_capture"]
    samples = []
    for r in obs.values():
        a = np.array(r["world_mm_image_px"])
        samples.append(
            (np.array(r["measured_degrees_pct"]), a[:, :3], a[:, 3:].astype("float32"))
        )
    # Use registered world coordinates for the sheet, and align measured
    # overhead corners to the same tape reference.
    import csv
    import hashlib
    from pathlib import Path
    from zipfile import ZipFile

    from scripts.ta_session_audit import DIGEST, image, tape_registration

    path = Path.home() / "Downloads/ta-session-20261217.zip"
    if hashlib.sha256(path.read_bytes()).hexdigest() != DIGEST:
        raise ValueError("Wrong archive")
    wrist_images = []
    measured = []
    with ZipFile(path) as z:
        folders = {
            r["local_time"][11:19]: r["folder"]
            for r in csv.DictReader(z.read("captures.csv").decode().splitlines())
        }
        ref = folders["16:39:58"]
        info = json.loads(z.read(ref + "/calibration.json"))
        pose = np.r_[
            info["camera_center_mm"],
            cv2.Rodrigues(np.array(info["world_to_cv_rotation"]).T @ c.CV_FROM_SIM)[
                0
            ].ravel(),
        ]
        for i, k in enumerate(obs):
            folder = folders[k]
            _, warp = tape_registration(
                image(z, ref, "front"), image(z, folder, "front")
            )
            measured.append(
                cv2.transform(CORNERS[i : i + 1], cv2.invertAffineTransform(warp))[0]
            )
            wrist_images.append(image(z, folder, "right_wrist"))

    base = model("sort", "right")

    def setting(x, lens):
        m = {**base, "wrist_focal_px": lens["focal_px"], "k1": lens["k1"]}
        for key, d in zip(
            [
                "joint_delta_deg",
                "root_delta_world_mm",
                "wrist_delta_gripper_mm",
                "wrist_delta_optical_rotvec_deg",
            ],
            [x[:5], x[5:8], x[8:11], x[11:14]],
            strict=True,
        ):
            m[key] = (base[key] + d).tolist()
        return m

    def residual(i, m):
        q, xyz, uv = samples[i]
        p, R = c.wrist_pose(q, "right", m)
        rays = (xyz - p) @ R
        xy = rays[:, :2] / rays[:, 2:]
        pred = xy * m["wrist_focal_px"] * (
            1 + m.get("k1", 0) * np.sum(xy**2, axis=1, keepdims=True)
        ) + [320, 240]
        board = c.project(boards(q[None], "right", m)[0], pose)
        return pred - uv, board - measured[i]

    def train(indices):
        lens = fit_lens([samples[i] for i in indices])

        def objective(x):
            m = setting(x, lens)
            errors = []
            for i in indices:
                w, b = residual(i, m)
                errors.extend([w.ravel() / 20, b.ravel() / 4])
            return np.concatenate(errors)

        return setting(
            np.array(solve(objective, [2, 2, 2, 2, 2, 4, 4, 2, 2, 2, 3, 2, 2, 2], 1)),
            lens,
        )

    final = train(range(len(samples)))
    result = {"candidate": final, "captures": {}}
    tiles = []
    for group in GROUPS:
        held = train([j for j in range(len(samples)) if j not in group])
        for i in group:
            key = list(obs)[i]
            scores = {}
            tiles_row = []
            for label, m in [
                ("Original demo", base),
                ("Held out", held),
                ("All poses", final),
            ]:
                w, b = residual(i, m)
                score = np.median(np.linalg.norm(w, axis=1))
                scores[label] = [float(score), float(np.linalg.norm(b.mean(0)))]
                tiles_row.append(
                    panel(
                        wrist_images[i],
                        samples[i][2],
                        samples[i][2] + w,
                        f"{key}    {label}   {score:.1f} px",
                    )
                )
            scores["prior_rigid"] = obs[key]["rigid_held_median_px"]
            tiles.append(np.hstack(tiles_row))
            result["captures"][key] = scores
    cv2.imwrite(str(OUT / "station.jpg"), np.vstack(tiles))
    (OUT / "station.json").write_text(json.dumps(result, indent=2))
    print(result["captures"])


if __name__ == "__main__":
    fit()
