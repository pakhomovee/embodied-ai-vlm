"""Recover the December 17 initial pose without treating it as a completed scan."""

import argparse
import hashlib
import json
from pathlib import Path
from zipfile import ZipFile

import cv2
import numpy as np
from omegaconf import OmegaConf

from console.mt06_b import calibrate as c
from scripts.diagnostic_replay import OUT, PROFILE
from so101.config import compose_run
from so101.simulator.front import sensor_pixel
from so101.simulator.wrist import OPTICAL

DIGEST = "8bbc7905f94dc621903b448c19bc778b2ee8e4053e8af543609095ba5528feaa"


def load(path):
    if hashlib.sha256(path.read_bytes()).hexdigest() != DIGEST:
        raise ValueError("This recovery is for the original December 17 archive only")
    with ZipFile(path) as z:
        if z.testzip():
            raise ValueError("Corrupt archive")
        z.extractall(OUT)
    root = OUT / "calibration-20261217"
    first = root / "163927-top"
    folder = root / "164418-top-and-wrists"
    data, pose = c.load_pose(folder)
    assert c.load_pose(first)[0] == data
    quality = data["checker_fit"]
    visible = c.stationary_checker(c.read_rgb(folder / "front.png"), pose, quality)
    capture = json.loads((folder / "capture.json").read_text())
    assert capture["joint_order"] == list(c.JOINTS)
    state = capture["state"]
    sample = c.wrist_checker(
        c.read_rgb(folder / "right_wrist.png"),
        np.array(state["right_arm"]),
        "sort",
        "right",
        quality,
    )
    if sample is None:
        raise ValueError("Unresolved partial grid")
    return first, folder, data, pose, visible, state, sample


def demo_top(xyz, cam):
    import sapien

    R = (
        sapien.Pose(q=cam.front_orientation_wxyz).to_transformation_matrix()[:3, :3]
        @ OPTICAL
    )
    center = (
        np.array(
            [cam.front_from_near_m, 0.6 - cam.front_from_left_m, cam.front_height_m]
        )
        * 1000
    )
    points = (xyz - center) @ R
    k = np.array([[cam.fx_px, 0, cam.cx_px], [0, cam.fy_px, cam.cy_px], [0, 0, 1.0]])
    return np.array(
        [
            sensor_pixel(
                pt[:2] / pt[2], k, np.array(cam.distortion), cam.front_edge_radius_px
            )
            for pt in points
        ]
    )


def panel(im, observed, predicted, title):
    b = im.copy()
    for a, p in zip(observed, predicted, strict=True):
        u, v = [tuple(np.rint(q).astype(int)) for q in (a, p)]
        cv2.line(b, u, v, (0, 150, 255), 1, cv2.LINE_AA)
        cv2.circle(b, u, 6, (80, 245, 80), 2, cv2.LINE_AA)
        cv2.drawMarker(b, v, (255, 100, 30), cv2.MARKER_CROSS, 9, 2, cv2.LINE_AA)
    cv2.rectangle(b, (0, 0), (640, 33), (28, 22, 18), -1)
    cv2.putText(b, title, (10, 23), 0, 0.57, (250, 250, 250), 1, cv2.LINE_AA)
    return b


def check(path):
    first, folder, data, pose, visible, state, sample = load(path)
    q, xyz, obs = sample
    cfg = compose_run("sort_env", [f"setup={PROFILE}", "setup.front_view=sort_B"]).setup
    prior = OmegaConf.to_container(cfg.arm.ta.right, resolve=True)
    fixed = prior["joint_delta_deg"]
    model = c.solve_wrist("sort", "right", [sample], fixed)
    errors = []
    for i in range(len(xyz)):
        sub = (q, np.delete(xyz, i, 0), np.delete(obs, i, 0))
        candidate = c.solve_wrist("sort", "right", [sub], fixed)
        errors.append(c.wrist_residual(candidate, "right", sample)[i])
    wrist = cv2.imread(str(folder / "right_wrist.png"))
    board = c.checker_world(data["checker_fit"])
    points = np.c_[board, np.zeros(len(board))]
    top = cv2.imread(str(first / "front.png"))
    after = c.project(points, pose)
    measured = cv2.cornerSubPix(
        cv2.cvtColor(top, cv2.COLOR_BGR2GRAY),
        after.astype("float32"),
        (3, 3),
        (-1, -1),
        (3, 30, 0.01),
    )
    stats = {"stationary_visible": visible, "right_count": len(obs)}
    tiles = []
    for name, im, observed, before, new in [
        ("Top", top, measured, demo_top(points, cfg.cameras), after),
        (
            "Right wrist",
            wrist,
            obs,
            obs + c.wrist_residual(prior, "right", sample),
            obs + errors,
        ),
    ]:
        row = []
        for label, pred in [
            ("Demo prior", before),
            ("Board fit" if name == "Top" else "Leave one corner out", new),
        ]:
            distance = np.linalg.norm(pred - observed, axis=1)
            stats[name + " " + label] = np.percentile(distance, [50, 95]).tolist()
            row.append(
                panel(
                    im,
                    observed,
                    pred,
                    f"{name}   /   {label}   /   {np.median(distance):.1f} px median",
                )
            )
        tiles.append(np.hstack(row))
    stats["right_full_fit"] = np.percentile(
        np.linalg.norm(c.wrist_residual(model, "right", sample), axis=1), [50, 95]
    ).tolist()
    cv2.imwrite(str(OUT / "checker.png"), np.vstack(tiles))
    result = {
        "source_sha256": DIGEST,
        "diagnostic_only": True,
        "top": data["setup"]["cameras"],
        "checker": {k: v for k, v in data["checker_fit"].items() if k != "reference"},
        "state_degrees_and_jaw_percent": state,
        "correspondences_mm_px": np.c_[xyz, obs].tolist(),
        "lens": data["lens"],
        "right": model,
        "metrics": stats,
    }
    (OUT / "checker.json").write_text(json.dumps(result, indent=2))
    print(stats)
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("archive", type=Path)
    check(parser.parse_args().archive)
