"""Offline front camera comparison. Run from the repository root with PYTHONPATH=src:.
The optional --render branch creates a fresh setup=ta scene. No live camera sources.
"""

import argparse
import base64
import json
import subprocess

import cv2 as cv
import numpy as np

from scripts import audit_sim_vs_real as audit
from so101.actuator.ta import demo_degrees
from so101.config import compose_run
from so101.simulator.front import calibrated_rays
from so101.simulator.setup import station_from
from so101.simulator.wrist import OPTICAL

ROOT = audit.ROOT
OUT = ROOT / "runs/console-v2/ta-front-review"
PACKAGE = (
    ROOT
    / "guidance/track1_robot_console/data/eai/lift/videos/observation.images.front/chunk-000/file-000.mp4"
)
DEMOS = [("lift", 0), ("lift", 8), ("stack", 13), ("sort", 43), ("sort", 68)]
SETUP = compose_run("lift_env", ["setup=ta"]).setup
STATION = station_from(SETUP)
C = STATION.cameras
K = np.array([[C.fx_px, 0, C.cx_px], [0, C.fy_px, C.cy_px], [0, 0, 1.0]])
D = np.array(C.distortion)
L = STATION.layout
X = L.near_boundary_m + L.tape_width_m / 2
POINTS = np.array(
    [
        [x, y, 0.0]
        for x in (X, X + L.clear_depth_m + L.tape_width_m)
        for y in L.rail_centers[1:3]
    ]
)
STRIDE = 15


def capture(path):
    if not path.is_file():
        raise FileNotFoundError(path)
    cap = cv.VideoCapture(str(path))
    if not cap.isOpened() or (cap.get(3), cap.get(4), cap.get(5)) != (640, 480, 30):
        raise ValueError(f"Unexpected size or rate for {path}")
    return cap


def sample(task, episodes):
    # A full-file sequential pass avoids timestamp drift and approximate keyframe seeks.
    files = audit.filenames("real", task, "front", episodes)
    sig = json.dumps(
        [
            [
                (str(f), f.stat().st_size, f.stat().st_mtime_ns)
                for f in [*files, PACKAGE]
            ],
            STRIDE,
            2,
        ]
    )
    path = OUT / f"{task}-landmarks.npz"
    if path.exists():
        with np.load(path) as a:
            if str(a["sig"]) == sig:
                return a["episode"], a["time"], a["points"], a["checks"], a["delta"]
    index_by_base = {base: i for i, base in enumerate(episodes["dataset_from_index"])}
    episode, time, marks, checks, delta = [], [], [], [], []
    for file, batch in files.items():
        cap = capture(file)
        try:
            for start, n, base in sorted(batch):
                i = index_by_base[base]
                assert cap.get(1) == start
                compare = task == "lift" and i == 0
                if compare:
                    package = capture(PACKAGE)
                for t in range(n):
                    if not cap.grab():
                        raise OSError((file, i, t))
                    if t % STRIDE and not compare:
                        continue
                    ok, frame = cap.retrieve()
                    if not ok:
                        raise OSError((file, i, t))
                    if compare:
                        ok, bundled = package.read()
                        assert ok
                        delta.append(cv.absdiff(bundled, frame).mean())
                        frame = bundled
                    if t % STRIDE == 0:
                        episode.append(i)
                        time.append(t)
                        m = audit.tape(frame)
                        marks.append(m if m else np.full((4, 2), np.nan))
                        checks.append(independent(frame))
                if compare:
                    assert not package.grab()
                    package.release()
            assert not cap.grab()
        finally:
            cap.release()
    np.savez_compressed(
        path,
        sig=sig,
        episode=episode,
        time=time,
        points=marks,
        checks=checks,
        delta=delta,
    )
    return tuple(map(np.asarray, (episode, time, marks, checks, delta)))


def independent(frame):
    """Outer rail X at y=220, then near/far crossbar Y at x=320, independently of fit."""
    gray = cv.cvtColor(frame, cv.COLOR_BGR2GRAY)

    def outer(scan, right):
        # The additional outside divider is farther from the middle than the rail.
        candidates = []
        for row in scan:
            edges = np.flatnonzero(np.diff(np.r_[False, row < 90, False].astype(int)))
            pairs = [
                (a + b - 1) / 2
                for a, b in edges.reshape(-1, 2)
                if 8 <= b - a <= 18 and a > 0 and b < len(row)
            ]
            if pairs:
                candidates.append(min(pairs) if right else max(pairs))
        return float(np.median(candidates)) if len(candidates) >= 12 else np.nan

    return [
        outer(gray[208:233, :72], False),
        568 + outer(gray[208:233, 568:], True),
        audit.band_center(gray.T[308:333], 45, 163),
        audit.band_center(np.where(gray.T[308:333] < 160, 0, 255), 320, 399),
    ]


def nominal():
    from so101.data.supervision import rotation

    return np.c_[
        rotation(C.front_orientation_wxyz) @ OPTICAL,
        [
            C.front_from_near_m,
            L.working_width_m - C.front_from_left_m,
            C.front_height_m,
        ],
    ]


def fit(points):
    """Solve only effective pose. Hold table dimensions and the supplied optics fixed."""
    p = nominal()
    rv = cv.Rodrigues(p[:, :3].T)[0]
    tv = -p[:, :3].T @ p[:, 3]
    ok, r, t = cv.solvePnP(
        POINTS, np.asarray(points, float), K, D, rv, tv, True, cv.SOLVEPNP_ITERATIVE
    )
    assert ok
    rot = cv.Rodrigues(r)[0].T
    return np.c_[rot, -rot @ t]


def project(pose, xyz):
    rotation = pose[:, :3].T
    return cv.projectPoints(
        np.asarray(xyz, float), cv.Rodrigues(rotation)[0], -rotation @ pose[:, 3], K, D
    )[0].reshape(-1, 2)


def frames(task, episodes, i, all_frames=False):
    base = episodes["dataset_from_index"][i]
    file, k = next(
        (f, k)
        for f, batch in audit.filenames("real", task, "front", episodes).items()
        for k, _, b in batch
        if b == base
    )
    if (task, i) == ("lift", 0):
        file, k = PACKAGE, 0
    cap = capture(file)
    n = episodes["length"][i]
    times = np.rint(np.linspace(0, n - 1, 8)).astype(int)
    try:
        cap.set(1, k)
        for t in range(n):
            if not cap.grab():
                raise OSError((file, t))
            if all_frames or t in times:
                ok, im = cap.retrieve()
                assert ok and cap.get(1) == k + t + 1
                yield t, im
    finally:
        cap.release()


def group(task, i):
    return task if task != "sort" else "sort_A" if i < 49 else "sort_B"


def rms(points, ref):
    return np.sqrt(np.mean(np.sum((points - ref) ** 2, axis=-1), axis=-1))


def band(a):
    return audit.rounded(np.percentile(a, [5, 50, 95], axis=0))


def analyze():
    sets = {}
    report = {
        "native_wh": [640, 480],
        "stride": STRIDE,
        "nominal": audit.rounded(nominal()),
        "groups": {},
    }
    poses = {}
    for task in audit.TASKS:
        sets[task] = _data, meta = audit.rows("real", task)
        i, t, m, checks, delta = sample(task, meta)
        if task == "lift":
            report["package"] = {
                "frames": len(delta),
                "mean_abs_difference_8bit_p05_p50_p95": band(delta),
            }
            assert len(delta) == 191 and delta.max() < 2
        if task == "sort":
            use = (t == 0) & np.isfinite(m).all((1, 2))
            boundary = int(i[use][1:][np.argmax(abs(np.diff(m[use, :, 0].mean(1))))])
            report["sort_break"] = boundary
            assert boundary == 49
        for label in dict.fromkeys(group(task, j) for j in i):
            sel = np.array([group(task, j) == label for j in i])
            first = sel & (t == 0)
            valid = np.isfinite(m).all((1, 2))
            hold = sel & (
                (i % 5 == 3) | (task == "stack") | ((task == "lift") & (i == 0))
            )
            train = first & valid & ~hold
            ref = hold & valid & (t == 0)
            if task != "stack":
                poses[label] = fit(np.median(m[train], axis=0))
            else:
                poses[label] = poses["lift"]
            p = poses[label]
            points = project(p, POINTS)
            errors = rms(m, points)
            # Other frames can lose a band behind an arm. Include every detection in the distribution.
            later = hold & valid & (t > 0)
            # A median of independent scans across only held-out reset frames.
            indices = [1 if label == "sort_A" else 0, 2, 3]
            independent_marks = checks[hold & (t == 0)][:, indices]
            stat = {
                "episodes": int(first.sum()),
                "fit_episodes": int(train.sum()),
                "usable_starts": int((first & valid).sum()),
                "test_starts": int(ref.sum()),
                "sampled_after_reset": int((hold & (t > 0)).sum()),
                "detected_after_reset": int(later.sum()),
                "observed_inner_px": audit.rounded(np.median(m[ref], axis=0)),
                "independent_edge": ("right" if label == "sort_A" else "left"),
                "outer_near_far_px": audit.rounded(
                    np.nanmedian(independent_marks, axis=0)
                ),
                "independent_counts": np.isfinite(independent_marks).sum(0).tolist(),
                "predicted_current_p50_rms_px": round(
                    float(np.median(rms(m[ref], project(nominal(), POINTS)))), 3
                ),
                "lift_fit_p50_rms_px": round(
                    float(np.median(rms(m[ref], project(poses["lift"], POINTS)))), 3
                ),
                "fit_reset_rms_px": band(errors[ref]),
                "fit_later_rms_px": band(errors[later]),
                "current_later_rms_px": band(rms(m[later], project(nominal(), POINTS))),
                "effective_cv_to_world_m": audit.rounded(p),
                "tilt_deg": round(float(np.rad2deg(np.arccos(-p[2, 2]))), 3),
            }
            report["groups"][label] = stat
            print(label, stat, flush=True)
    return report, sets, poses


def lens_check(world):
    """Compare the rasterizer's inverse sampling map to the supplied forward lens model."""
    p = world.front.get_intrinsic_matrix()
    xy = (world.front_map - p[:2, 2]) / np.diag(p)[:2]
    h, w = xy.shape[:2]
    predicted = cv.projectPoints(
        np.column_stack([xy.reshape(-1, 2), np.ones(h * w)]),
        np.zeros(3),
        np.zeros(3),
        K,
        D,
    )[0].reshape(h, w, 2)
    ys, xs = np.indices((h, w))
    err = np.linalg.norm(predicted - np.dstack([xs, ys]), axis=2)
    return {
        key: {
            "p05_p50_p95_px": band(v.ravel()),
            "above_5px_pct": round(100 * float((v > 5).mean()), 2),
        }
        for key, v in [
            ("all", err),
            ("central_half", err[120:360, 160:480]),
            (
                "outer_40_columns",
                err[:, (np.arange(w) < 40) | (np.arange(w) >= w - 40)],
            ),
        ]
    }


def cube(im, role):
    """Centroid and color of the largest appropriately colored region, including its printed face."""
    b, g, r = cv.split(im.astype(np.int16))
    mask = (
        (r > 65) & (r - np.maximum(g, b) > 40)
        if role == "red"
        else (g > 55) & (g - np.maximum(r, b) > 24)
    )
    cs = cv.findContours(
        mask.astype(np.uint8), cv.RETR_EXTERNAL, cv.CHAIN_APPROX_SIMPLE
    )[0]
    if not cs:
        return None
    contour = max(cs, key=cv.contourArea)
    rect = cv.minAreaRect(contour)
    m = cv.moments(contour)
    if not 350 < m["m00"] < 5500:
        return None
    cm = np.array([m["m10"], m["m01"]]) / m["m00"]
    component = cv.drawContours(np.zeros_like(mask, np.uint8), [contour], 0, 1, -1)
    chroma = np.median(
        cv.cvtColor(im, cv.COLOR_BGR2HSV)[:, :, 1][mask & component.astype(bool)]
    )
    return {
        "xy": audit.rounded(cm),
        "silhouette_area_px2": m["m00"],
        "saturation_255": float(chroma),
        "image_yaw_deg": float(rect[2]),
    }


def backproject(p, uv, height):
    # A cube silhouette centroid has an unknown depth. Use the center plane for illustration.
    xy = calibrated_rays(uv, K, D)
    ray = np.c_[xy, np.ones(len(xy))] @ p[:, :3].T
    return p[:, 3] + ray * ((height - p[2, 3]) / ray[:, 2:3])


# Manually observed centers of visible black wrist boards in native front frames.
# No board coordinates are used to estimate the camera pose.
BOARD = {
    ("lift", 0, 109, "right"): [36, 177],
    ("lift", 0, 136, "right"): [54, 180],
    ("lift", 8, 91, "right"): [65, 221],
    ("lift", 8, 114, "right"): [33, 201],
    ("stack", 13, 56, "right"): [127, 97],
    ("stack", 13, 84, "right"): [187, 147],
    ("sort", 43, 79, "right"): [327, 290],
    ("sort", 43, 118, "right"): [25, 178],
    ("sort", 68, 106, "right"): [323, 152],
    ("sort", 68, 212, "right"): [58, 113],
    ("sort", 68, 212, "left"): [365, 334],
}


def board_check(env, pose, key):
    """Contrast the auxiliary square behind camera_link with the approximate STL seat."""
    _task, _i, _t, side = key
    links = {
        l.name: l.entity.pose.to_transformation_matrix()[:3]
        for l in env.drives[side].arm.links
    }
    # Approximate center of the mirrored 35 mm carrier at local Y = 54 to 89.6 mm.
    seat = links["gripper_link"] @ np.array([0.0025, 0.072, 0.006, 1.0])
    board = links["camera_link"] @ np.array([C.rig.board_x_m, 0, 0, 1.0])
    actual = np.array(BOARD[key])
    record = {"key": list(key), "real_px": actual.tolist()}
    for name, p in (("current", nominal()), ("candidate", pose)):
        for part, xyz in (("seat", seat), ("aux_board", board)):
            xy = project(p, [xyz])[0]
            record[name + "_" + part + "_px"] = audit.rounded(xy)
            record[name + "_" + part + "_error"] = round(
                float(np.linalg.norm(xy - actual)), 2
            )
    return record


def set_angles(env, raw):
    angles = demo_degrees(raw, env.station.arm).reshape(-1, 6)
    for drive, state in zip(env.drives.values(), angles, strict=True):
        q = drive.arm.qpos.copy()
        q[drive.indices[:5]] = np.deg2rad(state[:5])
        lo, hi = drive.gripper_min, drive.gripper_max
        q[drive.indices[5]] = (
            lo + (hi - lo) * np.clip(state[5], *drive.limits[-1]) / 100
        )
        drive.arm.set_qpos(q)
        np.testing.assert_allclose(drive.read()[:5], state[:5], atol=1e-4)


def render_front(world, pose):
    import sapien

    tr = np.eye(4)
    tr[:3, :3] = pose[:, :3] @ OPTICAL.T
    tr[:3, 3] = pose[:, 3]
    world.front.entity.pose = sapien.Pose(tr)
    world.scene.update_render()
    world.front.take_picture()
    rgb = (world.front.get_picture("Color")[:, :, :3].clip(0, 1) * 255).astype(np.uint8)
    return cv.remap(
        rgb[:, :, ::-1],
        world.front_map,
        None,
        cv.INTER_LINEAR,
        borderMode=cv.BORDER_REPLICATE,
    )


def placement(env, im, pose):
    import sapien

    for role, block in env.cubes.items():
        mark = cube(im, role)
        if not mark:
            raise ValueError(f"{role} missing from reference")
        xyz = backproject(pose, mark["xy"], 0.015)[0]
        yaw = np.deg2rad(-mark["image_yaw_deg"])
        block.body.entity.pose = sapien.Pose(
            [*xyz[:2], 0], [np.cos(yaw / 2), 0, 0, np.sin(yaw / 2)]
        )


def compare_tape(env, label, pose, group_stats):
    """Real renderer, same detector on simulated and recorded pixels. Clear cubes for tape."""
    result = {}
    for name, p in (("current", nominal()), ("candidate", pose)):
        image = render_front(env.world, p)
        points = audit.tape(image)
        assert points is not None
        check = np.asarray(independent(image))[[1 if label == "sort_A" else 0, 2, 3]]
        delta = check - np.array(group_stats["outer_near_far_px"])
        diff = np.array(points) - group_stats["observed_inner_px"]
        result[name] = {
            "inner_px": points,
            "rms_px": round(
                float(rms(points, np.array(group_stats["observed_inner_px"]))), 3
            ),
            "mean_xy_error_px": audit.rounded(diff.mean(0)),
            "independent_delta_px": [
                round(float(x), 2) if np.isfinite(x) else None for x in delta
            ],
        }
    return result


def appearance(im):
    gray = cv.cvtColor(im, cv.COLOR_BGR2GRAY)
    return {
        "upper_patch": float(np.median(gray[160:195, 330:410])),
        "lower_patch": float(np.median(gray[225:260, 330:410])),
        "laplacian_192x144": round(float(audit.measurements(im)[4]), 2),
    }


def render(report, sets, poses):
    from scripts.ta_sim_physics import ENVS

    report["demos"] = {}
    report["board_checks"] = []
    for task, i in DEMOS:
        data, meta = sets[task]
        base = meta["dataset_from_index"][i]
        n = meta["length"][i]
        label = group(task, i)
        pose = poses[label]
        name = f"{task}-{i}"
        print("Rendering", name, flush=True)
        env = ENVS[task](compose_run(task + "_env", ["setup=ta"]))
        env.capture_images = False
        folder = OUT / name
        folder.mkdir(exist_ok=True)
        try:
            env.reset(seed=9000000)
            if task == "lift" and i == 0:
                report["lens"] = lens_check(env.world)
            times = np.rint(np.linspace(0, n - 1, 8)).astype(int)
            example = report["demos"][name] = {
                "times": times.tolist(),
                "group": label,
                "cubes": {},
            }
            for t, im in frames(task, meta, i, all_frames=name == "lift-0"):
                set_angles(env, data["q"][base + t])
                if t == 0:
                    placement(env, im, pose)
                for side in env.arms:
                    key = (task, i, t, side)
                    if key in BOARD:
                        report["board_checks"].append(board_check(env, pose, key))
                triplet = {
                    "real": im,
                    "current": render_front(env.world, nominal()),
                    "candidate": render_front(env.world, pose),
                }
                if t in times:
                    for col, image in triplet.items():
                        assert cv.imwrite(
                            str(folder / f"{t:03}-{col}.jpg"),
                            image,
                            [cv.IMWRITE_JPEG_QUALITY, 94],
                        )
                if t == 0:
                    example["appearance"] = {
                        k: appearance(im) for k, im in triplet.items()
                    }
                    for role in env.cubes:
                        marks = {k: cube(v, role) for k, v in triplet.items()}
                        center = marks["real"]["xy"]
                        offset = backproject(nominal(), center, 0.015) - backproject(
                            pose, center, 0.015
                        )
                        marks["current_minus_fit_xy_mm"] = audit.rounded(
                            1000 * offset[0, :2]
                        )
                        example["cubes"][role] = marks
                    for block in env.cubes.values():
                        block.body.entity.pose = type(block.body.entity.pose)(
                            [2, 2, -1]
                        )
                    report["groups"][label]["raster"] = compare_tape(
                        env, label, pose, report["groups"][label]
                    )
                if name == "lift-0":
                    if t == 0:
                        triplet.update(
                            current=render_front(env.world, nominal()),
                            candidate=render_front(env.world, pose),
                        )
                    if not cv.imwrite(
                        str(folder / f"motion-{t:03}.jpg"),
                        np.hstack(list(triplet.values())),
                        [cv.IMWRITE_JPEG_QUALITY, 94],
                    ):
                        raise OSError(folder)
        finally:
            env.close()


def video():
    """Assemble a silent 30 Hz strip with labels outside the sensor images."""
    header = np.full((88, 1920, 3), (44, 35, 23), np.uint8)
    for i, (tag, title) in enumerate(
        [
            ("01", "TA recording"),
            ("02", "Current simulation"),
            ("03", "Trial camera pose"),
        ]
    ):
        x = i * 640 + 20
        cv.putText(
            header,
            tag,
            (x, 55),
            cv.FONT_HERSHEY_DUPLEX,
            0.72,
            (137, 207, 147),
            1,
            cv.LINE_AA,
        )
        cv.putText(
            header,
            title,
            (x + 55, 56),
            cv.FONT_HERSHEY_DUPLEX,
            1.05,
            (250, 250, 247),
            2,
            cv.LINE_AA,
        )
    footer = np.full((68, 1920, 3), (238, 245, 245), np.uint8)
    cv.putText(
        footer,
        "LIFT    /    30 FPS    /    Both simulations replay the recorded joints. Cubes are omitted to isolate arm motion.",
        (22, 43),
        cv.FONT_HERSHEY_DUPLEX,
        0.84,
        (44, 35, 23),
        1,
        cv.LINE_AA,
    )
    assert cv.imwrite(str(OUT / "titles.png"), header)
    assert cv.imwrite(str(OUT / "footer.png"), footer)
    subprocess.run(
        [
            "ffmpeg",
            "-v",
            "error",
            "-y",
            "-framerate",
            "30",
            "-i",
            str(OUT / "lift-0/motion-%03d.jpg"),
            "-i",
            str(OUT / "titles.png"),
            "-i",
            str(OUT / "footer.png"),
            "-filter_complex",
            "[0:v]pad=1920:636:0:88[bg];[bg][1:v]overlay=0:0[h];[h][2:v]overlay=0:568",
            "-frames:v",
            "191",
            "-an",
            "-c:v",
            "libx264",
            "-crf",
            "17",
            "-pix_fmt",
            "yuv420p",
            "-movflags",
            "+faststart",
            str(OUT / "lift-front.mp4"),
        ],
        check=True,
    )


def gallery(report):
    template = (ROOT / "scripts/ta_front_view.html").read_text()
    demos = {}
    for name, entry in report["demos"].items():
        images = [
            [
                base64.b64encode(
                    (OUT / name / f"{t:03}-{view}.jpg").read_bytes()
                ).decode()
                for view in ("real", "current", "candidate")
            ]
            for t in entry["times"]
        ]
        demos[name] = {**entry, "images": images}
    data = json.dumps({"groups": report["groups"], "demos": demos}, allow_nan=False)
    (OUT / "front-comparison.html").write_text(
        template.replace("DATA_PLACEHOLDER", data)
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--render", action="store_true", help="Render recorded joint states with SAPIEN"
    )
    OUT.mkdir(exist_ok=True, parents=True)
    args = parser.parse_args()
    report, sets, poses = analyze()
    if args.render:
        render(report, sets, poses)
        video()
        gallery(report)
    (OUT / ("results.json" if args.render else "pose.json")).write_text(
        json.dumps(report, indent=2, allow_nan=False) + "\n"
    )


if __name__ == "__main__":
    main()
