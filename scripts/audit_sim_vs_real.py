"""Offline-only comparison of local TA recordings, archived sim and saved home logs.

Run from the root with PYTHONPATH=src:. scripts/h0/.venv/bin/python -m scripts.audit_sim_vs_real.
The real and sim directories are the original LeRobot v3 collections, not BC replays.
No camera or robot device is opened. Per-video caches contain measurements only.
"""

import json
from pathlib import Path

import cv2 as cv
import duckdb
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "runs/console-v2/sim-real-audit"
DATA = ROOT / "dataset/lerobot-v3"
TASKS = ("lift", "stack", "sort")
SOURCES = ("real", "sim")
STRIDE = 5
cv.setNumThreads(1)


def read_table(path):
    return duckdb.read_parquet(str(path / "*/*.parquet"))


def rows(domain, task):
    path = DATA / domain / task
    m = json.loads((path / "meta/info.json").read_text())
    assert m["fps"] == 30
    df = read_table(path / "data").order("episode_index,frame_index").fetchnumpy()
    episodes = read_table(path / "meta/episodes").order("episode_index").fetchnumpy()
    n = len(df["timestamp"])
    assert n == m["total_frames"] == sum(episodes["length"])
    assert len(episodes["length"]) == m["total_episodes"]
    starts = np.flatnonzero(df["frame_index"] == 0)
    assert np.array_equal(starts, episodes["dataset_from_index"])
    assert np.array_equal(episodes["episode_index"], np.arange(len(starts)))
    assert np.array_equal(df["frame_index"], np.arange(n) - starts[df["episode_index"]])
    assert np.array_equal(df["index"], np.arange(n))
    df["q"] = np.stack(df["observation.state"]).astype(float)
    df["a"] = np.stack(df["action"]).astype(float)
    assert df["a"].shape == df["q"].shape == (n, 12 if task == "sort" else 6)
    assert np.isfinite(df["q"]).all() and np.isfinite(df["a"]).all()
    return df, episodes


def filenames(domain, task, role, eps):
    key = "observation.images." + role
    keys = "videos/" + key + "/"
    groups = {}
    for i, size in enumerate(eps["length"]):
        path = (
            DATA
            / domain
            / task
            / "videos"
            / key
            / f"chunk-{eps[keys + 'chunk_index'][i]:03d}"
            / f"file-{eps[keys + 'file_index'][i]:03d}.mp4"
        )
        offset = round(30 * eps[keys + "from_timestamp"][i])
        assert round(30 * eps[keys + "to_timestamp"][i]) - offset == size
        groups.setdefault(path, []).append(
            (offset, int(size), int(eps["dataset_from_index"][i]))
        )
    return groups


def measurements(frame):
    # Color prevalence is a coarse marker, not a segmentation or grasp label.
    im = cv.resize(frame, (192, 144), interpolation=cv.INTER_AREA)
    gray = cv.cvtColor(im, cv.COLOR_BGR2GRAY)
    b, g, r = cv.split(im.astype(np.int16))
    red = (r > 65) & ((r - np.maximum(g, b)) > 40)
    green = (g > 55) & ((g - np.maximum(r, b)) > 24)
    return (
        gray.mean(),
        gray.std(),
        np.mean(gray < 20) * 100,
        np.mean(gray > 245) * 100,
        cv.Laplacian(gray, cv.CV_32F).var(),
        red.mean() * 100,
        green.mean() * 100,
    )


def scan(domain, task, role, eps):
    """Sample each episode from its own frame zero. No assumptions about file order."""
    output = OUT / f"{domain}-{task}-{role}.npz"
    groups = filenames(domain, task, role, eps)
    sig = [
        (str(f.relative_to(DATA)), f.stat().st_size, f.stat().st_mtime_ns)
        for f in groups
    ]
    stamp = json.dumps([sig, STRIDE, "1"])
    if output.exists():
        with np.load(output) as data:
            if str(data["stamp"]) == stamp:
                return data["index"], data["metrics"]
    ids, values = [], []
    for path, segments in groups.items():
        assert path.is_file()
        cap = cv.VideoCapture(str(path))
        assert cap.isOpened() and abs(cap.get(cv.CAP_PROP_FPS) - 30) < 0.01, path
        assert (cap.get(3), cap.get(4)) == (640, 480), path
        pos = 0
        try:
            for start, size, base in sorted(segments):
                assert start == pos, (path, pos, start)
                for i in range(size):
                    if not cap.grab():
                        raise OSError((path, pos))
                    if i % STRIDE == 0:
                        ok, im = cap.retrieve()
                        if not ok:
                            raise OSError((path, pos))
                        ids.append(base + i)
                        values.append(measurements(im))
                    pos += 1
            assert not cap.grab(), path
        finally:
            cap.release()
    ids, values = np.array(ids), np.asarray(values)
    assert (
        len(np.unique(ids)) == len(ids) == sum((eps["length"] + STRIDE - 1) // STRIDE)
    )
    assert np.all(np.diff(ids) > 0)
    np.savez_compressed(output, index=ids, metrics=values, stamp=stamp)
    return ids, values


def roles(task):
    return (
        ("front", "left_wrist", "right_wrist") if task == "sort" else ("front", "wrist")
    )


def band_center(lines, low, high):
    # Find a tape band in parallel scan lines. Reject clipped and occluded runs.
    m = (lines[:, low:high] < 100).astype(np.int16)
    _, dx = np.where(np.diff(np.pad(m, ((0, 0), (1, 1))), axis=1))
    start, end = dx[::2], dx[1::2]
    width = end - start
    keep = (start > 0) & (end < high - low) & (width >= 13) & (width <= 35)
    centers = (start[keep] + end[keep] - 1) / 2 + low
    selected = (
        centers[np.abs(centers - np.median(centers)) <= 6] if len(centers) else []
    )
    return float(np.median(selected)) if len(selected) >= 16 else np.nan


def tape(frame):
    gray = cv.cvtColor(frame, cv.COLOR_BGR2GRAY)
    points = []
    for near in (True, False):
        for right in (True, False):
            a, b = (142, 278) if right else (381, 525)
            c, d = (42, 166) if near else (296, 420)
            x = band_center(gray[158:286], a, b)
            if np.isfinite(x):
                for _ in range(2):
                    y = band_center(gray.T[int(x) - 46 : int(x) + 47], c, d)
                    if not np.isfinite(y):
                        break
                    x = band_center(gray[max(0, int(y) - 52) : int(y) + 53], a, b)
                    if not np.isfinite(x):
                        break
                if np.isfinite(x + y):
                    points.append([x, y])
    return points if len(points) == 4 else None


def front_landmarks(domain, task, eps):
    marks = []
    for path, batch in filenames(domain, task, "front", eps).items():
        cap = cv.VideoCapture(str(path))
        try:
            for start, _, base in sorted(batch):
                if start:
                    cap.set(cv.CAP_PROP_POS_FRAMES, start)
                ok, image = cap.read()
                if not ok or abs(cap.get(cv.CAP_PROP_POS_FRAMES) - start - 1) > 0.5:
                    raise OSError((path, start))
                marks.append((base, tape(image)))
        finally:
            cap.release()
    assert [i for i, _ in marks] == eps["dataset_from_index"].tolist()
    return [xy for _, xy in marks]


def rounded(v):
    return np.round(np.asarray(v, dtype=float), 5).tolist()


def quantile(v, p=(5, 50, 95)):
    return rounded(np.percentile(v, p, axis=0))


def infer_ticks(v, training):
    """Fit an integer-span quantizer on early episodes. Verify *every* float32 value."""
    spans = []
    for j in range(6):
        base, size = (-100, 200) if j < 5 else (0, 100)
        u = np.unique(v[training, j])
        u = u[np.linspace(0, len(u) - 1, min(len(u), 128)).astype(int)]
        s = np.arange(1, 4096)
        k = (u[:, None] - base) / size * s
        # Exact reconstruction after float32 serialization. The smallest matching span
        # avoids crediting multiples of the same lattice as distinct resolutions.
        ok = np.all(
            (np.rint(k) / s * size + base).astype(np.float32) == u[:, None], axis=0
        )
        if not ok.any():
            raise ValueError(f"No candidate span for channel {j}")
        span = int(s[ok][0])
        ticks = np.rint((v[:, j] - base) * span / size)
        if not np.all((ticks / span * size + base).astype(np.float32) == v[:, j]):
            raise ValueError(f"Different or mixed calibration for channel {j}")
        spans.append(span)
    return spans


def position_summary(q, a, df, real):
    targets = json.loads((ROOT / "runs/mt06/42c43b25/config.json").read_text())["targets"]
    first = df["frame_index"] == 0
    same = ~first[1:]
    result = {
        "start_mean": rounded(q[first].mean(0)),
        "start_p05_50_95": quantile(q[first]),
        "jaw_action": quantile(a[:, 5], (0, 5, 50, 95, 100)),
        "jaw_measured": quantile(q[:, 5], (0, 5, 50, 95, 100)),
    }
    if real:
        train = df["episode_index"] < int(first.sum()) // 2
        span = infer_ticks(q, train)
        factors = np.r_[np.array(span[:5]) * 360 / (4095 * 200), 1]
        result.update(
            state_span=span,
            action_span=infer_ticks(a, train),
            degree_factors=rounded(factors),
            degree_mean=rounded(q[first].mean(0) * factors),
            degree_start_p05_50_95=quantile(q[first] * factors),
            degree_delta_abs_p95=quantile(abs((factors - 1) * q), 95),
        )
        # Hypothesis only: a follower translates the desired normalized action
        # using its own calibration. Actual issued targets are unavailable.
        versions = [("native_numbers", np.ones(6)), ("follower_scale", factors)]
    else:
        versions = [("sim_degrees", np.ones(6))]
    for tag, scale in versions:
        y = a * scale
        outside = (y < np.array(targets["lower"]) - 1e-4) | (
            y > np.array(targets["upper"]) + 1e-4
        )
        delta = np.abs(np.diff(y, axis=0)[same])
        large = delta > np.array(targets["slew"]) + 1e-4
        result[tag] = {
            "out_of_bounds": int(np.sum(outside.any(1))),
            "out_by_channel": outside.sum(0).tolist(),
            "above_slew": int(np.sum(large.any(1))),
            "pairs": len(large),
            "large_by_channel": large.sum(0).tolist(),
            "step95": quantile(delta, 95),
        }
    # These are correlations of observed increments, not a sensor delay estimate.
    da = np.diff(a, axis=0)
    dq = np.diff(q, axis=0)
    corr = []
    for lag in range(7):
        within = df["episode_index"][: len(da) - lag] == df["episode_index"][lag + 1 :]
        x = da[: len(da) - lag][within]
        y = dq[lag:][within]
        corr.append(
            [
                np.corrcoef(u, v)[0, 1] if u.std() * v.std() > 0 else 0
                for u, v in zip(x.T, y.T)
            ]
        )
    result.update(
        best_increment_lag=np.argmax(corr, axis=0).tolist(),
        peak_corr=rounded(np.max(corr, axis=0)),
    )
    # Sustained lower targets. Neither contact nor a successful grasp is assumed.
    for th in [10, 21, 24]:
        count = np.convolve(
            (a[:, 5] <= th).astype(int), np.ones(6, dtype=int), mode="valid"
        )
        ix = np.flatnonzero((count == 6) & (df["frame_index"][5:] >= 5)) + 5
        result[f"low_{th}"] = {
            "frames": len(ix),
            "episodes": len(np.unique(df["episode_index"][ix])),
            "measured": quantile(q[ix, 5]) if len(ix) else None,
        }
    return result


def view_summary(v):
    return {
        "n": len(v),
        "median": rounded(np.median(v, axis=0)),
        "red_over_5_pct": round(100 * np.mean(v[:, 5] > 5), 2),
        "green_over_5_pct": round(100 * np.mean(v[:, 6] > 5), 2),
    }


def tape_reference(config):
    """Project the inner four centerline intersections in the native 640x480 grid."""
    from sapien import Pose

    from scripts.compare_reconstruction import tape_projection
    from so101.config import compose_run
    from so101.simulator.setup import station_from

    station = station_from(compose_run(config).setup)
    c = station.cameras
    center = [
        c.front_from_near_m,
        station.layout.working_width_m - c.front_from_left_m,
        c.front_height_m,
    ]
    pose = Pose(center, c.front_orientation_wxyz).to_transformation_matrix()
    return tape_projection(station, pose)[[1, 2, 4, 5]].round(2)


def groups(domain, task, marks):
    # Locate the largest adjacent horizontal shift of the inner crossings.
    if domain == "real" and task == "sort":
        centers = [(i, np.mean(np.array(pt)[:, 0])) for i, pt in enumerate(marks) if pt]
        i = int(np.argmax(np.abs(np.diff([x for _, x in centers])))) + 1
        boundary = centers[i][0]
        return {"A": marks[:boundary], "B": marks[boundary:]}
    return {"all": marks}


def overview(domain, task):
    df, ep = rows(domain, task)
    n = len(df["q"])
    result = {
        "rows": n,
        "episodes": len(ep["length"]),
        "length_s": quantile(ep["length"] / 30),
        "timestamp_max_error_s": float(
            np.max(abs(df["timestamp"] - df["frame_index"] / 30))
        ),
        "arms": {},
        "views": {},
        "front": {},
    }
    for j, side in enumerate(["left", "right"] if task == "sort" else ["right"]):
        sl = slice(6 * j, 6 * j + 6)
        result["arms"][side] = position_summary(
            df["q"][:, sl], df["a"][:, sl], df, domain == "real"
        )
    ids, metrics = {}, {}
    for role in roles(task):
        ids[role], v = scan(domain, task, role, ep)
        assert np.array_equal(
            ids[role], np.flatnonzero(df["frame_index"] % STRIDE == 0)
        )
        result["views"][role] = view_summary(v)
        metrics[role] = v
        if role != "front":
            q = df["q"][ids[role], 5 if role == "left_wrist" else -1]
            opened = (q >= 35) & (q <= 45)
            result["views"][role]["open_35_to_45"] = (
                view_summary(v[opened]) if opened.any() else None
            )
    if task == "sort":
        a, b = metrics["left_wrist"], metrics["right_wrist"]
        joint = (a[:, 6] > 5) & (b[:, 5] > 5)
        result["both_expected_colors_pct"] = rounded(100 * joint.mean())
        result["both_episodes"] = len(
            np.unique(df["episode_index"][ids["front"][joint]])
        )
    if task == "lift":
        last = np.r_[np.diff(df["episode_index"][ids["front"]]) != 0, True]
        result["final_red_pct"] = quantile(metrics["wrist"][last, 5])
        result["final_jaw"] = quantile(df["q"][ids["wrist"][last], -1])
        end = ep["dataset_to_index"] - 1
        result["terminal_q_pct"] = quantile(df["q"][end, -1])
        result["terminal_a_pct"] = quantile(df["a"][end, -1])
    for role in roles(task)[1:]:
        idx = ids[role]
        left = role == "left_wrist"
        j = 5 if left else -1
        close = df["a"][:, j] <= 21
        closed = (np.convolve(close.astype(int), np.ones(6, int), "full")[:n] == 6) & (
            df["frame_index"] >= 5
        )
        patch = metrics[role][:, 6 if left else 5] > 5
        ix = idx[closed[idx] & patch]
        result["views"][role]["low_21_patch"] = {
            "frames": len(ix),
            "episodes": len(np.unique(df["episode_index"][ix])),
            "jaw": quantile(df["q"][ix, j]) if len(ix) else None,
        }
    points = front_landmarks(domain, task, ep)
    theoretical = tape_reference("render_lift")
    fit = tape_reference("reconstruct_lift")
    for tag, part in groups(domain, task, points).items():
        ok = np.array([v for v in part if v])

        def rms(p, observed=ok):
            return quantile(
                np.sqrt(np.mean(np.sum((observed - p) ** 2, axis=2), axis=1))
            )

        result["front"][tag] = {
            "used": len(ok),
            "total": len(part),
            "median": rounded(np.median(ok, axis=0)),
            "nominal_rms": rms(theoretical),
            "lift_fit_rms": rms(fit),
        }
    result["omitted_points"] = [i for i, v in enumerate(points) if v is None]
    return result


def calibration_check(data):
    base = (
        ROOT
        / "guidance/track1_details/track1_reference_scripts/calibration/robot_joints"
    )
    files = [
        *sorted(base.glob("*.json")),
        ROOT / "output/mt01-wrist/manual-check/installed-home-right.json",
    ]
    result = {}
    for path in files:
        motors = sorted(json.loads(path.read_text()).values(), key=lambda m: m["id"])
        assert [m["id"] for m in motors] == list(range(1, 7))
        assert all(m["drive_mode"] == 0 for m in motors)
        result[path.stem] = [m["range_max"] - m["range_min"] for m in motors]
    for task in data.values():
        for side, arm in task["arms"].items():
            assert arm["state_span"] == result["eai-robot-bi-follower_" + side]
    return result


def plane_errors():
    """Compare two projections of one 3D point. No rendering, visibility or photometry."""
    from scripts import align_iphone as phone
    from scripts import verify_follower_pose as geo
    from scripts.check_home_lift import LENS, front_map
    from scripts.mt01_wrist_projection import FIT, wrist_grid
    from scripts.mt06_wrist import training_view
    from so101.config import compose_run

    def samples(grid, size, actual, ideal, z):
        hits = np.all((grid >= 0) & (grid <= np.array(size) - 1), axis=2)
        rows = []
        for source, target, height in zip(actual, ideal, z, strict=True):
            # Nearest output pixel corresponding to the real source ray.
            dist = np.sum((grid - source) ** 2, axis=2)
            j, i = np.unravel_index(np.argmin(dist), dist.shape)
            assert dist[j, i] < 4 and hits[j, i] and 0 < i < 639 and 0 < j < 479
            rows.append(
                {
                    "z_mm": height,
                    "ideal_xy": rounded(target),
                    "mapped_xy": [int(i), int(j)],
                    "separation_px": rounded(np.linalg.norm(target - [i, j])),
                }
            )
        return {"source_bounds_pct": rounded(hits.mean() * 100), "samples": rows}

    st = compose_run("lift_env").setup
    cal = phone.shelf_calibration()
    front = front_map(st, calibration=cal)
    c = st.cameras
    k = np.array([[c.fx_px, 0.0, c.cx_px], [0.0, c.fy_px, c.cy_px], [0.0, 0.0, 1.0]])
    z = [0, 14.5, 29, 64.5, 114.5, 164.5]
    points = np.array([[250.0, 2.0, h] for h in z])
    source = phone.project(points, cal)
    offset = 1000 * (
        st.layout.working_width_m
        - c.front_from_left_m
        - st.layout.mount_edge_margin_m
        - st.layout.mount_width_m / 2
    )
    local = np.array(
        [
            [2 - offset, 250 - 1000 * c.front_from_near_m, 1000 * c.front_height_m - h]
            for h in z
        ]
    )
    ideal = cv.projectPoints(
        local, np.zeros(3), np.zeros(3), k, np.array(c.distortion)
    )[0][:, 0]
    result = {"front": samples(front, cal["size"], source, ideal, z)}
    lens = json.loads(LENS.read_text())
    fit = json.loads(FIT.read_text())
    fit["projection_plane_z_mm"] = -fit["home_plane_mm"]
    t, k = training_view(lens)
    grid = wrist_grid(lens, fit, target_view=(t, k))
    z = [-95, -100, -105, -110, -115, -120, -130]
    points = np.array([[10.0, 0.0, h] for h in z])
    source = geo.project(
        np.array(fit["gripper_from_opencv_camera_mm"]),
        points,
        np.array(lens["K"]),
        None,
    )
    ideal = geo.project(t, points, k, None)
    result["wrist"] = samples(grid, lens["size"], source, ideal, z)
    return result


def home_rollouts():
    result = []
    for name in ["bmu_ypdi", "yr9rwbsg"]:
        rows = [
            json.loads(line)
            for line in (OUT.parent / f"home-ta-{name}.jsonl").read_text().splitlines()
        ]
        for i, e in enumerate(rows):
            if e["event"] != "operation_started" or e.get("operation") != "run":
                continue
            assert (
                not e["simulated"]
                and e["joint_units"] == "degrees"
                and "mt06_course_policy.py" in e["submission"]
            )
            events = rows[
                i + 1 : next(
                    k
                    for k in range(i + 1, len(rows))
                    if rows[k]["event"].startswith("operation_")
                )
            ]
            off = np.zeros(6)
            obs = []
            plans = {}
            for r in events:
                if r["event"] == "camera_age":
                    age = r
                if r["event"] == "policy_angle_offset":
                    off[:5] = r["degrees"]
                if r["event"] == "measured":
                    measure = r
                    # The second camera_age row before send only checks liveness.
                    input_age = age
                if r["event"] == "policy_targets":
                    target = r
                if r["event"] == "mt06_grip_plan":
                    plans.update(
                        {
                            r["first_step"] + j: x
                            for j, x in enumerate(r["close_logits"])
                        }
                    )
                if r["event"] == "command_sent":
                    assert (
                        r["arm"] == "right_arm"
                        and measure["time"] <= target["time"] <= r["time"]
                    )
                    q = measure["joints"]["right_arm"]
                    receipt = [
                        1000 * input_age["seconds"][k] for k in ["front", "wrist"]
                    ]
                    obs.append(
                        [
                            r["time"],
                            measure["time"],
                            *receipt,
                            target["seconds"] * 1000,
                            *q,
                            r["target"][-1],
                            target["arms"]["right_arm"]["raw"][-1],
                            (r["time"] - input_age["time"]) * 1000,
                        ]
                    )
                    measure = None
            a = np.array(obs)
            dt = np.diff(a[:, 0]) * 1000
            stats = {
                "file": name,
                "task": e["task"],
                "n": len(a),
                "start": rounded(a[0, 5:11] + off),
                "hz": rounded(1000 / np.mean(dt)),
                "spacing_ms": quantile(dt),
                "receipt_age_ms": quantile(a[::5, 2:4]),
                "skew_ms": quantile(abs(a[::5, 2] - a[::5, 3])),
                "receipt_to_first_send_ms": quantile(a[::5, 2:4] + a[::5, 13:14]),
                "receipt_to_fifth_send_ms": quantile(
                    a[: len(a) // 5 * 5 : 5, 2:4]
                    + a[: len(a) // 5 * 5 : 5, 13:14]
                    + 1000 * (a[4::5, 0:1] - a[: len(a) // 5 * 5 : 5, 0:1])
                ),
                "plan_ms": quantile(a[::5, 4]),
                "plan_spacing_ms": quantile(np.diff(a[::5, 1]) * 1000),
                "offset": rounded(off),
                "jaw_ta_change": rounded(np.max(abs(a[:, 11] - a[:, 12]))),
            }
            if plans:
                intent = np.array([plans[k + 1] > 0 for k in range(len(a))])
                issued = a[:, 11]
                smaller = issued < np.r_[a[0, 10], issued[:-1]] - 1e-4
                stats.update(
                    close=int(intent.sum()),
                    narrower=int(smaller.sum()),
                    unrequested_narrower=int(np.sum(smaller & ~intent)),
                    sequences=int(np.sum(intent & ~np.r_[False, intent[:-1]])),
                )
            result.append(stats)
    return result


if __name__ == "__main__":
    OUT.mkdir(exist_ok=True, parents=True)
    stats = {
        "video_columns": [
            "gray_mean",
            "gray_sd",
            "pct_below_20",
            "pct_above_245",
            "laplacian_variance",
            "red_pct",
            "green_pct",
        ],
        "stride": STRIDE,
        "quantiles": [5, 50, 95],
        "jaw_quantiles": [0, 5, 50, 95, 100],
    }
    for src in SOURCES:
        stats[src] = {}
        for task in TASKS:
            stats[src][task] = overview(src, task)
            print(src, task, "complete", flush=True)
    stats["home"] = home_rollouts()
    stats["calibrations"] = calibration_check(stats["real"])
    stats["projection"] = plane_errors()
    (OUT / "results.json").write_text(
        json.dumps(stats, indent=2, allow_nan=False) + "\n"
    )
