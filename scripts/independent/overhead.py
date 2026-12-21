"""Controlled Sort overhead ablation. No wrist, yaw, joint or timing parameters fitted."""

import json
import sys

import cv2
import numpy as np

from scripts.geometry_fit import pixels, top
from scripts.geometry_samples import frame
from scripts.paired_arm.common import PROFILE, replay
from scripts.render_demo_motion import interp, set_pose, target
from scripts.unified.validate import r

from .extract import OUT

DEST = OUT / "overhead"
DEST.mkdir(exist_ok=True, parents=True)
MODES = ["archive", "tape", "early_only", "late_only", "initial", "initial_tape"]


def scan(early):
    # Reproject the four main tape centerlines to a local 0.25 mm grid.
    cam = top("sort", early)
    eye = (
        cam[0]
        + np.array(r.cfg("sort", "unified")["cameras"]["front_viewpoint_delta_m"])
        * 1000
    )
    grid = []
    for axis, centers in enumerate([[155, 342], [212, 387]]):
        for center in centers:
            for u in np.arange(240 if axis == 0 else 185, 370 if axis == 0 else 315, 5):
                p = np.zeros((161, 3))
                p[:, axis] = center + np.arange(-80, 81) / 4
                p[:, 1 - axis] = u
                grid.append(p)
    grid = np.array(grid)
    uv = pixels(eye + (grid - eye) * ((15 - eye[2]) / -eye[2]), cam).astype("f")

    def detect(e):
        im = cv2.imread(str(frame("sort", e, "front", 0)), 0)
        lines = cv2.remap(im, uv, None, cv2.INTER_LINEAR)
        values = np.full(len(lines), np.nan)
        for i, line in enumerate(lines):
            runs = np.flatnonzero(np.diff(np.r_[False, line < 125, False])).reshape(
                -1, 2
            )
            for a, b in runs:
                if 48 <= b - a <= 84 and a > 0 and b < len(line):
                    values[i] = ((a + b - 1) / 2 - 80) / 4
        return values

    return np.stack(
        [detect(e) for e in (range(49) if early else range(49, 100))]
    ), grid[:, 80, :2]


def correction():
    a, xy = scan(True)
    b, _ = scan(False)
    v = np.vstack([a, b])
    dev = ~np.isin(np.arange(100) % 5, [1, 3])
    # Equal weight for each period. No wrist detections enter the fit.
    ref = np.mean(
        [
            np.nanmedian(v[dev & mask], 0)
            for mask in [np.arange(100) < 49, np.arange(100) >= 49]
        ],
        0,
    )
    axis = np.repeat([0, 1], len(xy) // 2)
    H = np.c_[1 - axis, axis, np.where(axis == 0, 300 - xy[:, 1], xy[:, 0] - 250)]
    results = {}
    for e in range(100):
        y = ref - v[e]
        ok = np.isfinite(y)
        fit = ok & (np.arange(len(y)) % 2 == 0)
        test = ok & ~fit
        assert fit.sum() > 15 and test.sum() > 15
        z = np.zeros(3)
        for _ in range(8):
            w = (1 + ((H[fit] @ z - y[fit]) / 0.5) ** 2) ** (-0.25)
            z = np.linalg.lstsq(H[fit] * w[:, None], y[fit] * w, rcond=None)[0]
        results[e] = {
            "delta": z.tolist(),
            "tape_before": float(np.median(abs(y[test]))),
            "tape_after": float(np.median(abs((H @ z - y)[test]))),
        }
    return results


def invert(uv, early):
    p, R, K, D, radius = top("sort", early)
    d = R @ np.r_[r.source_pixels(uv[None], K, D, radius)[0], 1.0]
    return (p + d * ((15 - p[2]) / d[2]))[:2]


def prepare():
    data = correction()
    cases = replay.cases(PROFILE)
    for e in range(3, 100, 5):
        row = cases["sort", e]
        xy = np.array([float(row["green_" + k + "_m"]) * 1000 for k in "xy"])
        uv = pixels(np.r_[xy, 15], top("sort", e < 49))
        np.testing.assert_allclose(invert(uv, e < 49), xy, atol=0.001)
        cams, _ = r.cameras("sort", e, "unified")
        obs = r.observation(cams[0], r.read("sort", e, "front"), "green")
        p, _, err = r.planar(obs, 30, np.full(len(obs[0]), 15))
        keep = (err < 7) & ~obs[6] & obs[4].all(1) & (np.arange(len(p)) < 12)
        assert keep.any(), e
        initial = np.median(p[keep, :2], 0)
        z = data[e]["delta"]

        def adjust(x, z=z):
            return x + np.array(z[:2]) + z[2] * np.array([300 - x[1], x[0] - 250])

        poses = [
            xy,
            adjust(xy),
            invert(uv, True),
            invert(uv, False),
            initial,
            adjust(initial),
        ]
        data[e]["poses"] = np.array(poses).tolist()
        data[e]["initial_n"] = int(sum(keep))
    (DEST / "geometry.json").write_text(json.dumps(data, indent=2))


def run():
    data = json.loads((DEST / "geometry.json").read_text())
    cases = replay.cases(PROFILE)
    rows = json.loads((OUT.parent / "unified/rows.json").read_text())
    start = 53 if "late" in sys.argv else 3
    env = replay.replay_env("sort", start, PROFILE, unified_calibration=True)
    try:
        for e in range(start, 53 if start == 3 else 100, 5):
            out = []
            sample = [
                x for x in rows if x["episode"] == e and x["view"] == "left_wrist"
            ]
            assert len(sample) == 4
            for name, xy in zip(MODES, data[str(e)]["poses"], strict=True):
                row = dict(
                    cases["sort", e], green_x_m=xy[0] / 1000, green_y_m=xy[1] / 1000
                )
                path, _ = replay.initialize(env, row)
                for a in sample:
                    v = a["view"]
                    i = a["t"]
                    set_pose(env, interp(path, i + r.timing("sort")[v]))
                    im = env.world.images(dual_arm=True, views=(v,))[v][:, :, ::-1]
                    real = cv2.imread(str(frame("sort", e, v, i)))
                    uv = np.array([target(x, True, False)[:2] for x in (real, im)])
                    dist = np.linalg.norm(uv[1] - uv[0])
                    out.append(
                        {
                            "mode": name,
                            "e": e,
                            "t": i,
                            "file": a["file"],
                            "error": float(dist) if np.isfinite(dist) else None,
                            "old": a["errors"][2],
                        }
                    )
                    assert cv2.imwrite(
                        str(DEST / (name + "-" + a["file"])),
                        im,
                        [cv2.IMWRITE_JPEG_QUALITY, 94],
                    )
            (DEST / f"{e}.json").write_text(json.dumps(out))
            print(e, flush=True)
    finally:
        env.close()


if __name__ == "__main__":
    if "render" in sys.argv:
        run()
    else:
        prepare()
