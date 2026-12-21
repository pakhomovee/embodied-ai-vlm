"""Render only the new panel and compare free replay to Phase 3b checkpoints."""

import json
import subprocess
import sys
from concurrent.futures import ThreadPoolExecutor

import cv2
import numpy as np

from scripts.paired_arm.common import PROFILE, ROOT, TICKS, replay
from scripts.render_demo_motion import REPORT, frame, interp, set_pose, target

from .archive import OUT

folder = OUT / "renders"


def run(t, e, rows):
    env = replay.replay_env(t, e, PROFILE, unified_calibration=True)
    try:
        cases = replay.cases(PROFILE)
        path, requests = replay.initialize(env, cases[t, e])
        with np.load(TICKS / f"{t}-{e}-3b-base.npz") as f:
            assert np.array_equal(path, f["path"])
            cube = f["cube"]
            arm = f["arm"]
            terminal = json.loads(str(f["meta"]))["terminal"]
        peak = np.zeros(2)
        first = []

        def check(i, targets, metrics, event):
            if event and not first:
                first.extend([event, i])
            for j, c in enumerate(env.cubes.values()):
                peak[0] = max(peak[0], np.max(abs(cube[i, j, :3] - c.pose.p)))
            for j, d in enumerate(env.drives.values()):
                peak[1] = max(
                    peak[1], np.max(abs(arm[i, j, :6] - d.arm.qpos[d.indices]))
                )

        list(
            replay.replay_frames(
                env, path, requests, stop_at_terminal=False, observe_tick=check
            )
        )
        if rows:
            path, _ = replay.initialize(env, cases[t, e])
            timing = json.loads(REPORT.read_text())[t]
            for a in rows:
                v = a["view"]
                set_pose(env, interp(path, a["t"] + timing[v]["timing"]["frames"]))
                rgb = env.world.images(dual_arm=t == "sort", views=(v,))[v][:, :, ::-1]
                real = cv2.imread(str(frame(t, e, v, a["t"])))
                uv = np.array(
                    [
                        target(im, a["color"] == "green", v == "front")[:2]
                        for im in [real, rgb]
                    ]
                )
                d = float(np.linalg.norm(uv[1] - uv[0]))
                a["errors"].append(d if np.isfinite(d) else None)
                assert cv2.imwrite(
                    str(folder / a["file"]), rgb, [cv2.IMWRITE_JPEG_QUALITY, 94]
                )
        (folder / f"{t}-{e}.json").write_text(
            json.dumps(
                {
                    "task": t,
                    "episode": e,
                    "peak": peak.tolist(),
                    "terminal": terminal,
                    "actual": first or ["clip_end", len(arm) - 1],
                    "images": rows,
                }
            )
        )
    finally:
        env.close()


def worker(keys):
    subprocess.run(
        [sys.executable, "-m", "scripts.unified.render", json.dumps(keys)], check=True
    )


if __name__ == "__main__":
    folder.mkdir(exist_ok=True, parents=True)
    if len(sys.argv) > 1:
        for t, e in json.loads(sys.argv[1]):
            p = ROOT / f"runs/mount-fit/renders/{t}-{e}.json"
            run(t, e, json.loads(p.read_text()) if p.exists() else [])
    else:
        keys = sorted(
            [
                k
                for k in replay.cases(PROFILE)
                if not (folder / f"{k[0]}-{k[1]}.json").exists()
            ],
            key=lambda k: k[1] % 5 != 3,
        )
        with ThreadPoolExecutor(4) as pool:
            list(pool.map(worker, [keys[i : i + 2] for i in range(0, len(keys), 2)]))
