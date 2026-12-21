"""Paired renders from identical archive poses. Original, Phase 3b, rigid mount."""

import json
import subprocess
import sys
from concurrent.futures import ThreadPoolExecutor

import cv2
import numpy as np

from scripts.paired_arm.common import PROFILE, ROOT, replay
from scripts.render_demo_motion import REPORT, frame, interp, set_pose, target

from .evidence import OUT

folder = OUT / "renders"


def render(t, e, rows):
    timing = json.loads(REPORT.read_text())[t]
    ims = [[cv2.imread(str(frame(t, e, a["view"], a["t"])))] for a in rows]
    for after in [False, True]:
        env = replay.replay_env(t, e, PROFILE, mount_fit=after, wrist_fit=not after)
        try:
            path, _ = replay.initialize(env, replay.cases(PROFILE)[t, e])
            for seq, a in zip(ims, rows, strict=True):
                v = a["view"]
                set_pose(env, interp(path, a["t"] + timing[v]["timing"]["frames"]))
                seq.append(
                    env.world.images(dual_arm=t == "sort", views=(v,))[v][
                        :, :, ::-1
                    ].copy()
                )
        finally:
            env.close()
    for seq, a in zip(ims, rows, strict=True):
        uv = np.array(
            [target(im, a["color"] == "green", a["view"] == "front")[:2] for im in seq]
        )
        a["errors"] = [
            round(float(d), 3) if np.isfinite(d) else None
            for d in np.linalg.norm(uv[1:] - uv[0], axis=1)
        ]
        assert cv2.imwrite(
            str(folder / a["file"]), np.hstack(seq), [cv2.IMWRITE_JPEG_QUALITY, 94]
        )
    (folder / f"{t}-{e}.json").write_text(json.dumps(rows))


def worker(i):
    subprocess.run(
        [sys.executable, "-m", "scripts.mount_fit.render", str(i)], check=True
    )


if __name__ == "__main__":
    folder.mkdir(exist_ok=True, parents=True)
    rows = json.loads((ROOT / "runs/wrist-fit/renders.json").read_text())
    keys = sorted({(a["task"], a["episode"]) for a in rows})
    if len(sys.argv) > 1:
        for t, e in keys[int(sys.argv[1]) : int(sys.argv[1]) + 3]:
            render(t, e, [a for a in rows if (a["task"], a["episode"]) == (t, e)])
    else:
        with ThreadPoolExecutor(3) as pool:
            list(pool.map(worker, range(0, len(keys), 3)))
