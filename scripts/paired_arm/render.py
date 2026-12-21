"""Re-render the same reserved images, preserving the original comparison panels."""

import json
import subprocess
import sys

import cv2
import numpy as np

from scripts.render_demo_motion import REPORT, frame, interp, set_pose, target

from .common import OUT, PROFILE, ROOT, replay

folder = OUT / "renders"


def render(t, e, rows):
    env = replay.replay_env(t, e, PROFILE, paired_arm=True)
    timing = json.loads(REPORT.read_text())[t]
    try:
        path, _ = replay.initialize(env, replay.cases(PROFILE)[t, e])
        for a in rows:
            v = a["view"]
            set_pose(env, interp(path, a["t"] + timing[v]["timing"]["frames"]))
            rgb = env.world.images(dual_arm=t == "sort", views=(v,))[v][:, :, ::-1]
            old = cv2.imread(str(ROOT / "runs/wrist-fit" / a["file"]))
            real = cv2.imread(str(frame(t, e, v, a["t"])))
            uv = np.array(
                [
                    target(im, a["color"] == "green", v == "front")[:2]
                    for im in [real, rgb]
                ]
            )
            error = float(np.linalg.norm(uv[1] - uv[0]))
            a["paired"] = round(error, 2) if np.isfinite(error) else None
            assert cv2.imwrite(
                str(folder / a["file"]), np.hstack([real, old[:, 1280:], rgb])
            )
    finally:
        env.close()
    (folder / f"{t}-{e}.json").write_text(json.dumps(rows))


if __name__ == "__main__":
    folder.mkdir(exist_ok=True, parents=True)
    rows = json.loads((ROOT / "runs/wrist-fit/renders.json").read_text())
    keys = sorted({(a["task"], a["episode"]) for a in rows})
    if len(sys.argv) > 1:
        for t, e in keys[int(sys.argv[1]) : int(sys.argv[1]) + 5]:
            render(t, e, [a for a in rows if (a["task"], a["episode"]) == (t, e)])
    else:
        for i in range(0, len(keys), 5):
            subprocess.run(
                [sys.executable, "-m", "scripts.paired_arm.render", str(i)], check=True
            )
