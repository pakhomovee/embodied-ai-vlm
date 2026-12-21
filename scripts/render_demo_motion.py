"""Compare synchronized Phase 1 and time-aligned Phase 3 against native demo images."""

import json

import cv2
import numpy as np

from scripts.fit_demo_motion import OUT, PROFILE, REPORT, TASKS, events, interp, replay
from scripts.geometry_samples import frame
from scripts.policy_camera_samples import set_pose
from scripts.verify_ta_cameras import target


def render(task, ep, report, *, lens=False, folder=OUT):
    row = replay.cases(PROFILE)[task, ep]
    samples = []
    for (name, i, side), (start, color) in events().items():
        if name != task or i != ep or color not in ("red", "green"):
            continue
        for dt in (-24, -18, -12, -8):
            t = start + dt
            view = side + "_wrist" if task == "sort" else "wrist"
            for v in ("front", view):
                file = frame(task, ep, v, t)
                if file.exists() and t > 0:
                    samples.append(
                        {
                            "task": task,
                            "episode": ep,
                            "side": side,
                            "view": v,
                            "t": t,
                            "dt": dt,
                            "color": color,
                            "images": [cv2.imread(str(file))],
                        }
                    )
    if not samples:
        return []
    for after in (False, True):
        env = replay.replay_env(
            task,
            ep,
            PROFILE,
            geometry=not lens and not after,
            demo_motion=(not after if lens else after),
            wrist_fit=lens and after,
        )
        try:
            path, _ = replay.initialize(env, row)
            for s in samples:
                v = s["view"]
                lag = report[task][v]["timing"]["frames"] if after or lens else 0
                set_pose(env, interp(path, s["t"] + lag))
                rgb = env.world.images(dual_arm=task == "sort", views=(v,))[v]
                s["images"].append(rgb[:, :, ::-1].copy())
        finally:
            env.close()
    for s in samples:
        images = s.pop("images")
        pts = np.array(
            [
                target(im, s["color"] == "green", s["view"] == "front")[:2]
                for im in images
            ]
        )
        s["errors"] = [
            round(float(x), 2) if np.isfinite(x) else None
            for x in np.linalg.norm(pts[1:] - pts[0], axis=1)
        ]
        file = f"{task}-{ep}-{s['side']}-{s['view']}-{s['t']}.jpg"
        assert cv2.imwrite(
            str(folder / file), np.hstack(images), [cv2.IMWRITE_JPEG_QUALITY, 94]
        )
        s["file"] = file
    return samples


if __name__ == "__main__":
    report = json.loads(REPORT.read_text())
    OUT.mkdir(exist_ok=True, parents=True)
    import subprocess
    import sys

    lens = "--wrist-fit" in sys.argv
    if lens:
        sys.argv.remove("--wrist-fit")
    folder = OUT.parent / "wrist-fit" if lens else OUT
    folder.mkdir(exist_ok=True, parents=True)
    if len(sys.argv) > 1:
        task, start = sys.argv[1:]
        eps = sorted(i for t, i in replay.cases(PROFILE) if t == task and i % 5 == 3)
        samples = []
        for ep in eps[int(start) : int(start) + 8]:
            samples.extend(render(task, ep, report, lens=lens, folder=folder))
            print(task, ep, len(samples), flush=True)
        (folder / f"batch-{task}-{start}.json").write_text(json.dumps(samples))
    else:
        samples = []
        for task in TASKS:
            n = sum(t == task and i % 5 == 3 for t, i in replay.cases(PROFILE))
            for start in range(0, n, 8):
                subprocess.run(
                    [
                        sys.executable,
                        "-m",
                        "scripts.render_demo_motion",
                        task,
                        str(start),
                        *(["--wrist-fit"] if lens else []),
                    ],
                    check=True,
                )
                samples.extend(
                    json.loads((folder / f"batch-{task}-{start}.json").read_text())
                )
        (folder / "renders.json").write_text(json.dumps(samples))
