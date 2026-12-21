"""Render held-out Sort wrist images using a single candidate for each arm."""

import json

import cv2
import numpy as np
from omegaconf import OmegaConf

from scripts.geometry_samples import frame
from scripts.paired_arm.common import PROFILE, replay
from scripts.render_demo_motion import interp, set_pose, target
from scripts.unified.validate import OUT, r

from .session_fit import DEST


def render(control=False):
    rows = json.loads((OUT / "rows.json").read_text())
    fit = json.loads((DEST / "fit.json").read_text())
    candidate = OmegaConf.load(DEST / "sort.yaml")
    cases = replay.cases(PROFILE)
    data = []
    for name in ["sort_A", "sort_B"]:
        base = replay.replay_env(
            "sort", 3 if name == "sort_A" else 53, PROFILE, unified_calibration=True
        )
        config = base.config
        base.close()
        assert config.setup.front_view == name
        for s in () if control else ("left", "right"):
            for k in (
                "wrist_delta_gripper_mm",
                "wrist_delta_optical_rotvec_deg",
                "wrist_focal_px",
            ):
                config.setup.arm.ta[s][k] = candidate.arm.ta[s][k]
        env = replay.ENVS["sort"](config)
        try:
            for e in range(3, 100, 5):
                if fit["sessions"][e]["profile"] != name:
                    continue
                path, _ = replay.initialize(env, cases["sort", e])
                for a in rows:
                    v = a["view"]
                    if a["task"] != "sort" or a["episode"] != e or v == "front":
                        continue
                    i = a["t"]
                    set_pose(env, interp(path, i + r.timing("sort")[v]))
                    im = env.world.images(dual_arm=True, views=(v,))[v][:, :, ::-1]
                    real = cv2.imread(str(frame("sort", e, v, i)))
                    uv = np.array(
                        [
                            target(x, a["color"] == "green", False)[:2]
                            for x in (real, im)
                        ]
                    )
                    error = np.linalg.norm(uv[1] - uv[0])
                    data.append(
                        {
                            "profile": name,
                            "side": a["side"],
                            "episode": e,
                            "t": i,
                            "file": a["file"],
                            "before": a["errors"][2],
                            "after": float(error) if np.isfinite(error) else None,
                        }
                    )
                    assert cv2.imwrite(
                        str(DEST / (("base-" if control else "") + a["file"])),
                        im,
                        [cv2.IMWRITE_JPEG_QUALITY, 94],
                    )
                print(e, flush=True)
        finally:
            env.close()
    (DEST / ("control.json" if control else "renders.json")).write_text(
        json.dumps(data)
    )


if __name__ == "__main__":
    render(True)
    render()
