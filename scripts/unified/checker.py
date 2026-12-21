"""Audit checker identities, planar ambiguity and joint-range support."""

import json

import cv2
import numpy as np

from scripts.mount_fit import right as h
from scripts.paired_arm.common import ROOT

from .fit import m, r


def audit():
    ev = json.loads((h.OUT / "evidence.json").read_text())
    quality = {
        a["time"][11:19]: a["grid"]
        for a in json.loads((ROOT / "experiments/records/paired-ta.json").read_text())[
            "captures"
        ]
        if "grid" in a
    }
    lens = ev["lens"]
    f = lens["focal_px"]
    K = np.array([[f, 0.0, 320], [0, f, 240], [0, 0, 1.0]])
    D = np.array([lens["k1"], 0.0, 0.0, 0.0, 0.0])
    arm = h.ta.c.wrist_model("sort", "right", np.zeros(11))
    out = {}
    for k, data in ev["grids"].items():
        q, x, uv = map(np.array, data)
        lattice = h.ta.c.checker_world(quality[k])
        ids = np.linalg.norm(lattice[None] - x[:, None, :2], axis=2).argmin(1)
        assert np.max(abs(lattice[ids] - x[:, :2])) < 0.01 and len(set(ids)) == len(ids)
        _, vs, ts, _ = cv2.solvePnPGeneric(x, uv, K, D, flags=cv2.SOLVEPNP_IPPE)
        options = []
        for v, t in zip(vs, ts, strict=True):
            v, t = cv2.solvePnPRefineLM(x, uv, K, D, v, t)
            err = cv2.projectPoints(x, v, t, K, D)[0].reshape(-1, 2) - uv
            options.append(
                {
                    "camera_mm": (-cv2.Rodrigues(v)[0].T @ t).ravel().tolist(),
                    "rms": float(np.sqrt((err**2).sum(1).mean())),
                }
            )
        model = r.cfg("sort", "unified")["arm"]["ta"]["right"]
        camera = h.relative_camera(model)
        o, A = h.pose(q, arm, camera, np.zeros(7))
        projected = m.projection(
            np.c_[lattice, np.zeros(len(lattice))], o, A, f, lens["k1"]
        )
        diff = np.linalg.norm(projected[None] - uv[:, None], axis=2)
        parity = np.indices((9, 6)).sum(0).ravel() % 2
        diff[parity[ids, None] != parity[None]] = np.inf
        gap = np.sort(diff, axis=1)[:, 1] - np.min(diff, axis=1)
        out[k] = {
            "corners": len(x),
            "nearest_same_polarity": int((diff.argmin(1) == ids).sum()),
            "min_margin_px": float(gap.min()),
            "options": options,
            "unregistered_median": float(np.median(diff[np.arange(len(x)), ids])),
        }
    return out
