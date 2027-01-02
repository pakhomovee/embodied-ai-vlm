"""Pre-controller, reproducible inventory, contact, camera and path survey."""

import argparse
import multiprocessing as mp
import os
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import cv2 as cv
import numpy as np
from so101.simulator.home_copy import PILOT, phone_pose

from environment import WallCopyTask
from evidence import dumps
from params import WallEnvConfig
from plant import readback
from preflight import HandHull, report


def phone_projection(w):
    # Projection at reset, before robot occlusion. The wrist may acquire
    # partial or occluded colors later. Do not filter by observed pixels.
    cfg = w.sim.cfg
    lens = w.p.appearance.phone
    k = np.array(PILOT["phone_K"], float)
    mx = phone_pose(cfg, k)
    extra = np.eye(4)
    extra[:3, :3] = cv.Rodrigues(np.radians(lens.rot))[0]
    extra[:3, 3] = lens.xyz
    cam = mx @ extra
    k[0, 0] *= lens.zoom
    k[1, 1] *= lens.zoom
    p = np.vstack((w.e.pos, w.p.sites(), [w.p.layout.copy[0] + 36, w.p.layout.copy[1], 0.1]))
    xyz = (p - cam[:3, 3]) @ cam[:3, :3]
    uv = xyz @ k.T
    xy = uv[:, :2] / uv[:, 2:]
    visible = (xyz[:, 2] > 10) & ((xy > 0) & (xy < [1280, 720])).all(1)
    return dict(
        geometrically_in_frame=int(visible[:8].sum()),
        marker=bool(visible[-1]),
        ref_projected=int(visible[8 : 8 + w.p.n].sum()),
        copy_projected=int(visible[8 + w.p.n : -1].sum()),
    )


def one(job):
    cfg, dense = job
    try:
        w = WallCopyTask(cfg, survey_only=True)
        masses = readback(w.sim, w.p)
        v = w.state()
        geometry = report(v)
        geom = HandHull(w).sequence() if dense else {}
        fields = dict(
            seed=cfg.seed,
            tier=cfg.tier,
            v=w.variant,
            shape=list(map(len, w.p.wall)),
            rejected=Counter(w.rejected),
            actual=gather(w),
            mass_g=masses[0],
            dense=geom,
            camera=phone_projection(w),
            **geometry,
        )
        return fields
    except Exception as exc:
        return dict(seed=cfg.seed, error=repr(exc))


def gather(w):
    # Count true physics entities and their settled surface contacts.
    all_colors = []
    for i, c in enumerate(w.sim.cubes):
        color, index = c.name.rsplit("_", 1)
        if int(index) != i:
            raise ValueError("inconsistent physical ID")
        all_colors.append(color)
    if tuple(all_colors[:8]) != w.p.colors or tuple(all_colors[8:]) != w.p.target:
        raise ValueError("spawn roles")
    need = Counter(all_colors[8:])
    stock = Counter(all_colors[:8])
    if need - stock:
        raise ValueError("inventory shortage")
    return dict(required=need, available=stock)


def summarize(rows):
    ok = [r for r in rows if "error" not in r]
    dense = [r for r in ok if r["dense"]]
    return dict(
        total=len(rows),
        accepted=len(ok),
        errors=Counter(r["error"][:80] for r in rows if "error" in r),
        widths=Counter(len(r["shape"]) for r in ok),
        tall=sum(max(r["shape"]) >= 4 for r in ok),
        sizes=Counter(sum(r["shape"]) for r in ok),
        calibration_replacements=sum(r["v"] >= 80 for r in ok),
        single_checks=sum(r["geometric"] for r in ok),
        path_count=len(dense),
        sweeps=sum(r["dense"]["complete"] for r in dense),
        marker_in_frame=sum(r["camera"]["marker"] for r in ok),
        model_all_centers_projected=sum(r["camera"]["ref_projected"] == sum(r["shape"]) for r in ok),
        max_fk_mm=max((r["fk_mm"] for r in ok), default=None),
    )


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("name")
    ap.add_argument("--base", type=int, default=0)
    ap.add_argument("-n", type=int, default=100)
    ap.add_argument("--quick", action="store_true")
    ap.add_argument("-j", type=int, default=5)
    args = ap.parse_args()
    directory = Path(os.environ["WALL_RUN"]) / "diagnostics" / args.name
    directory.mkdir()
    jobs = [(WallEnvConfig(i), not args.quick) for i in range(args.base, args.base + args.n)]
    rows = []
    with (
        (directory / "checks.jsonl").open("x") as f,
        ProcessPoolExecutor(max_workers=args.j, mp_context=mp.get_context("spawn")) as pool,
    ):
        for row in pool.map(one, jobs):
            f.write(dumps(row) + "\n")
            f.flush()
            rows.append(row)
            if len(rows) % 50 == 0:
                print(len(rows), summarize(rows))
    (directory / "counts.json").write_text(dumps(summarize(rows)))
