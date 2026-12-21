"""Cooked PhysX shapes and loaded points at exact ticks, plus candidate images."""

import json
import subprocess
import sys

import cv2
import numpy as np
import sapien

from scripts.audit_ta_impact import moving_gap_mm
from scripts.phase4.physics import PROFILE, TICKS, replay
from scripts.phase4.render import blend
from scripts.render_demo_motion import frame, interp, set_pose, target

from .measure import dist, signals
from .regression import candidate
from .render import MEDIA
from .track import OUT, r

DIR = OUT / "collision"


def pose(env, m, arm, cubes, t):
    set_pose(env, interp(arm[:, :, :6], t))
    for j, k in enumerate(m["roles"]):
        c = env.cubes[k]
        a = blend(cubes[:, j], t)
        c.body.entity.pose = sapien.Pose(a[:3], a[3:]) * c.shape.local_pose.inv()


def draw(env, role, s, pt):
    cube = env.cubes[role]
    p = cube.pose.p
    canvas = np.full((330, 640, 3), 245, np.uint8)

    def project(x, j):
        return np.rint(
            (x - p)[:, [0, j]] * [3100, -3100] + [160 + 320 * (j - 1), 170]
        ).astype("int32")

    shapes = []
    gaps = {}
    for link in env.jaws_by_arm[s]:
        gaps[link.name] = float(moving_gap_mm(cube, link))
        for sh in link.get_collision_shapes():
            M = (link.entity.pose * sh.local_pose).to_transformation_matrix()
            shapes.append(
                (
                    (sh.vertices * sh.scale) @ M[:3, :3].T + M[:3, 3],
                    (40, 117, 185) if "moving" in link.name else (134, 97, 30),
                )
            )
    M = cube.pose.to_transformation_matrix()
    shapes.append(
        (
            (r.VERTICES / 1000) @ M[:3, :3].T + p,
            (70, 140, 30) if role == "green" else (30, 50, 175),
        )
    )
    for j in [1, 2]:
        panel = canvas[:, 320 * (j - 1) : 320 * j].copy()

        def local(a, j=j):
            return project(a, j) - [320 * (j - 1), 0]

        for x, color in shapes:
            cv2.polylines(
                panel,
                [cv2.convexHull(local(x).astype("int32"))],
                True,
                color,
                2,
                cv2.LINE_AA,
            )
        a, b = local(np.array([pt[3:6], pt[3:6] + pt[6:9] * 0.012]))
        cv2.circle(panel, tuple(a), 5, (180, 20, 160), -1)
        cv2.arrowedLine(panel, tuple(a), tuple(b), (180, 20, 160), 2, tipLength=0.3)
        cv2.putText(
            panel, ["XY", "XZ"][j - 1], (10, 22), 0, 0.55, (40, 40, 40), 1, cv2.LINE_AA
        )
        canvas[:, 320 * (j - 1) : 320 * j] = panel
    return canvas, gaps


def inspect(env, t, e):
    dest = DIR / f"{t}-{e}.json"
    if dest.exists():
        return
    rows = json.loads((MEDIA / dest.name).read_text())
    replay.initialize(env, replay.cases(PROFILE)[t, e])
    result = []
    for variant, f in [
        ("base", TICKS / f"{t}-{e}-3b-base.npz"),
        ("trial", candidate(t, e)),
    ]:
        m, a, c, pts = signals(f)
        for k, role in enumerate(m["roles"]):
            for s in env.drives:
                ids = [i for i, n in enumerate(m["names"]) if n.startswith(s + "/")]
                hit = pts[
                    (pts[:, 1] == k)
                    & np.isin(pts[:, 2], ids)
                    & (dist(pts[:, 9:12]) > 1e-5)
                ]
                if not len(hit):
                    continue
                for event, pt in [
                    ("first", hit[0]),
                    ("peak", hit[dist(hit[:, 9:12]).argmax()]),
                ]:
                    tick = int(pt[0])
                    pose(env, m, a, c, tick)
                    image, gaps = draw(env, role, s, pt)
                    name = f"{t}-{e}-{role}-{s}-{variant}-{event}.png"
                    assert cv2.imwrite(str(DIR / name), image)
                    result.append(
                        {
                            "s": s,
                            "role": role,
                            "event": event,
                            "file": name,
                            "mode": variant,
                            "tick": tick,
                            "link": m["names"][int(pt[2])],
                            "gaps": gaps,
                            "separation": float(pt[12] * 1000),
                            "impulse": float(np.linalg.norm(pt[9:12])),
                        }
                    )
        if variant == "trial":
            for row in rows:
                v = row["view"]
                i = row["i"]
                pose(env, m, a, c, np.clip(8 * (i + r.timing(t)[v]), 0, len(a) - 1))
                im = env.world.images(dual_arm=t == "sort", views=(v,))[v][:, :, ::-1]
                real = cv2.imread(str(frame(t, e, v, i)))
                uv = np.array(
                    [
                        target(x, row["role"] == "green", v == "front")[:2]
                        for x in (real, im)
                    ]
                )
                d = float(dist(uv[0] - uv[1]))
                row["errors"].append(round(d, 3) if np.isfinite(d) else None)
                assert cv2.imwrite(
                    str(DIR / row["file"]), im, [cv2.IMWRITE_JPEG_QUALITY, 90]
                )
    dest.write_text(json.dumps({"samples": rows, "loads": result}))
    print(t, e, flush=True)


def main():
    DIR.mkdir(exist_ok=True, parents=True)
    if len(sys.argv) > 1:
        t = sys.argv[1]
        env = replay.replay_env(t, int(sys.argv[2]), PROFILE, unified_calibration=True)
        try:
            for e in sys.argv[2:]:
                inspect(env, t, int(e))
        finally:
            env.close()
        return
    for t, l, h in [
        ("sort", 0, 49),
        ("sort", 49, 100),
        ("lift", 0, 50),
        ("stack", 0, 100),
    ]:
        eps = [
            e
            for e in range(l, h)
            if (MEDIA / f"{t}-{e}.json").exists()
            and not (DIR / f"{t}-{e}.json").exists()
        ]
        for i in range(0, len(eps), 6):
            subprocess.run(
                [
                    sys.executable,
                    "-m",
                    "scripts.phase4b.colliders",
                    t,
                    *map(str, eps[i : i + 6]),
                ],
                check=True,
            )


if __name__ == "__main__":
    main()
