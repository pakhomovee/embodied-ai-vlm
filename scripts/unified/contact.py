"""Distance from loaded PhysX points to original triangle surfaces in mm."""

import json
from functools import lru_cache

import numpy as np

from scripts.lift_reset_path import ET, URDF, _origin
from scripts.paired_arm.common import PROFILE, replay

from .archive import OUT


@lru_cache(None)
def mesh(name):
    result = []
    link = ET.parse(URDF).find(f".//link[@name='{name}']")
    for c in link.findall("collision"):
        node = c.find("geometry/mesh")
        path = URDF.parent / node.get("filename")
        with path.open("rb") as f:
            if f.read(5) == b"solid":
                v = np.array(
                    [line.split()[1:] for line in f if b"vertex" in line], float
                )
            else:
                f.seek(84)
                v = np.fromfile(
                    f,
                    np.dtype([("n", "<3f4"), ("pts", "<f4", (3, 3)), ("attr", "<u2")]),
                )["pts"].reshape(-1, 3)
        T = _origin(c.find("origin"))
        v = (v * np.fromstring(node.get("scale", "1 1 1"), sep=" ") * 1000) @ T[
            :3, :3
        ].T + T[:3, 3]
        if path.name.startswith("Wrist_Cam"):
            v[:, 1] *= -1
        result.append(v.reshape(-1, 3, 3))
    return np.vstack(result)


def dot(a, b):
    return (a * b).sum(-1)


def distance(x, tri):
    a, b, c = tri.transpose(1, 0, 2)
    n = np.cross(b - a, c - a)
    nn = dot(n, n)
    inside = nn > 1e-14
    dist = np.inf
    for p, q in [(a, b), (b, c), (c, a)]:
        v = q - p
        inside &= dot(np.cross(v, x - p), n) >= 0
        residual = (
            x
            - p
            - v * np.clip(dot(x - p, v) / np.maximum(dot(v, v), 1e-16), 0, 1)[:, None]
        )
        dist = min(dist, dot(residual, residual).min())
    return float(
        np.sqrt(
            min(dist, np.min((dot(n, x - a)[inside] ** 2) / nn[inside], initial=np.inf))
        )
    )


def main():
    report = []
    for e in [1, 6, 51, 56, 61, 66]:
        env = replay.replay_env("sort", e, PROFILE, wrist_fit=True)
        try:
            path, jaw = replay.initialize(env, replay.cases(PROFILE)["sort", e])
            links = {l: s for s, d in env.drives.items() for l in d.arm.links}
            best = {}

            def record(
                t, targets, metrics, event, env=env, links=links, best=best, e=e
            ):
                if t % 24:
                    return
                for c in env.world.scene.get_contacts():
                    a, b = c.bodies
                    if {a.name, b.name} != {"gripper_link", "shoulder_link"} or links[
                        a
                    ] != links[b]:
                        continue
                    s = links[a]
                    for pt in c.points:
                        impulse = float(np.linalg.norm(pt.impulse))
                        if impulse < 0.0001 or impulse <= best.get(s, {}).get(
                            "impulse", 0
                        ):
                            continue
                        row = {
                            "episode": e,
                            "side": s,
                            "tick": t,
                            "impulse": impulse,
                            "separation": 1000 * float(pt.separation),
                        }
                        for link in (a, b):
                            T = link.entity.pose.to_transformation_matrix()
                            row[link.name] = (
                                (pt.position - T[:3, 3]) @ T[:3, :3] * 1000
                            ).tolist()
                        best[s] = row

            list(
                replay.replay_frames(
                    env, path, jaw, stop_at_terminal=False, observe_tick=record
                )
            )
            for row in best.values():
                for name in ["gripper_link", "shoulder_link"]:
                    row[name + "_mm"] = distance(np.array(row[name]), mesh(name))
                report.append(row)
        finally:
            env.close()
    (OUT / "contact.json").write_text(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
