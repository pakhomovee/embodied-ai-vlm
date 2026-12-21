"""Lossless tick checkpoints to columnar SI tables. Keep point events separate."""

import json

import duckdb
import numpy as np

from scripts.geometry_fit import fk
from scripts.phase4.physics import OUT, PROFILE, TICKS, replay
from scripts.phase4.reconstruct import cfg, matrix, quat


def save(dest, groups):
    arrays = []
    for group in groups:
        columns = []
        for name, values in group.items():
            a = np.asarray(values)
            if a.ndim == 1:
                columns.append(name)
            else:
                columns.extend(f"{name}_{i}" for i in range(a.shape[1]))
        arrays.append(np.column_stack(tuple(group.values())).astype(np.float32))
    data = np.ascontiguousarray(np.vstack(arrays).T)
    assert len(columns) == len(data)
    q = ",".join(f'column{i} as "{name}"' for i, name in enumerate(columns))
    db.execute(
        f"copy (select {q} from data) to '{dest}' (format parquet,compression zstd)"
    )


def series(t, e, p, role, idx):
    return {
        "task_id": idx * 0 + ["lift", "stack", "sort"].index(t),
        "episode": idx * 0 + e,
        "profile": idx * 0 + int(p == "3b"),
        "role_id": idx * 0 + int(role in ("green", "left")),
        "tick": idx,
        "time_s": idx / 240,
    }


def ticks(t, e, p, variant="base", *, directory=TICKS):
    with np.load(directory / f"{t}-{e}-{p}-{variant}.npz") as f:
        meta = json.loads(str(f["meta"]))
        cube, arm, pts, path = [f[k] for k in ("cube", "arm", "points", "path")]
    n = len(cube)
    idx = np.arange(n)
    out = {k: [] for k in ("simulation_ticks", "robot", "contacts")}
    tools = []
    for j, s in enumerate(meta["sides"]):
        a = arm[:, j]
        ref = np.stack([np.interp(idx, idx[::8], col) for col in path[:, j].T], 1)
        gp = a[:, 18:21]
        R = matrix(a[:, 21:])
        model = cfg(t, "wrist_fit" if p != "3a" else "demo_motion")["arm"]["ta"][s]
        pos, axes = fk(np.rad2deg(ref[:, :5]) - model["joint_delta_deg"], s, model)
        limits = meta["jaw_limits"][j]
        tools.append((gp, R))
        out["robot"].append(
            dict(
                **series(t, e, p, s, idx),
                recorded_rad=ref,
                joint_rad=a[:, :6],
                joint_rad_s=a[:, 6:12],
                drive_rad=a[:, 12:18],
                error_rad=a[:, :6] - ref,
                jaw_pct=(a[:, 5] - limits[0]) * 100 / (limits[1] - limits[0]),
                gripper_pose=a[:, 18:],
                gripper_error_m=np.linalg.norm(gp - pos / 1000, axis=1),
                gripper_error_rad=np.arccos(
                    np.clip(((R * axes).sum((1, 2)) - 1) / 2, -1, 1)
                ),
            )
        )
    ix = pts[:, 0].astype(int)
    obj = pts[:, 1].astype(int)
    normal = pts[:, 6:9]
    impulse = pts[:, 9:12]
    component = (impulse * normal).sum(1)
    co = cube[ix, obj]
    v = (
        co[:, 7:10]
        + np.cross(co[:, 10:13], pts[:, 3:6] - co[:, :3])
        - pts[:, 16:19]
        - np.cross(pts[:, 19:22], pts[:, 3:6] - pts[:, 13:16])
    )
    out["contacts"].append(
        dict(
            **series(t, e, p, "red", ix),
            cube_id=obj,
            other_id=pts[:, 2],
            point_m=pts[:, 3:6],
            normal=normal,
            impulse_ns=impulse,
            normal_ns=abs(component),
            tangent_ns=np.linalg.norm(impulse - component[:, None] * normal, axis=1),
            separation_m=pts[:, 12],
            relative_velocity_m_s=v,
        )
    )
    out["contacts"][0].pop("role_id")
    for j, r in enumerate(meta["roles"]):
        c = cube[:, j]
        R = matrix(c[:, 3:7])
        m = meta["mass"][j]
        vel = c[:, 7:10]
        energy = 0.5 * m * (vel**2).sum(1) + 0.5 * meta["inertia"][j][0] * (
            c[:, 10:13] ** 2
        ).sum(1)
        mech = energy + m * 9.81 * c[:, 2]
        choose = obj == j
        gap = np.full(n, np.inf)
        np.minimum.at(gap, ix[choose], pts[choose, 12])
        loaded = (
            np.bincount(ix[choose], weights=abs(component[choose]), minlength=n) > 1e-8
        )
        support = np.zeros(n)
        sup = choose & (normal[:, 2] > 0.9) & (pts[:, 12] <= 1e-5)
        np.maximum.at(support, ix[sup], pts[sup, 2] + 1)
        deep = np.convolve((gap < -0.002).astype(int), np.ones(7), "full")[:n] >= 7
        recent = loaded | np.r_[False, loaded[:-1]]
        badgravity = (
            ~recent
            & (
                np.linalg.norm(
                    np.diff(vel, axis=0, prepend=vel[:1]) * 240 + [0, 0, 9.81], axis=1
                )
                > 2
            )
            & (idx > 0)
        )
        free_gain = (np.diff(mech, prepend=mech[0]) > 0.0001) & ~recent
        rotation = np.r_[
            np.zeros(8),
            2 * np.arccos(np.clip(abs((c[8:, 3:7] * c[:-8, 3:7]).sum(1)), 0, 1)),
        ]
        finite = np.isfinite(c).all(1) & np.isfinite(arm).all((1, 2))
        finite[ix[choose & ~np.isfinite(pts).all(1)]] = False
        rel = {}
        for s in ("right", "left"):
            arr = np.full((n, 7), np.nan)
            grasp = np.zeros(n)
            if s in meta["sides"]:
                k = meta["sides"].index(s)
                gp, G = tools[k]
                arr = np.c_[
                    np.einsum("ni,nij->nj", c[:, :3] - gp, G),
                    quat(G.transpose(0, 2, 1) @ R),
                ]
                grasp = c[:, 16 + k]
            rel[s + "_relative"] = arr
            rel[s + "_grasp"] = grasp
        flags = ~finite + 0  # bit assignments documented in report
        flags = (
            flags
            + 2 * (c[:, 13] < -0.003)
            + 4 * deep
            + 8 * badgravity
            + 16 * (rotation > np.pi / 4)
            + 32 * free_gain
            + 64 * ((c[:, 16:].max(1) > 0) & ~loaded)
        )
        out["simulation_ticks"].append(
            dict(
                **series(t, e, p, r, idx),
                pose=c[:, :7],
                velocity_m_s=vel,
                omega_rad_s=c[:, 10:13],
                low_m=c[:, 13],
                high_m=c[:, 14],
                contacts=c[:, 15],
                support_id_plus_one=support,
                kinetic_j=energy,
                mechanical_j=mech,
                roll_8ticks_rad=rotation,
                flags=flags,
                **rel,
            )
        )
    return out, meta


def combine(name, paths, folder=OUT):
    dest = folder / f"{name}.parquet"
    tmp = dest.with_suffix(".partial")
    db.execute(
        f"copy (select * from read_parquet({[str(p) for p in paths]})) to '{tmp}' (format parquet,compression zstd)"
    )
    tmp.replace(dest)


def main(action=False):
    folder = OUT / "action_proxy" if action else OUT
    folder.mkdir(exist_ok=True)
    directory = folder / "column_batches"
    directory.mkdir(exist_ok=True)
    jobs = [
        (t, e, p)
        for p in (["3b"] if action else ["3b", "3a"])
        for t, e in replay.cases(PROFILE)
    ]
    names = ["simulation_ticks", "robot", "contacts"]
    files = {name: [] for name in names}
    for i in range(0, len(jobs), 10):
        for name in names:
            files[name].append(directory / f"{name}-{i}.parquet")
        marker = directory / f"{i}.json"
        if marker.exists():
            continue
        groups = {name: [] for name in names}
        manifest = []
        for key in jobs[i : i + 10]:
            data, meta = ticks(*key, "action" if action else "base")
            manifest.append(meta)
            for name in names:
                groups[name] += data[name]
        for name in names:
            save(files[name][-1], groups[name])
        marker.write_text(json.dumps(manifest))
        print(i, flush=True)
    for name in names:
        combine(name, files[name], folder)
    (folder / "nominal.json").write_text(
        json.dumps(
            [m for f in directory.glob("*.json") for m in json.loads(f.read_text())]
        )
    )


db = duckdb.connect(config={"threads": 2, "memory_limit": "450MB"})
if __name__ == "__main__":
    import sys

    main("--action" in sys.argv)
