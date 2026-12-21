"""Register the dense scan via common phone camera centers and extract fixed scenery."""

import argparse
import json
import re
import subprocess
import tempfile
import zipfile
from pathlib import Path

import cv2
import numpy as np

from scripts.reconstruct_station import ROOT, STATIONS
from scripts.validate_station_scan import fit_similarity, read_model


def read_array(usd, field, dtype):
    match = re.search(
        r"^\s*\w+\[\] " + re.escape(field) + r" = \[(.*?)\]", usd, re.MULTILINE
    )
    return np.fromstring(
        match.group(1).translate(str.maketrans("(),", "   ")), sep=" ", dtype=dtype
    )


def register(directory, archive, destination):
    fit = json.loads((directory / "registration.json").read_text())
    poses, *_ = read_model(directory / "global/0")
    dense = json.loads(archive.with_suffix(".poses.json").read_text())
    centers, targets = [], []
    for frame, (rotation, t) in poses.items():
        name = f"{frame:05d}.jpg"
        if name in dense:
            centers.append(np.array(dense[name])[:3, 3])
            targets.append(
                (-rotation.T @ t) @ np.array(fit["rotation"]).T * fit["metres_per_unit"]
                + fit["translation"]
            )
    centers, targets = np.array(centers), np.array(targets)
    # Reject unrelated camera solutions by consensus before estimating metric scale.
    rng = np.random.default_rng(42)
    best = np.zeros(len(centers), bool)
    for _ in range(500):
        subset = rng.choice(len(centers), 3, replace=False)
        s, r, t = fit_similarity(centers[subset], targets[subset])
        ok = np.linalg.norm(s * centers @ r.T + t - targets, axis=1) < 0.025
        if ok.sum() > best.sum():
            best = ok
    if best.sum() < 8:
        raise ValueError(f"Only {best.sum()} common cameras agree within 25 mm")
    s, r, t = fit_similarity(centers[best], targets[best])
    usd = subprocess.check_output(["usdcat", str(archive)], text=True)
    if "xformOp:" in usd:
        raise ValueError("Dense export contains additional transforms")
    # Export an independently navigable metric package with the original 4K maps.
    matrix = np.eye(4)
    matrix[:3, :3] = s * r.T
    matrix[3, :3] = t
    literal = (
        "(" + ", ".join("(" + ", ".join(map(str, row)) + ")" for row in matrix) + ")"
    )
    header = '{\n    def Scope "Materials"'
    if header not in usd:
        raise ValueError("Unexpected Object Capture material scope")
    metric_usd = usd.replace('upAxis = "Y"', 'upAxis = "Z"').replace(
        header,
        "{\n    matrix4d xformOp:transform = "
        + literal
        + '\n    uniform token[] xformOpOrder = ["xformOp:transform"]\n    def Scope "Materials"',
        1,
    )
    with tempfile.TemporaryDirectory(dir=directory) as tmp:
        tmpdir = Path(tmp)
        with zipfile.ZipFile(archive) as source:
            for name in source.namelist():
                if name.endswith(".png"):
                    target = tmpdir / Path(name)
                    if not target.resolve().is_relative_to(tmpdir.resolve()):
                        raise ValueError("Invalid USD texture path")
                    target.parent.mkdir(parents=True, exist_ok=True)
                    target.write_bytes(source.read(name))
        (tmpdir / "station.usda").write_text(metric_usd)
        subprocess.run(
            ["usdcat", "station.usda", "-o", "station.usdc"], cwd=tmpdir, check=True
        )
        subprocess.run(
            ["usdzip", "--asset", "station.usdc", "station.usdz"],
            cwd=tmpdir,
            check=True,
        )
        (tmpdir / "station.usdz").replace(directory / "metric-scan.usdz")
    verts = read_array(usd, "points", float).reshape(-1, 3) @ r.T * s + t
    faces = read_array(usd, "faceVertexIndices", int).reshape(-1, 3)
    uv = read_array(usd, "primvars:st", float).reshape(-1, 2)
    uv_indices = read_array(usd, "primvars:st:indices", int).reshape(-1, 3)
    destination.mkdir(parents=True, exist_ok=True)
    with zipfile.ZipFile(archive) as z:
        (texture_name,) = [name for name in z.namelist() if name.endswith("_tex0.png")]
        texture = cv2.imdecode(
            np.frombuffer(z.read(texture_name), np.uint8), cv2.IMREAD_COLOR
        )
    cv2.imwrite(
        str(destination / "scan-color.jpg"), texture, [cv2.IMWRITE_JPEG_QUALITY, 94]
    )
    xyz = verts[faces]
    # The captured robot is stationary in the scan. Use only below-table surfaces
    # and scenery outside the arm mounting/work region for dynamic replays.
    x, y, z = xyz.transpose(2, 0, 1)
    fixed = (
        (z < -0.026).all(1)
        | (y < -0.045).all(1)
        | (y > 0.665).all(1)
        | (x < -0.10).all(1)
        | (x > 0.65).all(1)
    )
    fixed &= (np.abs(x) < 0.90).all(1) & (np.abs(y) < 1.10).all(1) & (z < 0.60).all(1)
    # Exclude table-plane fragments inside the existing top.
    fixed &= ~(
        ((x >= -0.01) & (x <= 0.61) & (y >= -0.61) & (y <= 0.61) & (abs(z) < 0.02)).any(
            1
        )
    )
    for target, keep in [
        (destination / "surroundings.obj", fixed),
        (destination / "whole-scan.obj", np.ones(len(faces), bool)),
    ]:
        used, corners = np.unique(faces[keep], return_inverse=True)
        tex, indices = np.unique(uv_indices[keep], return_inverse=True)
        with target.open("w") as stream:
            np.savetxt(stream, verts[used], fmt="v %.7f %.7f %.7f")
            np.savetxt(stream, uv[tex], fmt="vt %.6f %.6f")
            for triangle, coords in zip(
                corners.reshape(-1, 3) + 1, indices.reshape(-1, 3) + 1
            ):
                stream.write(
                    "f " + " ".join(f"{v}/{u}" for v, u in zip(triangle, coords)) + "\n"
                )
    err = np.linalg.norm(s * centers @ r.T + t - targets, axis=1)
    summary = {
        "common_cameras": len(centers),
        "inliers": int(best.sum()),
        "median_camera_error_mm": float(np.median(err) * 1000),
        "dense_metres_per_unit": float(s),
        "vertices": len(verts),
        "triangles": len(faces),
        "fixed_triangles": int(fixed.sum()),
        "texture_size": list(texture.shape[:2]),
        "world_bounds": [verts.min(0).tolist(), verts.max(0).tolist()],
    }
    (directory / "dense-registration.json").write_text(json.dumps(summary, indent=2))
    print(summary)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("station", choices=STATIONS)
    parser.add_argument("mesh", type=Path)
    args = parser.parse_args()
    register(
        ROOT / "runs/walkthroughs" / args.station,
        args.mesh,
        ROOT / "assets/stations" / args.station,
    )
