"""Known-pose RGB tests for the native adapter, including modeled occlusion."""

import json
import os
import subprocess

import cv2
import numpy as np

from .replay import BOX, CENTER, FACES, OUT, SIZE, pack, pose, r, write_obj


def camera_at(eye, target):
    forward = target - eye
    forward /= np.linalg.norm(forward)
    right = np.cross(forward, [0, 0, 1])
    right /= np.linalg.norm(right)
    down = np.cross(forward, right)
    return pose(np.column_stack([right, down, forward]), eye)


def draw(camera, focal, cube, blocker, occluded):
    objects = [(BOX * 0.015, cube, (37, 168, 42))]
    if occluded:
        objects.append((BOX * [0.005, 0.026, 0.014], blocker, (242, 240, 235)))
    image = np.full((SIZE[1], SIZE[0], 3), 190, np.uint8)
    patches = []
    for vertices, transform, color in objects:
        xyz = vertices @ transform[:, :3].T + transform[:, 3]
        local = (xyz - camera[:, 3]) @ camera[:, :3]
        uv = local[:, :2] * focal / local[:, 2:] + CENTER
        for index, face in enumerate(FACES):
            patches.append(
                (
                    float(local[list(face), 2].mean()),
                    uv[list(face)],
                    tuple(int(k * (0.87 + index * 0.026)) for k in color),
                )
            )
    for _, polygon, color in sorted(patches, key=lambda x: -x[0]):
        cv2.fillConvexPoly(image, polygon.round().astype(np.int32), color, cv2.LINE_AA)
    return image


def run(binary):
    dest = OUT / "synthetic"
    dest.mkdir(exist_ok=True)
    write_obj(dest / "blocker.obj", BOX * [0.005, 0.026, 0.014], FACES)
    cases = []
    rng = np.random.default_rng(42)
    with (dest / "frames.txt").open("w") as stream:
        for index in range(24):
            occluded = index >= 12
            center = np.array([-0.018 + 0.003 * (index % 12), 0.006, 0.045])
            turn = r.rot(np.array([0.13, -0.09, index * 0.045]))
            truth = pose(turn, center)
            seed = pose(
                r.rot(rng.normal(0, 0.04, 3)) @ turn, center + rng.normal(0, 0.002, 3)
            )
            blocker = pose(np.eye(3), center + [0.011, 0, 0.033])
            for model_occlusion in [False, True] if occluded else [False]:
                cases.append((occluded, model_occlusion, truth, seed))
                stream.write(f"{len(cases) - 1} 2 {int(model_occlusion)}\n")
                pack(stream, seed)
                for view, (eye, focal) in enumerate(
                    [
                        (np.array([0.05, -0.13, 0.43]), 570),
                        (np.array([-0.012 * (index % 5), -0.12, 0.14]), 960),
                    ]
                ):
                    camera = camera_at(eye, center)
                    image = draw(camera, focal, truth, blocker, occluded)
                    image_file = dest / f"{index}-{view}.png"
                    if not cv2.imwrite(str(image_file), image):
                        raise OSError(image_file)
                    stream.write(
                        f"{json.dumps(str(image_file))} {focal} {focal} 320 240 640 480 0 0 0\n"
                    )
                    pack(stream, camera)
                    pack(stream, blocker if occluded else pose(np.eye(3), [2, 2, 2]))
                    pack(stream, pose(np.eye(3), [2, 2, 2]))
    subprocess.run(
        [
            binary,
            OUT / "cube.obj",
            dest / "blocker.obj",
            dest / "blocker.obj",
            OUT / "region.bin",
            dest / "frames.txt",
            dest / "results.txt",
        ],
        check=True,
        env={**os.environ, "OMP_NUM_THREADS": "1"},
    )
    rows = []
    for result, (occluded, model_occlusion, truth, seed) in zip(
        np.loadtxt(dest / "results.txt"), cases, strict=True
    ):
        after = result[2:].reshape(3, 4)
        rows.append(
            {
                "occluded": occluded,
                "model_occlusion": model_occlusion,
                "seed_mm": float(np.linalg.norm(seed[:, 3] - truth[:, 3]) * 1000),
                "m3t_mm": float(np.linalg.norm(after[:, 3] - truth[:, 3]) * 1000),
                "seed_deg": float(np.rad2deg(r.angle(seed[:, :3].T @ truth[:, :3]))),
                "m3t_deg": float(np.rad2deg(r.angle(after[:, :3].T @ truth[:, :3]))),
            }
        )
    (dest / "metrics.json").write_text(json.dumps(rows, indent=2))


if __name__ == "__main__":
    run(OUT / "build" / "sort_m3t")
