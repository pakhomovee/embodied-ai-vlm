"""Path trace the mounted sensors and save synchronous real / simulation pairs."""

import argparse
import json
import subprocess
import sys

import cv2
import numpy as np

from scripts import replay_ta_fixed as replay
from scripts.reconstruct_lift import (
    configure_renderer,
    lit_scene,
    rgb_frame_steps,
    scene_meshes,
    sensor,
)
from scripts.verify_ta_cameras import recording, sample_times
from so101.config import compose_run
from so101.simulator.wrist import focus_by_depth, near_focus


def trace_scene(env, settings, rig):
    world = env.world
    world.scene.update_render()
    meshes = scene_meshes(
        world.scene,
        settings,
        {c.body.entity.name for c in env.cubes.values()},
        use_material_roughness=True,
    )
    return lit_scene(meshes, settings, settings.rigs[rig])


def sensor_steps(env, view, settings, rig, scene=None):
    """Render from the mounted transform. Do not modify the camera entity."""
    world = env.world
    if scene is None:
        scene = trace_scene(env, settings, rig)
    front = view == "front"
    side = "left" if view == "left_wrist" else "right"
    camera = (
        world.front if front else (world.left_wrist if side == "left" else world.wrist)
    )
    grid = world.front_map if front else world.wrist_maps.get(side)
    for rgb in rgb_frame_steps(scene, sensor(camera), camera, grid, settings):
        if rgb is None:
            yield None
            continue
        if front:
            # Suppress Monte Carlo noise before the nonlinear camera curve.
            clean = cv2.bilateralFilter(rgb, 7, 30, 2)
            clean = cv2.fastNlMeansDenoisingColored(clean, None, 6, 6, 5, 13)
            yield cv2.LUT(
                clean,
                np.interp(np.arange(256), [0, 53, 183, 255], [0, 38, 199, 250]).astype(
                    "uint8"
                ),
            )
        else:
            # Meter the bright tail of the rendered frame and deepen chroma
            # in shadows. The raster depth buffer drives the same focus model.
            level = np.percentile(rgb[::6, ::6].mean(2), 92)
            gain = np.clip(226 / max(level, 1), 0.85, 1.65)
            x = rgb.astype(np.float32)
            x += 0.30 * (x - x.mean(2, keepdims=True))
            exposed = np.clip((x - 18) * gain + 12, 0, 255).astype("uint8")
            camera.take_picture()
            depth = -camera.get_picture("Position")[:, :, 2]
            if grid is not None:
                depth = cv2.remap(depth, grid, None, cv2.INTER_NEAREST)
            cal = world.wrist_calibration
            sigma = cal[side].near_sigma_px * camera.height / 480 if cal else 0
            if side in world.response:
                yield focus_by_depth(exposed, depth, sigma, world.response[side])
            else:
                yield near_focus(exposed, depth, sigma)


def pairs(profile, task, ep, settings):
    env = replay.replay_env(task, ep, profile)
    out = replay.ROOT / "runs/walkthroughs" / profile
    try:
        path, requests = replay.initialize(env, replay.cases(profile)[task, ep])
        steps = replay.replay_frames(env, path, requests, stop_at_terminal=False)
        data = replay.archive(task)
        times = sample_times(
            np.stack(data["observation.state"][data["episode_index"] == ep])
        )
        selected = [0, times[2]] + ([times[7]] if task == "sort" else [])
        views = (
            ["front", "right_wrist", "left_wrist"]
            if task == "sort"
            else ["front", "wrist"]
        )
        reference = {v: recording(task, ep, v, selected, len(path)) for v in views}
        sheets = {"sensor": [], "traced": []}
        stats = []
        for t in range(max(selected) + 1):
            if t:
                next(steps)
            if t not in selected:
                continue
            fast = env.world.images(dual_arm=task == "sort")
            scene = trace_scene(env, settings, "overhead")
            trace = {
                v: next(
                    frame
                    for frame in sensor_steps(env, v, settings, "overhead", scene)
                    if frame is not None
                )
                for v in views
            }
            del scene
            for name, rendered in [("sensor", fast), ("traced", trace)]:
                tiles = []
                for v in views:
                    real = reference[v][t]
                    sim = rendered[v][:, :, ::-1]
                    tiles.append(np.hstack([real, sim]))
                    error = cv2.absdiff(real, sim).mean(2)
                    stats.append(
                        {
                            "frame": t,
                            "mode": name,
                            "view": v,
                            "mae": error.mean(),
                            "column90": float(np.percentile(error.mean(0), 90)),
                        }
                    )
                sheets[name].append(np.vstack(tiles))
            print(profile, task, ep, t, flush=True)
        for name, images in sheets.items():
            (out / name).mkdir(exist_ok=True, parents=True)
            dest = out / name / f"{task}-{ep}-views.jpg"
            if not cv2.imwrite(
                str(dest), np.hstack(images), [cv2.IMWRITE_JPEG_QUALITY, 98]
            ):
                raise OSError(dest)
        (out / "traced" / f"{task}-{ep}.json").write_text(
            json.dumps(stats, indent=2) + "\n"
        )
    finally:
        env.close()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--samples", type=int, default=64)
    parser.add_argument("--setup", choices=replay.WALKTHROUGHS)
    parser.add_argument(
        "--example", choices=["sort-43", "sort-68", "lift-0", "stack-13"]
    )
    args = parser.parse_args()
    if args.example and args.setup:
        settings = compose_run("reconstruct_lift").renderer
        configure_renderer(settings.backend)
        settings.samples = args.samples
        task, ep = args.example.split("-")
        pairs(args.setup, task, int(ep), settings)
    else:
        # Keep graphics allocations bounded across scenes on Metal.
        for profile in [args.setup] if args.setup else replay.WALKTHROUGHS:
            for example in (
                [args.example]
                if args.example
                else ["sort-43", "sort-68", "lift-0", "stack-13"]
            ):
                subprocess.run(
                    [
                        sys.executable,
                        "-m",
                        "scripts.render_sensor_pairs",
                        "--samples",
                        str(args.samples),
                        "--setup",
                        profile,
                        "--example",
                        example,
                    ],
                    check=True,
                )
