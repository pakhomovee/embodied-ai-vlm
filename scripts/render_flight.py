"""Path trace a recorded TA free-camera take without the viewer overlay."""
import argparse
import json
import subprocess
import time
from pathlib import Path

import cv2
import numpy as np

from scripts.replay_ta_fixed import WALKTHROUGHS, replay_env
from so101.config import compose_run
from so101.simulator import fingers
from so101.simulator.cameras import look_at


def resample(rows, fps, smooth):
    data = np.asarray(rows, dtype=float)
    t = data[:, 0]
    if len(t) < 2 or t[0] != 0 or np.any(np.diff(t) <= 0) or not np.isfinite(data).all():
        raise ValueError("Expected a complete take with increasing timestamps")
    data[:, 4] = np.unwrap(data[:, 4])
    times = np.arange(0, t[-1], 1 / fps)
    path = np.column_stack([np.interp(times, t, col) for col in data[:, 1:].T])
    if smooth:
        radius = int(np.ceil(3 * fps * smooth))
        kernel = cv2.getGaussianKernel(2 * radius + 1, fps * smooth).ravel()
        padded = np.pad(path, ((radius, radius), (0, 0)), mode="edge")
        path = np.column_stack([np.convolve(col, kernel, "valid") for col in padded.T])
    return path


def pose(row):
    x, y, z, yaw, el = row
    eye = np.array([x, y, z])
    return look_at(eye, eye - [np.cos(yaw)*np.cos(el), np.sin(yaw)*np.cos(el), np.sin(el)])


def encode(env, path, args, rig):
    from scripts.reconstruct_lift import configure_renderer, lit_scene, rgb_frame_steps, scene_meshes, sensor

    cfg = compose_run("reconstruct_lift").renderer
    configure_renderer(cfg.backend)
    cfg.samples = args.samples
    width, height = args.height * 8 // 5, args.height
    world = env.world.scene
    camera = world.add_camera("Flight", width, height, np.deg2rad(45), 0.005, 5)
    world.update_render()
    meshes = scene_meshes(world, cfg, {c.body.entity.name for c in env.cubes.values()},
                          use_material_roughness=True)
    scene = lit_scene(meshes, cfg, cfg.rigs[rig])
    command = ["ffmpeg", "-loglevel", "error", "-n", "-f", "rawvideo", "-pix_fmt", "rgb24",
               "-s", f"{width}x{height}", "-r", str(args.fps), "-i", "-", "-c:v", "libx264",
               "-crf", "15", "-pix_fmt", "yuv420p", "-movflags", "+faststart", str(args.output)]
    previous = None
    start = time.monotonic()
    with subprocess.Popen(command, stdin=subprocess.PIPE) as writer:
        for i, row in enumerate(path, 1):
            if previous is None or not np.allclose(row, previous, rtol=0, atol=1e-9):
                camera.entity.pose = pose(row)
                world.update_render()
                steps = rgb_frame_steps(scene, sensor(camera), camera, None, cfg)
                rgb = next(frame for frame in steps if frame is not None)
                rgb = cv2.fastNlMeansDenoisingColored(rgb, None, cfg.denoise_strength, 4, 7, 17)
                previous = row
            writer.stdin.write(rgb.tobytes())
            if i == 1 or i % 10 == 0 or i == len(path):
                print(f"{i}/{len(path)} frames, {time.monotonic()-start:.1f}s elapsed", flush=True)
    if writer.returncode:
        raise subprocess.CalledProcessError(writer.returncode, command)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("take", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--station", choices=WALKTHROUGHS,
                        help="Use detailed station hardware and textures for a seeded take")
    parser.add_argument("--fps", type=int, default=24)
    parser.add_argument("--height", type=int, default=720)
    parser.add_argument("--samples", type=int, default=32)
    parser.add_argument("--smooth", type=float, default=0.075, help="Gaussian width in seconds, 0 disables")
    args = parser.parse_args()
    if args.output.exists() or args.output.suffix.lower() != ".mp4":
        parser.error("Choose a new .mp4 output path")
    if min(args.fps, args.height, args.samples) <= 0 or args.height % 10 or args.smooth < 0:
        parser.error("Use positive fps and samples, height divisible by 10 and nonnegative smoothing")
    with args.take.open() as stream:
        spec = json.loads(next(stream))["scene"]
        path = resample([json.loads(line) for line in stream], args.fps, args.smooth)
    if args.station and spec["walkthrough_pose"] and args.station != spec["setup"]:
        parser.error("A fitted walkthrough pose requires its original station")
    setup = args.station or spec["setup"]
    env = replay_env(spec["task"], None, setup, lighting=spec["lighting"],
                     fixed_wrists=spec.get("fixed_wrists", False))
    try:
        fingers.configure(env, spec["finger_model"])
        env.capture_images = False
        _, info = env.reset(seed=spec["seed"])
        if spec["walkthrough_pose"]:
            from so101.simulator.walkthrough import set_walkthrough_pose
            set_walkthrough_pose(env, spec["setup"])
        elif args.station:
            # Show the same printed faces as the station photographs, keeping
            # the seeded cube centers, yaw and articulated robot poses.
            from so101.simulator.walkthrough import set_cube_face

            objects = info["spawn"].get("objects", {"red": info["spawn"]})
            for role, cube in env.cubes.items():
                set_cube_face(cube, setup, role, cube.body.entity.pose.p, objects[role]["yaw_rad"])
        encode(env, path, args, "side" if spec["lighting"] == "side" else "overhead")
    finally:
        env.close()


if __name__ == "__main__":
    main()
