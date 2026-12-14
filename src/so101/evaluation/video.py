"""Encode a checkpoint rollout from the operator's third-person camera."""

from contextlib import contextmanager
from pathlib import Path
from shutil import which
from subprocess import PIPE, Popen
from tempfile import TemporaryDirectory

import cv2
import numpy as np

from so101.simulator.cameras import Orbit


@contextmanager
def overview_video(env, seed, path):
    ffmpeg = which("ffmpeg")
    if ffmpeg is None:
        raise RuntimeError("Install FFmpeg to record third-person video")

    width, height, footer = 768, 432, 56
    scene = env.world.scene
    view = env.config.operator_view
    camera = scene.add_camera("Policy overview", width, height, np.deg2rad(view.fovy_deg),
                              env.world.front.near, env.world.front.far)
    camera.entity.pose = Orbit(view).pose()
    scene.update_render()

    path.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=path.parent) as directory:
        staged = Path(directory) / path.name
        command = [ffmpeg, "-nostdin", "-loglevel", "error", "-f", "rawvideo", "-pixel_format", "rgb24",
                   "-video_size", f"{width}x{height + footer}", "-framerate", str(env.config.control_hz),
                   "-i", "pipe:0", "-c:v", "libx264", "-preset", "fast", "-crf", "22", "-pix_fmt", "yuv420p",
                   "-movflags", "+faststart", str(staged)]
        with Popen(command, stdin=PIPE) as encoder:
            def capture(obs, info):
                # Reset and step already synchronize the renderer for the policy cameras.
                camera.take_picture()
                color = camera.get_picture("Color")[:, :, :3]
                rgb = (color.clip(0, 1) * 255).astype(np.uint8)
                frame = cv2.copyMakeBorder(rgb, 0, footer, 0, 0, cv2.BORDER_CONSTANT)
                elapsed = env.physics_ticks / env.station.scene.physics_hz
                status = info.get("reason") or ("reset" if env.steps == 0 else "running")
                header = f"{env.task.title()}  |  Seed {seed}  |  Step {env.steps}  |  {elapsed:.2f} s  |  {status}"
                cap = info.get("specimen") == "shampoo_cap"
                if env.task == "lift":
                    progress = f"{'Cap' if cap else 'Cube'} clearance {100 * info['bottom_height_m']:.1f} cm"
                else:
                    progress = f"Cube offset {1000 * info['center_offset_m']:.0f} mm"
                grasp = "grasped" if info["grasped"] else f"{len(info['contact_jaws'])}/2 jaws on {'cap' if cap else 'red'}"
                opening = f"Gripper {obs['state']['right_arm'][-1]:.0f}% open"
                if "applied_action" in info:
                    opening += f" (target {info['applied_action'][-1]:.0f}%)"
                details = f"{progress}  |  {grasp}  |  {opening}"
                for y, line in ((height + 20, header), (height + 44, details)):
                    cv2.putText(frame, line, (12, y), cv2.FONT_HERSHEY_SIMPLEX, .5, (245, 245, 245), 1,
                                cv2.LINE_AA)
                encoder.stdin.write(frame.tobytes())

            yield capture
            encoder.stdin.close()
            if encoder.wait():
                raise RuntimeError(f"FFmpeg failed to encode {path}")
        staged.replace(path)
