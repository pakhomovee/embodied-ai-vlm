"""Render archived Lift 1 alongside a contact-driven SO-101 replay at 30 Hz."""

import subprocess
from pathlib import Path
from tempfile import TemporaryDirectory

import cv2
import numpy as np
from PIL import Image, ImageDraw

from scripts import replay_ta_fixed as replay
from scripts.camera_pairs import font
from scripts.preview_follower import look_at
from scripts.verify_ta_cameras import recording
from scripts.view_ta import render

OUT = Path("output/so101-detail")
SETUP = "station_8490"
EPISODE = 1
MINT = "#70e3c2"
GOLD = "#ffca7b"
INK = "#101820"
WHITE = "#f1f5f8"
GRAY = "#b4c3cf"


def capture(folder):
    env = replay.replay_env("lift", EPISODE, SETUP)
    heights, held = [], []
    try:
        row = replay.cases(SETUP)["lift", EPISODE]
        path, requests = replay.initialize(env, row)
        steps = replay.replay_frames(env, path, requests, stop_at_terminal=False)
        world = env.world
        eye = world.scene.add_camera("Side", 1280, 1440, .75, .005, 3)
        pose = look_at(world.right.root_pose.p + [.11, 0, .123], [.29, .43, .20])
        for t in range(len(path)):
            if t:
                next(steps)
            metrics, _ = env.measure()
            heights.append(metrics["bottom_height_m"] * 1000)
            held.append(metrics["grasped"])
            sim = world.images()
            side = render(world, eye, pose, "free", world.scene)
            np.save(folder / f"{t}.npy", np.vstack([sim["front"], sim["wrist"], side]))
        return np.array(heights), np.array(held), env.config.height_m * 1000
    finally:
        env.close()


def main():
    OUT.mkdir(exist_ok=True, parents=True)
    movie = OUT / "lift-comparison.mp4"
    small, label, title = font(19), font(23, True), font(29, True)
    with TemporaryDirectory() as tmp:
        folder = Path(tmp)
        heights, held, threshold = capture(folder)
        n = len(heights)
        grasp = int(np.flatnonzero(held)[0])
        lifted = int(np.flatnonzero(held & (heights >= threshold))[0])
        peak = int(heights.argmax())
        print(f"{n} frames, grasp {grasp}, lift {lifted}, peak {heights[peak]:.1f} mm at {peak}")
        real = {view: recording("lift", EPISODE, view, range(n), n)
                for view in ("front", "wrist")}
        cmd = ["ffmpeg", "-loglevel", "error", "-y", "-f", "rawvideo", "-pix_fmt",
               "rgb24", "-s", "1920x1080", "-r", "30", "-i", "-", "-c:v",
               "libx264", "-crf", "16", "-preset", "veryfast", "-pix_fmt", "yuv420p",
               "-movflags", "+faststart", str(movie)]
        with subprocess.Popen(cmd, stdin=subprocess.PIPE) as writer:
            for slow, frames in [(False, range(n)), (True, range(max(0, grasp-34), min(n, lifted+21)))]:
                for t in frames:
                    sim = np.load(folder / f"{t}.npy")
                    page = Image.new("RGB", (1920, 1080), INK)
                    draw = ImageDraw.Draw(page)
                    for x, name, color in [(0, "REAL", MINT), (640, "SIM", GOLD)]:
                        for i, view in enumerate(("front", "wrist")):
                            y = i * 536
                            frame = real[view][t][:, :, ::-1] if x == 0 else sim[i*480:(i+1)*480]
                            text = "Wrist" if i else "Overhead"
                            if slow and not i:
                                frame = cv2.resize(frame[36:276, :320], (640, 480), interpolation=cv2.INTER_CUBIC)
                                text += "   /   2× crop"
                            draw.text((x+21, y+14), name, color, label)
                            draw.text((x+109, y+14), text, WHITE, label)
                            page.paste(Image.fromarray(frame), (x, y+56))
                    draw.line((639, 0, 639, 1072), INK, 2)
                    draw.line((1279, 0, 1279, 1072), INK, 2)
                    draw.text((1304, 14), "SIM", GOLD, label)
                    draw.text((1370, 14), "SO-101   /   Lift 01", WHITE, label)
                    draw.text((1894, 17), "0.25× replay" if slow else "1× speed", MINT, small, anchor="ra")
                    page.paste(Image.fromarray(sim[960:]), (1281, 56))
                    draw.text((1306, 796), "Simulated cube clearance", GRAY, label)
                    draw.text((1892, 790), f"{max(0, heights[t]):.0f} mm", GOLD, title, anchor="ra")
                    xy = [(1308+582*j/(n-1), 985-max(0,h)*1.45) for j,h in enumerate(heights)]
                    line = 985-threshold*1.45
                    draw.line((1308, line, 1890, line), "#627180", 2)
                    draw.text((1308, line-26), f"{threshold:g} mm target", GRAY, small)
                    draw.line(xy, "#46535e", 3)
                    draw.line(xy[:t+1], GOLD, 4)
                    x, y = xy[t]
                    draw.ellipse((x-6,y-6,x+6,y+6), GOLD)
                    state = "Lifted" if held[t] and heights[t]>=threshold else "Grasped" if held[t] else "Approach"
                    draw.text((1306, 1018), state, MINT, label)
                    draw.text((1892, 1020), f"Frame {t:03d}    /    {t/30:.2f} s", WHITE, small, anchor="ra")
                    if not slow and t in (grasp, lifted):
                        page.save(OUT / ("grasp.png" if t == grasp else "lift.png"))
                    writer.stdin.write(page.tobytes() * (4 if slow else 1))
        if writer.returncode:
            raise RuntimeError("Video encoding failed")


if __name__ == "__main__":
    main()
