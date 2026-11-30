"""Burn CrafterCaption frame ranges into the original Gatherer 00000 episode."""
import hashlib
import os
import pickle
from collections import defaultdict
from pathlib import Path

import imageio.v2 as imageio
import numpy as np
from PIL import Image, ImageDraw, ImageFont

SCRIPT_DIR = Path(__file__).resolve().parent
FILES = [
    ("video_00000.mp4", "31d3dc7691a394cd9832f40ca73b763162d4dedbe3a8a8e20a2b84a7daad7684"),
    ("episode_00000.pkl", "9d5a0d867e4d016f2a21f38dc35cfc4ba655fa6cc3e269d43cfd8093995a9116"),
]


def source(name, digest):
    path = SCRIPT_DIR / name
    if not path.is_file():
        raise SystemExit(f"Missing {path}. Place {name} beside render_gatherer.py and run again.")
    if hashlib.sha256(path.read_bytes()).hexdigest() != digest:
        raise ValueError(f"Checksum mismatch for {name}")
    return path


def main():
    video, labels = [source(*row) for row in FILES]
    captions = pickle.loads(labels.read_bytes())  # Exact published bytes verified above.
    by_frame = defaultdict(list)
    for (start, end), caption, rule in captions:
        for frame in range(start, end):
            if caption not in by_frame[frame]:
                by_frame[frame].append(caption)
    font = ImageFont.load_default(size=23)
    row_height = 34
    panel = 32 + row_height * max(map(len, by_frame.values()))
    height = ((480 + panel + 15) // 16) * 16
    final = SCRIPT_DIR / "gatherer-00000-captioned.mp4"
    temp = final.with_suffix(".partial.mp4")
    frames = 0
    try:
        with imageio.get_reader(video, format="ffmpeg") as reader:
            fps = reader.get_meta_data()["fps"]
            with imageio.get_writer(temp, format="ffmpeg", fps=fps, codec="libx264", pixelformat="yuv420p") as writer:
                for i, pixels in enumerate(reader):
                    canvas = Image.new("RGB", (640, height), "#15191e")
                    scene = Image.fromarray(pixels).resize((480, 480), Image.Resampling.NEAREST)
                    canvas.paste(scene, (80, 0))
                    draw = ImageDraw.Draw(canvas)
                    for j, caption in enumerate(by_frame.get(i, ())):
                        draw.text((320, 496 + j * row_height), caption, font=font, fill="white", anchor="mt")
                    writer.append_data(np.asarray(canvas))
                    frames += 1
        if frames != 10001:
            raise ValueError(f"Expected 10001 frames, decoded {frames}")
        os.replace(temp, final)
    finally:
        temp.unlink(missing_ok=True)
    print(f"Created {final.resolve()} with {frames} frames and {len(captions)} caption segments")


if __name__ == "__main__":
    main()
