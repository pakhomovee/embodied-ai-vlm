"""Render the first recorded episode from its pre-action PNGs and final frame."""
import argparse
import json
from pathlib import Path
from PIL import Image, ImageDraw

def replay(folder):
    turns = [json.loads(line) for line in (folder / "turns.jsonl").read_text().splitlines()]
    seed = turns[0]["seed"]
    labels = [(f"turn_{row['turn']:03d}.png", f"Turn {row['turn']}  {row['action'] or row['status']}")
              for row in turns if row["seed"] == seed]
    labels.append(("final.png", "End"))
    frames = []
    for name, label in labels:
        with Image.open(folder / name) as image:
            canvas = Image.new("RGB", (252, 276))
            canvas.paste(image.resize((252, 252), Image.Resampling.NEAREST))
            ImageDraw.Draw(canvas).text((5, 256), f"Seed {seed}    {label}", fill="white")
            frames.append(canvas)
    frames[0].save(folder / "replay.gif", save_all=True, append_images=frames[1:],
                   duration=350, loop=0)

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder", type=Path)
    replay(parser.parse_args().folder)
