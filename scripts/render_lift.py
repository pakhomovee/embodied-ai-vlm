"""Write the two simultaneous RGB observations for a seeded Lift scene."""

import argparse
from pathlib import Path

import cv2

from so101.simulator.lift import LiftScene
from so101.simulator.setup import compose_run


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--seed", type=int)
    parser.add_argument("--output", type=Path)
    parser.add_argument("overrides", nargs="*", help="Hydra overrides, e.g. seed=3")
    args = parser.parse_args()
    cfg = compose_run("render_lift", args.overrides)
    output = (args.output or Path(cfg.output)).resolve()
    output.mkdir(parents=True, exist_ok=True)
    lift = LiftScene(seed=cfg.seed if args.seed is None else args.seed, run=cfg)
    for _ in range(cfg.cube_settle_steps):
        lift.scene.step()
    for role, image in lift.images().items():
        path = output / f"{role}.png"
        if not cv2.imwrite(str(path), cv2.cvtColor(image, cv2.COLOR_RGB2BGR)):
            raise OSError(f"Could not write {path}")
        print(path)
    print("Cube base in scene coordinates (m):", lift.cube.pose.p)


if __name__ == "__main__":
    main()
