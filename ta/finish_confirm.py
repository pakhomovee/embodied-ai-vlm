"""Resume the seed-37/91 S0-S2 confirmation matrix and verify every result."""
import json
import os
from pathlib import Path
import subprocess
import sys
from types import SimpleNamespace

os.environ.setdefault("JAX_PLATFORMS", "cpu")

from checkpoint.night.settings import BASE, VARIANTS
from checkpoint.tasks import Action, Achievement, BlockType, decide
import numpy as np


def check_teacher():
    grid = np.full((64, 64), BlockType.STONE.value)
    state = SimpleNamespace(map=grid, mob_map=np.zeros_like(grid),
                            achievements=np.zeros(len(Achievement)),
                            inventory=SimpleNamespace(wood=3, wood_pickaxe=0, stone=0))
    for y, x in np.ndindex(grid.shape):
        if min(y, x, 63-y, 63-x) != 0:
            continue
        state.player_position = y, x
        for direction in (Action.LEFT, Action.RIGHT, Action.UP, Action.DOWN):
            state.player_direction = direction.value
            if decide(state, 0) != (1, Action.DO):
                raise ValueError(f"Incorrect boundary action at {(y, x, direction)}")
            spot = (63-y, x) if y in (0, 63) else (y, 63-x)
            grid[spot] = BlockType.GRASS.value
            if decide(state, 0) != (1, Action.DO):
                raise ValueError(f"Teacher wrapped to the opposite edge at {(y, x)}")
            grid[spot] = BlockType.STONE.value
            neighbor = y + (1 if y < 63 else -1), x
            grid[neighbor] = BlockType.CRAFTING_TABLE.value
            if decide(state, 0) != (2, Action.MAKE_WOOD_PICKAXE):
                raise ValueError(f"Teacher missed a neighboring table at {(y, x)}")
            grid[neighbor] = BlockType.STONE.value


def verify_results(folder, family, count):
    eligible = 0
    start = BASE[family] + 1000
    for seed in range(start, start+count):
        for variant in VARIANTS[family]:
            case = f"{family}-{seed}-{variant}"
            path = folder / (case + ".json")
            record = json.loads(path.read_text())
            if (record["id"], record["seed"]) != (case, seed):
                raise ValueError(f"Case identity mismatch in {path}")
            if record["eligible"]:
                if record["variant"] != variant or not 1 <= len(record["events"]) <= 128:
                    raise ValueError(f"Incomplete episode in {path}")
                eligible += 1
            elif not record.get("reason"):
                raise ValueError(f"Missing exclusion reason in {path}")
    return eligible


def main():
    root = Path(os.environ["RUN_ROOT"])
    check_teacher()
    jobs = []
    for seed in (37, 91):
        for arm in ("A", "B", "C", "C-pre"):
            actual = arm.split("-")[0]
            ck = root / str(seed) / actual / "local" / "state.pt"
            manifest = json.loads((ck.parent / "manifest.json").read_text())["config"]
            if not ck.is_file() or manifest["seed"] != seed or manifest["arm"] != actual or manifest["tiny"]:
                raise ValueError(f"Missing or unexpected pretrained checkpoint: {ck}")
            for family in ("S0", "S1", "S2"):
                jobs.append((seed, arm, ck, family))
    print("Teacher boundary checks and all six adapted checkpoint paths passed.", flush=True)
    failed = []
    for index, (seed, arm, ck, family) in enumerate(jobs, 1):
        folder = root / str(seed) / "confirm" / family / arm
        args = [sys.executable, "-m", "ta.eval", "live", "--state", str(ck), "--out", str(folder),
                "--family", family, "--split", "confirm", "--render", os.getenv("RENDER", "native")]
        if arm == "C-pre":
            args.append("--pre")
        print(f"[{index}/{len(jobs)}] {seed} {arm} {family}", flush=True)
        try:
            subprocess.run(args, check=True)
            count = 50 if family == "S0" else 20
            eligible = verify_results(folder, family, count)
            print(f"Verified {count * len(VARIANTS[family])} records ({eligible} eligible)", flush=True)
        except (subprocess.CalledProcessError, ValueError, KeyError, OSError) as exc:
            failed.append(f"{seed} {arm} {family}: {exc}")
            print(f"FAILED {failed[-1]}", flush=True)
    if failed:
        raise SystemExit("Incomplete confirmation groups:\n" + "\n".join(failed))
    for seed in ("37", "91"):
        subprocess.run([sys.executable, "-m", "ta.report", str(root/seed), "--out",
                        str(root/seed/"tables")], check=True)
    subprocess.run([sys.executable, "-m", "ta.report", str(root/"37"), str(root/"91"),
                    "--out", str(root/"comparison")], check=True)
    for name in ("native.csv", "episodes.csv", "fixed-state.csv", "timing.csv", "paired.csv"):
        if (root/"comparison"/name).stat().st_size == 0:
            raise ValueError(f"Empty comparison table: {name}")
    print("Verified 1,360 episode or exclusion records and completed the combined report.", flush=True)


if __name__ == "__main__":
    main()
