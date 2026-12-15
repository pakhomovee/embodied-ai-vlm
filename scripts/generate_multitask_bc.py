"""Generate full-rate expert episodes. Rerun with the same output to resume."""
import argparse
import hashlib
import json
import os
import shutil
import time
import zlib
from concurrent.futures import ProcessPoolExecutor, as_completed
from multiprocessing import get_context
from pathlib import Path

for variable in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ[variable] = "1"

import cv2
import numpy as np
import sapien
from omegaconf import OmegaConf

from so101.actuator.targets import JointTargets
from so101.config import compose_run
from so101.data.domain import FRONT_MODEL, PROFILES, RANGES_VERSION
from so101.data.expert_bc import EXPERTS, SIZE, record
from so101.evaluation.rollouts import composed_config, make_env

TASKS = ("lift", "stack", "sort")


def jobs(count, start):
    flags = {}
    for j, task in enumerate(TASKS):
        flags[task] = [np.random.default_rng([start, j, k]).permutation(count) < count // 4
                       for k in (410, 411)]
    for i in range(count):
        for j, task in enumerate(TASKS):
            yield task, i, start + j * 100_000 + i, *(bool(x[i]) for x in flags[task])


def init(folder, target_cfg, profile="sim2real"):
    global root, targets, environments, domain_profile, render_context
    render_context = sapien.render.RenderSystem()
    domain_profile = profile
    cv2.setNumThreads(1)
    root = folder
    targets = JointTargets(**target_cfg)
    environments = {}


def check(meta, data, rgb, targets):
    n = meta["steps"]
    if rgb.shape != (n, len(meta["views"]), 3, *SIZE[::-1]) or rgb.dtype != np.uint8:
        raise ValueError("Invalid frames")
    if np.min(rgb[0].std(axis=(1, 2, 3))) <= 2 or not data["visible"][:, 0].any():
        raise ValueError("Missing images or object labels")
    if not np.array_equal(data["previous_close"][1:], data["close_intents"][:-1]):
        raise ValueError("Gripper history is offset")
    for key in ("actions", "states"):
        u, q = data[key], data["physical_"+key]
        clean = u[:, :, :5].astype(np.float64)
        if key == "states":
            clean -= data["joint_noise"]
        if not np.allclose(clean*data["a"]+data["b"], q[:, :, :5], atol=3e-5, rtol=0):
            raise ValueError("Calibration mismatch")
        bias = meta["domain"].get("jaw_bias_pct", {}) if key == "states" else {}
        jaw = q[:, :, 5]
        if bias:
            jaw = np.clip(jaw + [bias[s] for s in meta["arms"]], 0, 100)
        if not np.allclose(jaw, u[:, :, 5], atol=1e-5, rtol=0):
            raise ValueError("Gripper feedback mismatch")
    a = data["actions"]
    initial = data["initial_command"][None]
    delta = np.diff(a, axis=0, prepend=initial)
    if (np.any(a < targets.lower-3e-5) or np.any(a > targets.upper+3e-5)
            or np.any(abs(delta) > targets.slew+3e-5)):
        raise ValueError("Infeasible reported action")
    if not all(np.isfinite(v).all() for v in data.values() if v.dtype.kind == "f"):
        raise ValueError("Nonfinite labels")


def collect(job):
    task, index, seed, nominal_joints, nominal_visuals = job
    path = root / task / f"{index:04d}.npz"
    if path.exists():
        with np.load(path) as f:
            row = json.loads(str(f["row"]))
            if hashlib.sha256(f["delta"]).hexdigest() != row["sha256"]:
                raise ValueError(f"Damaged RGB payload in {path}")
            return row
    if shutil.disk_usage(root).free < 10 * 2**30:
        raise RuntimeError("Less than 10 GiB free")
    if task not in environments:
        env = make_env(task)
        environments[task] = env, env.config
    env, base = environments[task]
    rejected = []
    for retry in range(10):
        actual = seed + retry * 10_000
        try:
            row, data, rgb = record(env, base, targets, actual, nominal_joints, nominal_visuals, profile=domain_profile)
        except RuntimeError as exc:
            if not str(exc).startswith("No separated, table-supported placement"):
                raise
            rejected.append([actual, "placement"])
            continue
        finally:
            env.close()
        if row["reason"] == "success":
            break
        rejected.append([actual, row["reason"]])
        del data, rgb
    else:
        raise RuntimeError((job, rejected))
    check(row, data, rgb, targets)
    rgb[1:] = rgb[1:] - rgb[:-1]
    payload = zlib.compress(rgb.tobytes(), 1)
    row.update(index=index, split="train", file=str(path.relative_to(root)), rejected=rejected,
               sha256=hashlib.sha256(payload).hexdigest(), compressed_bytes=len(payload))
    tmp = path.with_suffix(".tmp")
    with tmp.open("wb") as stream:
        np.savez(stream, row=json.dumps(row), delta=np.frombuffer(payload, np.uint8), **data)
    tmp.replace(path)
    return row


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("output", type=Path)
    p.add_argument("--per-task", type=int, default=1000)
    p.add_argument("--workers", type=int, default=10)
    p.add_argument("--seed-start", type=int, default=4_000_000)
    p.add_argument("--profile", choices=PROFILES, default="sim2real")
    args = p.parse_args()
    if not 1 <= args.per_task <= 10000 or args.workers < 1:
        p.error("Use 1–10000 episodes per task and positive workers")
    out = args.output.resolve()
    for task in TASKS:
        (out / task).mkdir(parents=True, exist_ok=True)
    target_cfg = OmegaConf.to_container(compose_run("training").targets, resolve=True)
    recipe = dict(format_version=2, front_model=FRONT_MODEL, ranges_version=RANGES_VERSION,
                  profile=args.profile, seed_start=args.seed_start, per_task=args.per_task,
                  targets=target_cfg, size=SIZE, control_hz=30, binary_gripper=True,
                  experts={k: v.version for k, v in EXPERTS.items()},
                  configs={t: OmegaConf.to_container(composed_config(t), resolve=True) for t in TASKS})
    recipe_file = out / "recipe.json"
    encoded = json.dumps(recipe, indent=2)
    if recipe_file.exists() and recipe_file.read_text() != encoded:
        raise ValueError("Conflicting dataset recipe")
    recipe_file.write_text(encoded)
    start = time.monotonic()
    entries = []
    with ProcessPoolExecutor(args.workers, mp_context=get_context("spawn"), initializer=init,
                             initargs=(out, target_cfg, args.profile)) as pool, (out / "progress.jsonl").open("w") as log:
        todo = {pool.submit(collect, job): job for job in jobs(args.per_task, args.seed_start)}
        try:
            for f in as_completed(todo):
                row = f.result()
                entries.append(row)
                print(json.dumps(row), file=log, flush=True)
                n = len(entries)
                if n <= 12 or n % 10 == 0 or row["rejected"]:
                    print(f"{n}/{len(todo)} {row['file']} steps={row['steps']} "
                          f"rejected={row['rejected']} elapsed={time.monotonic()-start:.1f}s", flush=True)
        except BaseException:
            for future in todo:
                future.cancel()
            print("Failed during collection", flush=True)
            raise
    if len({r["seed"] for r in entries}) != len(entries):
        raise RuntimeError("Duplicate demonstration seeds")
    entries.sort(key=lambda r: r["file"])
    temp = out / "manifest.tmp"
    temp.write_text(json.dumps(entries, indent=2))
    temp.replace(out / "manifest.json")
    print("COMPLETE", len(entries), sum(r["steps"] for r in entries), flush=True)


if __name__ == "__main__":
    main()
