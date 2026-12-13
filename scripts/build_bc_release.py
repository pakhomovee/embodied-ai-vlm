"""Build curated LeRobot v3 collections from LeRobot v3 parents and verified recovery commands."""
import argparse
from collections import Counter
from contextlib import ExitStack
import gzip
import hashlib
import json
from pathlib import Path
import shutil
import subprocess
from tempfile import TemporaryDirectory

import cv2
import duckdb
import numpy as np
from omegaconf import OmegaConf

from so101.actuator.targets import JointTargets
from so101.config import compose_run
from so101.data.demonstrations import eligible
from so101.data.lerobot_demos import load_sim_demos
from so101.data.lerobot_export import (Episode, measure, video_info, VIDEO_PATH, json_file,
                                      publish_episodes, file_sha256)
from so101.data.recording import LIFT_DEMO_STEP_LIMIT, sampled_poses
from so101.policy.observation import PROMPTS, VIEWS
from so101.simulator.lift_env import LiftEnv
from so101.simulator.pickup import PickupTracker
from so101.simulator.stack_env import StackEnv


def simulate(demo, targets, writers=None, stop=None):
    """Continue Lift through the hold deadline. Keep the first height crossing as a fallback."""
    cfg = OmegaConf.create(demo.metadata["config"])
    lift = demo.metadata["task"] == "lift"
    limit = len(demo.actions)
    if lift:
        limit = min(cfg.max_steps, LIFT_DEMO_STEP_LIMIT, limit + cfg.control_hz)
        hold = compose_run("lift_hold_env")
        for key in ("hold_s", "hold_drift_m", "hold_linear_m_s", "hold_angular_rad_s", "hold_motion_filter_s"):
            cfg[key] = hold[key]
        cfg.max_steps = max(limit, hold.max_steps)
    env = (LiftEnv if lift else StackEnv)(cfg)
    env.capture_images = writers is not None
    rows, states, actions, phases = [], [], [], []
    try:
        obs, reset = env.reset(seed=demo.seed)
        if sampled_poses(reset["spawn"]) != sampled_poses(demo.metadata["reset"]["spawn"]):
            raise ValueError(f"Reset mismatch in {demo.directory}")
        targets.validate_drive(env.drives["right"])
        tracker = PickupTracker(env.station.scene.physics_hz, env.measure()[0]) if lift else env.pickup
        previous = obs["state"]["right_arm"]
        crossing = None
        for i in range(stop or (cfg.max_steps if lift else limit)):
            desired = demo.actions[min(i, len(demo.actions) - 1)]
            action = targets.demonstration(desired, previous) if lift else desired
            if not np.array_equal(targets.command(targets.label(action), previous), action):
                raise ValueError(f"Unrepresentable command at {demo.seed}/{i}")
            if writers:
                for role, writer in writers.items():
                    writer.append(obs["images"][role])
            states.append(obs["state"]["right_arm"])
            actions.append(action)
            obs, _, term, trunc, info = env.step(action, observe_tick=tracker.observe if lift else None)
            previous = np.asarray(info["applied_action"], np.float32)
            if writers:
                rows.append(dict(frame=i, state={"right_arm": states[-1].tolist()}, **info))
            if not np.array_equal(previous, action):
                raise ValueError(f"Command clipping at {demo.seed}/{i}")
            if lift and info["first_crossing_tick"] is not None and crossing is None:
                crossing = i + 1
            if lift and crossing:
                phase = "hold"
            elif not lift and tracker.first_pickup_tick:
                phase = "release" if info["released"] or info["red_supported_by_green"] else "carry"
            elif tracker.first_grasp_tick:
                phase = "lift"
            else:
                phase = "approach"
            phases.append(phase)
            if term or trunc or (lift and crossing and i + 1 >= hold.max_steps):
                break
        if lift:
            held = info["reason"] == "success" and env.steps <= hold.max_steps
            length = env.steps if held else crossing
            if not length or (not held and length > limit):
                return None
            outcome = "hold" if held else "height"
            if not held:
                phases[length - 1] = "lift"
        else:
            if (info["reason"] != "success" or env.steps != limit or env.steps > cfg.max_steps
                    or info["physics_ticks"] != demo.metadata["recovery"]["physics_ticks"]
                    or not np.array_equal(states, demo.states)):
                raise ValueError(f"Stack replay diverged at {demo.seed}")
            outcome, length = "stack", limit
        # Treat the final half-second leading up to grasp as closure.
        if tracker.first_grasp_tick:
            grasp = (tracker.first_grasp_tick - 1) // env.substeps
            for j in range(max(0, grasp - cfg.control_hz // 2), min(grasp + 1, length)):
                phases[j] = "closure"
        pickup = tracker.first_pickup_tick
        if pickup and pickup > length * env.substeps:
            pickup = None
        summary = dict(steps=length, criterion=outcome, crossing_step=crossing,
                       first_pickup_tick=pickup, pickup_grasp_tick=tracker.grasp_start_tick if pickup else None,
                       phases=phases[:length])
        return summary, np.stack(states[:length]), np.stack(actions[:length]), rows, obs["state"]["right_arm"].tolist()
    finally:
        env.close()


class Video:
    def __init__(self, path):
        self.path = path
        self.samples = []
        self.n = 0

    def __enter__(self):
        self.path.parent.mkdir(parents=True, exist_ok=True)
        args = ["ffmpeg", "-v", "error", "-y", "-f", "rawvideo", "-pix_fmt", "rgb24",
                "-s", "640x480", "-r", "30", "-i", "pipe:0", "-threads", "2",
                "-c:v", "libx264", "-preset", "veryfast", "-crf", "18", "-pix_fmt", "yuv420p",
                "-g", "30", "-movflags", "+faststart", str(self.path)]
        self.process = subprocess.Popen(args, stdin=subprocess.PIPE)
        return self

    def append(self, image):
        if image.shape != (480, 640, 3) or image.dtype != np.uint8:
            raise ValueError(f"Unexpected frame in {self.path}")
        if self.n % 8 == 0:
            self.samples.append(cv2.resize(image, (48, 36), interpolation=cv2.INTER_AREA))
        self.process.stdin.write(image.tobytes())
        self.n += 1

    def __exit__(self, exc, value, tb):
        try:
            self.process.stdin.close()
        finally:
            code = self.process.wait()
        if exc is None:
            stream = video_info(self.path)
            if code or int(stream["nb_frames"]) != self.n or stream["avg_frame_rate"] != "30/1":
                raise ValueError(f"Bad video {self.path}")


def recovery_records(root, variant):
    provenance = json.loads((root / variant / "provenance.json").read_bytes())
    records = {row["original_episode"]: row["recording"] for row in provenance["episodes"]}
    if len(records) != len(provenance["episodes"]):
        raise ValueError(f"Duplicate parent in {variant}")
    return records


def recovered_demos(root, variant, parents, targets):
    """The published LeRobot action tables are the durable result of the Stack search."""
    demos = load_sim_demos(root / variant, "stack", targets)
    by_name = {d.directory.name: d for d in parents}
    if (len(demos) != len(by_name) or {d.directory.name for d in demos} != set(by_name)
            or len({d.seed for d in demos}) != len(demos)):
        raise ValueError(f"Unexpected Stack parents in {variant}")
    for demo in demos:
        name = demo.directory.name
        meta = demo.metadata
        parent = by_name[name]
        if (meta["source"] != "bc_replay" or meta["variant"] != variant or meta["source_episode"] != name
                or meta["source_digest"] != parent.digest or meta["recovery"]["source_sha256"] != parent.digest
                or meta["reset"] != parent.metadata["reset"] or len(demo.actions) > meta["config"]["max_steps"]
                or (variant == "stack" and meta["config"]["max_steps"] != 390)):
            raise ValueError(f"Incompatible Stack recovery for {name}")
        # Keep the original search result ID for cache reuse across both variants.
        demo.digest = meta["recovery"]["sha256"]
        meta.pop("prepared", None)
    if variant == "stack_unrestricted":
        timed = recovery_records(root, "stack")
        demos = [d for d in demos if d.digest != timed[d.directory.name]["recovery"]["sha256"]]
    return demos


def render(task, variant, source, recovered, cache, shard, shards):
    targets = JointTargets(**compose_run("training").targets)
    parents = load_sim_demos(source / task, task, targets)
    if len(parents) != 50:
        raise ValueError("Expected 50 operator demonstrations")
    demos = recovered_demos(recovered, variant, parents, targets) if task == "stack" else parents
    for demo in demos[shard::shards]:
        key = demo.directory.name
        folder = cache / variant / key
        folder.mkdir(parents=True, exist_ok=True)
        done = folder / "verified.json"
        if done.exists():
            if json.loads(done.read_bytes())["digest"] != demo.digest:
                raise ValueError(f"Stale cache for {key}")
            continue
        result = simulate(demo, targets)
        if result is None:
            json_file(done, dict(digest=demo.digest, seed=demo.seed, reason="replay_failed"))
            print(variant, key, "excluded", flush=True)
            continue
        summary, states, actions, _, _ = result
        with ExitStack() as context:
            writers = {role: context.enter_context(Video(folder / f"{role}.mp4")) for role in VIEWS}
            check = simulate(demo, targets, writers, summary["steps"])
        if (check is None or summary != check[0] or not np.array_equal(states, check[1])
                or not np.array_equal(actions, check[2])):
            raise ValueError(f"Re-render mismatch for {key}")
        meta = dict(demo.metadata)
        if summary["criterion"] == "hold":
            cfg = compose_run("lift_hold_env")
            for k in ("hold_s", "hold_drift_m", "hold_linear_m_s", "hold_angular_rad_s", "hold_motion_filter_s", "max_steps"):
                meta["config"][k] = cfg[k]
        meta.pop("parent_episode", None)
        meta.pop("input_events", None)
        meta.update(summary, format_version=2, prompt=PROMPTS[task], frames=summary["steps"] + 1,
                    final_state={"right_arm": check[4]}, source="bc_replay", source_episode=key,
                    source_digest=demo.metadata.get("recovery", {}).get("source_sha256", demo.digest),
                    original_steps=demo.metadata.get("recovery", {}).get("original_steps", demo.metadata["steps"]),
                    variant=variant, outcome="success")
        stats = {role: measure(np.stack(w.samples) / 255., image=True) for role, w in writers.items()}
        with gzip.open(folder / "rows.gz", "wt") as stream:
            json.dump(check[3], stream, allow_nan=False)
        json_file(done, dict(digest=demo.digest, metadata=meta, stats=stats,
                            videos={role: file_sha256(w.path) for role, w in writers.items()}))
        print(variant, key, summary["criterion"], len(actions), flush=True)


def publish_variant(connection, args, stage, variant):
    task = variant.split("_")[0]
    reference = args.source / task
    destination = stage / "sim" / variant
    parents = json.loads((reference / "provenance.json").read_bytes())["episodes"]
    if task == "stack":
        by_name = recovery_records(args.recovered, variant)
    episodes, excluded, camera_stats = [], [], {}
    for parent in parents:
        if not eligible(parent["recording"], task):
            continue
        key = parent["original_episode"]
        source_digest = parent["metadata_and_rows_sha256"]
        folder = args.cache / variant / key
        if variant == "stack_unrestricted" and not (folder / "verified.json").exists():
            folder = args.cache / "stack" / key
        verified = json.loads((folder / "verified.json").read_bytes())
        digest = by_name[key]["recovery"]["sha256"] if task == "stack" else source_digest
        if verified["digest"] != digest:
            raise ValueError(f"Stale replay cache for {key}")
        if verified.get("reason") == "replay_failed" and task == "lift":
            excluded.append({k: parent[k] for k in ("original_episode", "metadata_and_rows_sha256", "recording")})
            continue
        meta = verified["metadata"]
        if task == "stack":
            meta.update(variant=variant, config=by_name[key]["config"], recovery=by_name[key]["recovery"])
        with gzip.open(folder / "rows.gz") as stream:
            rows = json.load(stream)
        if (meta["source_digest"] != source_digest or meta["source_episode"] != key
                or len(rows) != meta["steps"] or len(rows) != len(meta["phases"])
                or len(rows) > meta["config"]["max_steps"]
                or any(row["frame"] != i for i, row in enumerate(rows))):
            raise ValueError(f"Inconsistent replay for {key}")
        if meta["criterion"] == "height":
            # The hold probe reports the crossing at physics resolution, even
            # when height was reached part way through a control interval.
            if not rows[-1]["first_crossing_tick"] or meta["crossing_step"] != len(rows):
                raise ValueError(f"Missing height crossing for {key}")
        elif rows[-1]["reason"] != "success":
            raise ValueError(f"Missing terminal success for {key}")
        for row in rows:
            final = row["frame"] == len(rows) - 1
            row.update(reward=float(final), terminated=final, truncated=False)
            if final:
                row["reason"] = "success"
        episode_hash = hashlib.sha256(json.dumps([meta, rows], allow_nan=False, sort_keys=True).encode()).hexdigest()
        index = len(episodes)
        episodes.append(Episode(Path(key), meta, rows, episode_hash))
        for role in VIEWS:
            camera = f"observation.images.{role}"
            path = destination / VIDEO_PATH.format(video_key=camera, chunk_index=0, file_index=index)
            path.parent.mkdir(parents=True, exist_ok=True)
            shutil.copyfile(folder / f"{role}.mp4", path)
            if file_sha256(path) != verified["videos"][role]:
                raise ValueError(f"Video checksum mismatch for {key}/{role}")
            camera_stats[index, camera] = verified["stats"][role]
    counts = Counter(ep.metadata["criterion"] for ep in episodes)
    if len(episodes) + len(excluded) != 50 or not episodes:
        raise ValueError(f"Incomplete parent set for {variant}")
    stats = publish_episodes(connection, reference, destination, task, episodes, camera_stats, excluded=excluded)
    return dict(domain="sim", task=task, path=f"sim/{variant}", criteria=dict(counts),
                excluded_count=len(excluded), **stats)


def finish(args):
    if args.output.exists():
        raise FileExistsError(args.output)
    manifest = {"format": "LeRobotDataset v3.0", "version": 1, "datasets": []}
    args.output.parent.mkdir(exist_ok=True, parents=True)
    with TemporaryDirectory(prefix=f".{args.output.name}.partial-", dir=args.output.parent) as temp:
        stage = Path(temp)
        with duckdb.connect() as connection:
            for variant in ("lift", "stack", "stack_unrestricted"):
                stats = publish_variant(connection, args, stage, variant)
                print(stats, flush=True)
                manifest["datasets"].append(stats)
        json_file(stage / "manifest.json", manifest)
        checksums = [f"{file_sha256(p)}  {p.relative_to(stage).as_posix()}\n"
                     for p in sorted(stage.rglob("*")) if p.is_file()]
        (stage / "SHA256SUMS").write_text("".join(checksums))
        stage.rename(args.output)


def options():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("variant", choices=("lift", "stack", "stack_unrestricted", "finish"))
    parser.add_argument("--source", type=Path, default=Path("dataset/lerobot-v3/sim"))
    parser.add_argument("--recovered", type=Path, default=Path("dataset/lerobot-v3-bc-v1/sim"))
    parser.add_argument("--cache", type=Path, default=Path("runs/lerobot-bc-v1-cache"))
    parser.add_argument("--output", type=Path, default=Path("dataset/lerobot-v3-bc-rebuild"))
    parser.add_argument("--shard", type=int, default=0)
    parser.add_argument("--shards", type=int, default=1)
    args = parser.parse_args()
    if not 0 <= args.shard < args.shards:
        parser.error("Use a zero-based shard number below --shards")
    return args


if __name__ == "__main__":
    args = options()
    if args.variant == "finish":
        finish(args)
    else:
        render(args.variant.split("_")[0], args.variant, args.source.resolve(),
               args.recovered.resolve(), args.cache.resolve(), args.shard, args.shards)
