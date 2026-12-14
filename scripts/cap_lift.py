"""Preview the shampoo cap and generate verified simulation-only Lift examples."""
import argparse
from contextlib import ExitStack, nullcontext
import json
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
from omegaconf import OmegaConf

from so101.actuator.targets import JointTargets
from so101.config import compose_run
from so101.data.cap_expert import CAP_CONTROLLER, cap_actions
from so101.evaluation.video import overview_video
from so101.simulator.lift_env import LiftEnv
from so101.simulator.pickup import PickupTracker


def trial(config, targets, seed, video=None):
    env = LiftEnv(config)
    env.capture_images = video is not None
    try:
        obs, reset = env.reset(seed=seed)
        info, _ = env.measure()
        tracker = PickupTracker(env.station.scene.physics_hz, info)
        states, commands = [], []
        with overview_video(env, seed, video) if video else nullcontext() as capture:
            if capture:
                capture(obs, info)
            for action in cap_actions(env, targets):
                states.append(obs["state"]["right_arm"])
                obs, _, _, _, info = env.step(action, observe_tick=tracker.observe)
                if not np.array_equal(action, info["applied_action"]):
                    raise ValueError(f"Clipped expert command on seed {seed}")
                commands.append(action)
                if capture:
                    capture(obs, info)
        result = dict(seed=seed, reason=info.get("reason", "unreachable"), steps=env.steps,
                      grasp=tracker.first_grasp_tick is not None, pickup=tracker.first_pickup_tick is not None,
                      peak_clearance_m=tracker.peak_red_height_m,
                      longest_hold_s=info["longest_hold_ticks"] / env.station.scene.physics_hz)
        return result, reset, np.asarray(states), np.asarray(commands)
    finally:
        env.close()


def cap_release(reference, destination, count):
    """Keep the original H0 collection immutable. Reuse its LeRobot schema only."""
    import duckdb

    from scripts.build_bc_release import Video, simulate
    from so101.data.demonstrations import Demonstration
    from so101.data.lerobot_download import verify_collection
    from so101.data.lerobot_export import Episode, VIDEO_PATH, file_sha256, json_file, measure, publish_episodes
    from so101.policy.observation import PROMPTS, VIEWS
    from so101.trainer.runtime import digest

    cfg = compose_run("lift_hold_env", ["+lift_object=shampoo_cap", "reset_profile=augmented"])
    targets = JointTargets(**compose_run("training").targets)
    config = OmegaConf.to_container(cfg, resolve=True)
    spec = dict(generator=CAP_CONTROLLER, count=count, first_seed=910000, config=config)
    if destination.exists():
        verify_collection(destination)
        if json.loads((destination / "manifest.json").read_text())["spec"] != spec:
            raise ValueError("Cap demonstration settings changed. Choose a fresh H0_STUDY.")
        return destination
    episodes, stats, attempts = [], {}, []
    with TemporaryDirectory(dir=destination.parent) as tmp:
        stage = Path(tmp) / "release"
        collection = stage / "sim/lift"
        for seed in range(spec["first_seed"], spec["first_seed"] + 3 * count):
            result, reset, states, commands = trial(cfg, targets, seed)
            attempts.append(result)
            if result["reason"] != "success":
                print(f"Skipping cap seed {seed} ({result['reason']})", flush=True)
                continue
            name = f"lift-cap-{seed}"
            meta = dict(task="lift", reset=reset, config=config, prompt=PROMPTS["lift"],
                        source="bc_replay", variant="shampoo_cap", controller=spec["generator"],
                        format_version=2, original_steps=len(commands), outcome="success",
                        source_digest=digest([spec["generator"], reset, commands.tolist()]))
            # Render only confirmed holds. Replay every issued command from reset,
            # saving the pre-action cameras and measurements exactly as in the cube release.
            demo = Demonstration(Path(name), meta, states, commands, meta["source_digest"])
            index = len(episodes)
            with ExitStack() as stack:
                writers = {}
                for role in VIEWS:
                    key = f"observation.images.{role}"
                    relative = VIDEO_PATH.format(video_key=key, chunk_index=0, file_index=index)
                    writers[role] = stack.enter_context(Video(collection / relative))
                replay = simulate(demo, targets, writers, len(commands))
            if (replay is None or replay[0]["criterion"] != "hold"
                    or not np.allclose(replay[1], states, atol=1e-4, rtol=0)
                    or not np.array_equal(replay[2], commands)):
                raise ValueError(f"Rendered replay failed to reproduce the cap hold for {seed}")
            summary, _, _, rows, final = replay
            meta.update(summary, frames=len(rows) + 1, final_state={"right_arm": final})
            episodes.append(Episode(Path(name), meta, rows, digest([meta, rows])))
            for role, writer in writers.items():
                stats[index, f"observation.images.{role}"] = measure(np.stack(writer.samples) / 255., image=True)
            print(f"Cap demonstrations {len(episodes)}/{count} · verified seed {seed}", flush=True)
            if len(episodes) == count:
                break
        if len(episodes) != count:
            raise RuntimeError(f"Only {len(episodes)}/{count} cap holds verified. Check the cap configuration.")
        with duckdb.connect() as db:
            totals = publish_episodes(db, reference, collection, "lift", episodes, stats)
        json_file(stage / "manifest.json", dict(spec=spec, attempts=attempts, totals=totals))
        files = sorted(p for p in stage.rglob("*") if p.is_file())
        (stage / "SHA256SUMS").write_text("".join(f"{file_sha256(p)}  {p.relative_to(stage)}\n" for p in files))
        verify_collection(stage)
        stage.rename(destination)
    return destination


def main():
    parser = argparse.ArgumentParser(description="Run the scripted cap expert in simulation")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--episodes", type=int, default=1)
    parser.add_argument("--video", type=Path, help="Record a third-person MP4 of the first episode")
    parser.add_argument("overrides", nargs="*")
    args = parser.parse_args()
    if args.episodes < 1:
        parser.error("--episodes must be positive")
    cfg = compose_run("lift_hold_env", ["+lift_object=shampoo_cap", *args.overrides])
    targets = JointTargets(**compose_run("training").targets)
    successes = 0
    for seed in range(args.seed, args.seed + args.episodes):
        result, _, _, _ = trial(cfg, targets, seed, args.video if seed == args.seed else None)
        print(json.dumps(result), flush=True)
        successes += result["reason"] == "success"
    print(f"Scripted simulation expert completed {successes}/{args.episodes} holds")


if __name__ == "__main__":
    main()
