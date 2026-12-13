import argparse
import hashlib
import json
import warnings
from pathlib import Path

from so101.evaluation.rollouts import evaluate, seed_sequence
from so101.policy.actor import InferencePolicy, load_actor
from so101.trainer.runtime import write_json, runtime_info, digest
from so101.utils.device import pick_device


def seed_exclusions(checkpoint, manifest=None):
    path = Path(manifest) if manifest is not None else Path(checkpoint).with_name("dataset.json")
    if not path.is_file():
        if manifest is not None:
            raise FileNotFoundError(f"Missing demonstration manifest: {path}")
        warnings.warn(f"No {path}. Demonstration seed exclusions are unverified.", stacklevel=2)
        return [], {"verified": False, "manifest": None}
    episodes = json.loads(path.read_text())["episodes"]
    seeds = {row["seed"] for row in episodes}
    if not seeds or any(type(seed) is not int or seed < 0 for seed in seeds):
        raise ValueError(f"Invalid demonstration seeds in {path}")
    return sorted(seeds), {"verified": True, "manifest": str(path), "count": len(seeds)}


def main():
    parser = argparse.ArgumentParser(description="Evaluate a deployable actor on fixed simulation seeds")
    parser.add_argument("--checkpoint", required=True)
    parser.add_argument("--episodes", type=int, default=100)
    parser.add_argument("--seed-start", type=int, default=500_000)
    parser.add_argument("--device", choices=("cuda", "mps", "cpu"))
    parser.add_argument("--env-override", action="append", default=[])
    parser.add_argument("--output")
    parser.add_argument("--manifest", help="Exclude demo seeds, if dataset.json is stored elsewhere")
    parser.add_argument("--execute", type=int)
    parser.add_argument("--decision-frames", action="store_true",
                        help="Render only on decisions when execution length equals history stride")
    parser.add_argument("--temporal-ensemble", action=argparse.BooleanOptionalAction, default=None)
    parser.add_argument("--ensemble-coefficient", type=float)
    parser.add_argument("--seeds", nargs="+", type=int, help="Explicit disjoint evaluation seeds")
    parser.add_argument("--handoff", choices=("grasp", "pickup", "height"))
    parser.add_argument("--data", type=Path, help="Matching LeRobot collection for validation handoffs")
    parser.add_argument("--record-dir", help="Write replayable RGB and actions for selected evaluation seeds")
    parser.add_argument("--video-dir", help="Write third-person MP4s for selected evaluation seeds (requires FFmpeg)")
    parser.add_argument("--record-seed", type=int, action="append", default=[])
    args = parser.parse_args()
    if args.episodes < 1:
        parser.error("--episodes must be positive")
    if bool(args.record_dir or args.video_dir) != bool(args.record_seed):
        parser.error("Use --record-dir or --video-dir together with at least one --record-seed")
    try:
        excluded, exclusions = seed_exclusions(args.checkpoint, args.manifest)
    except (OSError, ValueError, KeyError, TypeError) as error:
        parser.error(str(error))
    device = pick_device([args.device]) if args.device else pick_device()
    actor, checkpoint = load_actor(args.checkpoint, device)
    policy = InferencePolicy(actor, checkpoint["task"], checkpoint["model"], checkpoint["targets"], device)
    execution = policy.execution.copy()
    if args.execute is not None or args.temporal_ensemble is not None or args.ensemble_coefficient is not None:
        if not policy.horizon:
            parser.error("Execution overrides require a chunk checkpoint")
        ensemble = args.temporal_ensemble
        if ensemble is None:
            ensemble = execution["temporal_ensemble"] and args.execute is None
        if ensemble and args.execute not in (1, None):
            parser.error("Ensembling requires --execute 1")
        policy.configure(args.execute if args.execute is not None else policy.execute, ensemble,
                         execution["ensemble_coefficient"] if args.ensemble_coefficient is None
                         else args.ensemble_coefficient)
    seeds = args.seeds or seed_sequence(args.seed_start, args.episodes, excluded)
    if set(seeds).intersection(excluded) or len(set(seeds)) != len(seeds) or min(seeds) < 0:
        parser.error("Seeds must be unique, nonnegative and disjoint from demonstration seeds")
    prefixes = None
    if args.handoff:
        from so101.data.lerobot_demos import load_sim_demos
        if args.seeds or args.record_dir or not exclusions["verified"]:
            parser.error("Handoffs require a manifest and use validation seeds without autonomous recordings")
        if args.handoff == "height" and policy.task != "lift":
            parser.error("Height handoff requires Lift")
        rows = json.loads(Path(exclusions["manifest"]).read_text())["episodes"]
        selected = {r["episode"]: r for r in rows if r["split"] == "validation" and r["used_steps"]}
        demos = load_sim_demos(args.data or Path("dataset/lerobot-v3-bc-v1/sim") / policy.task,
                               policy.task, policy.history.targets)
        prefixes = {d.seed: d for d in demos if d.directory.name in selected and d.metadata.get("prepared")
                    and d.digest == selected[d.directory.name]["metadata_and_rows_sha256"]}
        if not prefixes:
            parser.error("No matching validation prefixes")
        seeds = sorted(prefixes)[:args.episodes]
    if not set(args.record_seed).issubset(seeds):
        parser.error("Record seeds must be part of the evaluation set")
    report = evaluate(policy, seeds, args.env_override, args.record_dir, args.record_seed, video_dir=args.video_dir,
                      prefixes=prefixes, handoff=args.handoff, decision_frames=args.decision_frames)
    report["decision_frames"] = args.decision_frames
    report["runtime"] = runtime_info(device)
    report["checkpoint_sha256"] = hashlib.sha256(Path(args.checkpoint).read_bytes()).hexdigest()
    report["config_sha256"] = digest([report["environment"], policy.execution, seeds, args.handoff])
    report["checkpoint"] = Path(args.checkpoint).name
    report["seed_exclusions"] = exclusions
    if args.output:
        write_json(args.output, report)
    print(json.dumps({key: value for key, value in report.items() if key not in {"episodes", "environment"}}, indent=2))


if __name__ == "__main__":
    main()
