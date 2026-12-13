import argparse
import hashlib
import json
import warnings
from pathlib import Path

from so101.evaluation.rollouts import evaluate, seed_sequence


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
    # Keep spawned simulator workers free of torch imports.
    from so101.policy.actor import InferencePolicy, load_actor
    from so101.trainer.runtime import write_json
    from so101.utils.device import pick_device

    parser = argparse.ArgumentParser(description="Evaluate a deployable actor on fixed simulation seeds")
    parser.add_argument("--checkpoint", required=True)
    parser.add_argument("--episodes", type=int, default=100)
    parser.add_argument("--workers", type=int, default=1,
                        help="Simulator workers and fixed inference batch size. Recorded seeds run serially.")
    parser.add_argument("--seed-start", type=int, default=500_000)
    parser.add_argument("--device", choices=("cuda", "mps", "cpu"))
    parser.add_argument("--env-override", action="append", default=[])
    parser.add_argument("--output")
    parser.add_argument("--manifest", help="Exclude demo seeds, if dataset.json is stored elsewhere")
    parser.add_argument("--record-dir", help="Write replayable RGB and actions for selected evaluation seeds")
    parser.add_argument("--video-dir", help="Write third-person MP4s for selected evaluation seeds (requires FFmpeg)")
    parser.add_argument("--record-seed", type=int, action="append", default=[])
    args = parser.parse_args()
    if min(args.episodes, args.workers) < 1:
        parser.error("--episodes and --workers must be positive")
    if bool(args.record_dir or args.video_dir) != bool(args.record_seed):
        parser.error("Use --record-dir or --video-dir together with at least one --record-seed")
    try:
        excluded, exclusions = seed_exclusions(args.checkpoint, args.manifest)
    except (OSError, ValueError, KeyError, TypeError) as error:
        parser.error(str(error))
    device = pick_device([args.device]) if args.device else pick_device()
    with Path(args.checkpoint).open("rb") as stream:
        fingerprint = hashlib.file_digest(stream, "sha256").hexdigest()
    actor, checkpoint = load_actor(args.checkpoint, device, freeze=True)
    policy = InferencePolicy(actor, checkpoint["task"], checkpoint["model"], checkpoint["targets"], device)
    seeds = seed_sequence(args.seed_start, args.episodes, excluded)
    if not set(args.record_seed).issubset(seeds):
        parser.error("Record seeds must be part of the evaluation set")
    report = evaluate(policy, seeds, args.env_override, args.record_dir, args.record_seed,
                      video_dir=args.video_dir, workers=args.workers)
    report["checkpoint"] = Path(args.checkpoint).name
    report["checkpoint_sha256"] = fingerprint
    report["device"] = str(device)
    report["seed_exclusions"] = exclusions
    if args.output:
        write_json(args.output, report)
    print(json.dumps({key: value for key, value in report.items() if key not in {"episodes", "environment"}}, indent=2))


if __name__ == "__main__":
    main()
