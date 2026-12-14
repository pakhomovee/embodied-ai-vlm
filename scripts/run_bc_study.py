"""One-VM BC study. Stages are explicit so reviewing a run never consumes the test set."""
import argparse
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
import shlex
import subprocess
import sys
from time import perf_counter

from so101.data.lerobot_download import verify_bc_release, verify_interventions
from so101.evaluation.protocol import SETS, diagnostic_seeds
from so101.evaluation.rollouts import seed_sequence
from so101.trainer.runtime import digest, runtime_info, write_json

VARIANTS = {
    "A0": [],
    "A1": ["chunk.command_conditioning=full"],
    "A2": ["chunk.command_conditioning=full", "chunk.action_representation=relative"],
    "A3": ["chunk.command_conditioning=gripper"],
    "hybrid": ["chunk.command_conditioning=full", "chunk.action_representation=hybrid"],
    "B0": ["bc.architecture=act", "act.use_vae=false"],
    "B1": ["bc.architecture=act", "act.use_vae=true"],
}
CHANGES = {
    "aux": ["auxiliary.enabled=true"],
    "zero-aux": ["auxiliary.enabled=true", "auxiliary.front_weight=0", "auxiliary.wrist_weight=0",
                 "auxiliary.grasp_weight=0", "auxiliary.alignment_weight=0"],
    "regularized": ["bc.freeze_batchnorm=true", "bc.freeze_early_stages=true"],
    "keyframe": ["bc.sampling=keyframe"], "noise": ["bc.strong_augmentation=true"],
    "resolution": ["model.width=320", "model.height=240", "chunk.intermediate_features=true"],
    "kl1": ["act.kl_weight=1"], "operator": ["bc.include_corrections=false"],
}
STAGES = ("preflight", "diagnose", "replay", "execution", "actions", "act", "train", "development", "handoff",
          "confirmation", "freeze", "test")


def file_hash(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def run(args, folder, name, command, checkpoint=None):
    command = [sys.executable, *map(str, command)]
    print(shlex.join(command), flush=True)
    if args.dry_run:
        return
    folder.mkdir(parents=True, exist_ok=True)
    log = folder / (name + ".job.json")
    destination = Path(command[command.index("--output") + 1])
    if not log.exists() and (destination.is_file() or (destination / "run.json").exists()):
        raise FileExistsError(f"Unmanaged output {destination}. Choose a new run directory or tag.")
    spec = dict(command=command, runtime=runtime_info("cuda"),
                commit=subprocess.check_output(["git", "rev-parse", "HEAD"], text=True).strip(),
                checkpoint=file_hash(checkpoint) if checkpoint else None,
                manifest=file_hash(checkpoint.with_name("dataset.json")) if checkpoint else None,
                corrections=verify_interventions(args.corrections) if name == "training" and args.corrections else None)
    for option in ("--segments", "--acquisition"):
        if option in command:
            spec[option] = file_hash(Path(command[command.index(option)+1]))
    fingerprint = digest(spec)
    if log.exists():
        previous = json.loads(log.read_text())
        if previous["sha256"] != fingerprint:
            raise ValueError(f"{log} has different settings. Use a new study or tag.")
        if previous["status"] == "complete" and destination.exists():
            print(f"Already completed {name}")
            return
    record = dict(spec=spec, sha256=fingerprint, status="running", resumed=log.exists())
    write_json(log, record)
    start = perf_counter()
    try:
        subprocess.run(command, check=True)
    except BaseException:
        write_json(log, dict(record, status="interrupted"))
        raise
    elapsed = perf_counter() - start
    write_json(log, dict(record, status="complete", elapsed_seconds=elapsed))
    print(f"{folder.name} {name} completed in {elapsed/60:.1f} minutes", flush=True)


def evaluate(args, folder, checkpoint, name, *options):
    command = ["scripts/evaluate_policy.py", "--checkpoint", checkpoint, "--device", "cuda",
               "--output", folder / (name + ".json"), *options]
    run(args, folder, name, command, checkpoint)


def replay(args, task, folder, checkpoint):
    """Replay only the completed diagnostic batch, ignoring abandoned recordings from retries."""
    seeds = diagnostic_seeds(task)
    if args.dry_run:
        traces = [folder / "traces" / f"{task}-{seed}-<recording>" for seed in seeds]
    else:
        report = json.loads((folder / "diagnose.json").read_text())
        if (report["task"] != task or report["checkpoint_sha256"] != file_hash(checkpoint)
                or [row["seed"] for row in report["episodes"]] != seeds):
            raise ValueError(f"{folder}: run diagnose with this checkpoint first")
        traces = [folder / "traces" / Path(row["recording"]).name for row in report["episodes"]]
        for seed, path in zip(seeds, traces, strict=True):
            meta = json.loads((path / "episode.json").read_text())
            if meta["reset"]["seed"] != seed or meta["execution"] != report["execution"]:
                raise ValueError(f"Mismatched recording {path}")
    summary = {}
    for name, options in (("cpu", ["--device", "cpu"]), ("cuda-physics", ["--device", "cuda", "--physics"])):
        output = folder / (name + ".json")
        run(args, folder, name, ["scripts/replay_bc_trace.py", "--checkpoint", checkpoint,
                                 *options, "--output", output, *traces], checkpoint)
        if not args.dry_run:
            rows = json.loads(output.read_text())["episodes"]
            if [r["seed"] for r in rows] != seeds:
                raise ValueError(f"Unexpected replay cases in {output}")
            summary[name] = {str(r["seed"]): r["first_difference"] for r in rows if r["first_difference"]}
    if not args.dry_run:
        historical = checkpoint.with_name("development.json")
        if historical.exists():
            old = {r["seed"]: r for r in json.loads(historical.read_text())["episodes"]}
            summary["historical_disagreements"] = {
                key: [r["seed"] for r in report["episodes"] if r[key] != old[r["seed"]][key]]
                for key in ("pickup_by_300", "reason")}
        write_json(folder / "reproducibility.json", summary)
        print(f"{task} first differences and historical disagreements", json.dumps(summary), flush=True)


def execute(args, task):
    stage = args.stage
    if stage in ("preflight", "actions", "act", "train"):
        folder = args.study / "preflight"
        run(args, folder, task, ["scripts/check_bc_fit.py", "--task", task, "--device", "cuda",
                                 "--data", args.data, "--output", folder / (task + ".json")])
        if stage == "preflight":
            return
    if stage in ("actions", "act", "train"):
        variants = {"actions": ["A1", "A2"], "act": ["B0", "B1"], "train": args.variants}[stage]
        for variant in variants:
            for seed in args.train_seeds:
                changes = [opt for key in args.change for opt in CHANGES[key]]
                execution = (["chunk.temporal_ensemble=true", "chunk.execute=1"] if args.mode == "ensemble"
                             else [f"chunk.execute={args.mode}"])
                settings = [*VARIANTS[variant], *changes, *execution,
                            "bc.split_seed=42", "bc.epochs=20", f"bc.batch_size={args.batch_size}",
                            f"bc.workers={args.workers}", "bc.evaluation_interval=5",
                            "bc.evaluation_seed_start=600000", "bc.evaluation_episodes=20"]
                label = "-".join([task, variant, *args.change, args.mode, f"s{seed}", args.tag])
                folder = args.study / label
                extra = ["--corrections", args.corrections] if args.corrections else []
                command = ["scripts/train_bc.py", "--resume", "--task", task, "--device", "cuda",
                           "--seed", seed, "--data", args.data / "sim" / task, "--output", folder,
                           *extra, *settings]
                run(args, folder, "training", command)
        return
    checkpoint = args.checkpoint or Path(f"runs/{task}-chunk-bc-v1-s42/best.pt")
    if not args.dry_run:
        import torch
        if torch.load(checkpoint, weights_only=True, map_location="cpu")["task"] != task:
            raise ValueError("Checkpoint belongs to another task")
    folder = args.study / f"{task}-{checkpoint.parent.name}-{checkpoint.stem}-{args.tag}"
    if stage == "diagnose":
        extra = ["--corrections", args.corrections] if args.corrections else []
        run(args, folder, "offline", ["scripts/diagnose_bc.py", "--checkpoint", checkpoint,
            "--device", "cuda", "--data", args.data, "--batch-size", args.batch_size,
            "--output", folder / "offline.json", *extra], checkpoint)
        seeds = diagnostic_seeds(task)
        evaluate(args, folder, checkpoint, "diagnose", "--seeds", *seeds, "--record-dir",
                 folder / "traces", *[v for seed in seeds for v in ("--record-seed", seed)])
    elif stage == "replay":
        replay(args, task, folder, checkpoint)
    elif stage == "execution":
        start, n = SETS["selection"]
        for mode in ("5", "3", "1", "ensemble"):
            opts = ["--temporal-ensemble"] if mode == "ensemble" else ["--execute", mode]
            evaluate(args, folder, checkpoint, "execution-" + mode, "--seed-start", start, "--episodes", n, *opts)
    elif stage == "handoff":
        for point in (["grasp", "pickup", "height"] if task == "lift" else ["grasp", "pickup"]):
            evaluate(args, folder, checkpoint, "handoff-" + point, "--handoff", point,
                     "--data", args.data / "sim" / task)
    else:
        folder = checkpoint.parent
        lock = folder / "frozen.json"
        if not args.dry_run:
            fingerprint = dict(task=task, checkpoint=file_hash(checkpoint),
                               manifest=file_hash(folder / "dataset.json"))
            if stage == "freeze":
                report = json.loads((folder / "confirmation.json").read_text())
                episodes = json.loads((folder / "dataset.json").read_text())["episodes"]
                expected = seed_sequence(*SETS["confirmation"], (r["seed"] for r in episodes))
                job = json.loads((folder / "confirmation.job.json").read_text())
                if (report.get("checkpoint_sha256") != fingerprint["checkpoint"]
                        or job["status"] != "complete" or job["spec"]["manifest"] != fingerprint["manifest"]
                        or not report["seed_exclusions"]["verified"] or report.get("handoff")
                        or [r["seed"] for r in report["episodes"]] != expected):
                    raise ValueError("Confirm this exact actor before freezing")
                with lock.open("x") as f:
                    json.dump(fingerprint, f)
                return
            if stage == "test" and json.loads(lock.read_text()) != fingerprint:
                raise ValueError("The checkpoint or manifest changed since freezing")
        if stage == "freeze":
            print("Would freeze", checkpoint)
            return
        start, n = SETS[stage]
        name = "development-pickup" if stage == "development" and checkpoint.stem == "best_pickup" else stage
        evaluate(args, folder, checkpoint, name, "--seed-start", start, "--episodes", n)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=STAGES)
    parser.add_argument("--task", choices=("lift", "stack", "both"), default="both")
    parser.add_argument("--study", type=Path)
    parser.add_argument("--tag", default="base")
    parser.add_argument("--data", type=Path, default=Path("dataset/lerobot-v3-bc-v1"))
    parser.add_argument("--checkpoint", type=Path)
    parser.add_argument("--corrections", type=Path)
    parser.add_argument("--train-seeds", type=int, nargs="+", default=[42])
    parser.add_argument("--variants", nargs="+", choices=VARIANTS)
    parser.add_argument("--mode", choices=("1", "3", "5", "ensemble"), default="5")
    parser.add_argument("--change", action="append", default=[], choices=CHANGES)
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--workers", type=int, default=2)
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args()
    if args.stage == "train" and not args.variants:
        parser.error("Specify --variants for train")
    if "zero-aux" in args.change and "aux" in args.change:
        parser.error("Run aux and zero-aux independently")
    if args.stage in ("development", "confirmation", "handoff", "freeze", "test") and not args.checkpoint:
        parser.error("Specify --checkpoint and --task")
    if (args.checkpoint or args.corrections) and args.task == "both":
        parser.error("Use a single task with an explicit checkpoint or correction set")
    if args.study is None:
        args.study = Path("runs") / datetime.now(timezone.utc).strftime("bc-v3-%Y%m%dT%H%M%SZ")
    print("Study directory", args.study, flush=True)
    tasks = ["lift", "stack"] if args.task == "both" else [args.task]
    if not args.dry_run:
        import torch
        if not torch.cuda.is_available():
            parser.error("The canonical study requires a CUDA VM. Use --dry-run to inspect jobs.")
        print("Verified", verify_bc_release(args.data, tasks), "files")
    for task in tasks:
        execute(args, task)


if __name__ == "__main__":
    main()
