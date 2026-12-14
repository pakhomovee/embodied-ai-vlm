"""Sequential mixed-domain, measured-pose or demonstration studies on one CUDA VM."""
import argparse
from importlib.util import find_spec
import json
from pathlib import Path
import subprocess
import sys

from scripts.compare_bc import compare
from scripts.run_bc_study import evaluate, file_hash, run
from so101.config import compose_run
from so101.data.attempts import VARIANTS as DEMOS
from so101.data.segments import VARIANTS as SEGMENTS
from so101.data.lerobot_download import verify_bc_release
from so101.evaluation.protocol import SETS
from so101.trainer.bc import study_score
from so101.trainer.runtime import write_json

MIXES = {"M0": 0., "M1": .25, "M2": .5}
HEADS = {"R0": "linear_absolute", "R1": "measured_relative"}
CONDITIONING = {"lift": "none", "stack": "full"}


def stage_data(args, tasks):
    segmented = getattr(args, "segment_study", False)
    mixed = not (args.demo_study or segmented)
    if mixed and args.data.resolve() == args.real_data.resolve():
        raise ValueError("Use separate release roots for simulation and real data")
    config = compose_run("download_dataset")
    releases = [("sim", config.bc_release, args.data)]
    if mixed:
        releases.append(("real", config.real_bc_release, args.real_data))
    if segmented:
        from scripts.prepare_bc_segments import verify_archive
        if args.archive.resolve() == args.data.resolve():
            raise ValueError("Keep the original archive separate from the BC release")
        try:
            verify_archive(args.archive)
        except (ValueError, OSError):
            download(config.prefix, args.archive, "sim", ["stack"])
            verify_archive(args.archive)
    for domain, release, root in releases:
        try:
            count = verify_bc_release(root, tasks, domain)
        except (ValueError, OSError) as exc:
            print(f"Staging {release.prefix} from S3 ({exc})", flush=True)
            download(release.prefix, root, domain, tasks)
            count = verify_bc_release(root, tasks, domain)
        print(f"Verified {count} {domain} release files", flush=True)


def download(prefix, root, domain, tasks):
    python = ([sys.executable] if find_spec("boto3") else
              ["uv", "run", "--no-project", "--python", "3.12", "--with", "boto3",
               "--with", "hydra-core", "python"])
    subprocess.run([*python, "scripts/download_dataset.py", "--prefix", prefix,
                    "--domain", domain, "--output", str(root),
                    *[v for task in tasks for v in ("--task", task)]], check=True)


def train(args, task, variant, mix, seed):
    label = f"{variant}-{mix}" if variant in HEADS else variant
    folder = args.study / f"{task}-{label}-s{seed}"
    options = (["--demo-variant", variant] if variant in DEMOS + SEGMENTS else
               ["--real-data", args.real_data / "real" / task, "--frame-cache", args.study / "frames",
                "--real-fraction", MIXES.get(mix, "<selected>")])
    if variant in ("D6", "D7") and task == "stack":
        options.extend(["--segments", args.study / "segments/extras.json"])
    if variant == "D7":
        options.extend(["--acquisition", args.study / "shared/acquisition.pt"])
    command = ["scripts/train_bc.py", "--resume", "--task", task, "--device", "cuda", "--seed", seed,
               "--data", args.data / "sim" / task, *options,
               "--output", folder, f"chunk.command_conditioning={CONDITIONING[task]}",
               "chunk.action_representation=" + HEADS.get(variant, "absolute"),
               "bc.split_seed=42", "bc.epochs=20", "bc.batch_size=32", "bc.workers=2",
               "bc.early_stop=false", "bc.evaluation_interval=5", "bc.evaluation_seed_start=600000",
               "bc.evaluation_episodes=20", "chunk.execute=5"]
    run(args, folder, "training", command)
    checkpoint = folder / "best.pt"
    start, n = SETS["development"]
    evaluate(args, folder, checkpoint, "development", "--seed-start", start, "--episodes", n)
    if variant == "M0" and seed == 42:
        points = ("grasp", "pickup", "height") if task == "lift" else ("grasp", "pickup")
        for point in points:
            evaluate(args, folder, checkpoint, "handoff-" + point, "--handoff", point,
                     "--data", args.data / "sim" / task)
    return folder / "development.json"


def compare_runs(args, task, name, paths, repeats=False):
    if not args.dry_run:
        result = compare(paths, repeats)
        write_json(args.study / f"{task}-{name}-comparison.json", result)


def remaining_after_d5(folder):
    """Approximate the remaining three runs from one complete Stack train/eval pair."""
    jobs = [json.loads((folder / f"{stage}.job.json").read_text())
            for stage in ("training", "development")]
    if not all(job.get("elapsed_seconds") and not job.get("resumed") for job in jobs):
        return
    train, dev = (job["elapsed_seconds"] for job in jobs)
    # Two Stack runs, one slightly smaller Lift run and 640 shared updates.
    hours = (2.9 * train + 3 * dev) / 3600
    print(f"After D5, allow roughly {hours:.1f} more hours for D6 and D7 "
          "at the observed VM speed, assuming similar rollout times.", flush=True)


def choose_mix(args, task, reports):
    """Use paired development outcomes only. Earlier mixes win exact ties."""
    if args.dry_run:
        print(f"Select the {task} mix from M0, M1, M2 and freeze it for R0 and R1.")
        return "selected"
    paths = [reports[m] for m in MIXES]
    compare_runs(args, task, "mix", paths)
    scores = {}
    for name, path in zip(MIXES, paths, strict=True):
        report = json.loads(path.read_text())
        start, n = SETS["development"]
        if (report["task"] != task or [r["seed"] for r in report["episodes"]] != list(range(start, start+n))
                or report["checkpoint_sha256"] != file_hash(path.parent / "best.pt")):
            raise ValueError(f"Unexpected development seeds or checkpoint in {path}")
        scores[name] = list(study_score(report))
    choice = max(scores, key=scores.get)
    selection = dict(task=task, scores=scores, selected=choice, fraction=MIXES[choice],
                     reports_sha256={k: file_hash(reports[k]) for k in MIXES})
    path = args.study / f"{task}-selection.json"
    if path.exists() and json.loads(path.read_text()) != selection:
        raise ValueError(f"Development evidence changed since {path}. Start a new study.")
    write_json(path, selection)
    print(f"{task} selected {choice} for both linear heads", flush=True)
    return choice


def study(args, tasks):
    segmented = getattr(args, "segment_study", False)
    demo_study = getattr(args, "demo_study", False) or segmented
    for task in tasks:
        folder = args.study / "preflight"
        run(args, folder, task, ["scripts/check_bc_fit.py", "--task", task, "--device", "cuda",
                                 "--data", args.data, "--representation", "absolute" if demo_study else HEADS["R1"],
                                 "--conditioning", CONDITIONING[task], "--output", folder / f"{task}.json"])
    reports = {task: {} for task in tasks}
    if segmented:
        folder = args.study / "segments"
        run(args, folder, "prepare", ["scripts/prepare_bc_segments.py", "--archive", args.archive,
                                     "--output", folder / "extras.json"])
        stack = [train(args, "stack", "D5", None, 42)]
        if not args.dry_run and not (args.study / "stack-D6-s42/training.job.json").exists():
            remaining_after_d5(stack[0].parent)
        stack.append(train(args, "stack", "D6", None, 42))
        compare_runs(args, "stack", "segments", stack)
        folder = args.study / "shared"
        run(args, folder, "pretrain", ["scripts/pretrain_bc.py", "--data", args.data,
                                       "--output", folder / "acquisition.pt", "--epochs", 5,
                                       "--steps", 128, "--seed", 42, "bc.batch_size=32"])
        stack.append(train(args, "stack", "D7", None, 42))
        compare_runs(args, "stack", "segments", stack)
        compare_runs(args, "stack", "acquisition", stack[1:])
        train(args, "lift", "D7", None, 42)
        return
    if demo_study:
        for variant in DEMOS:
            for task in tasks:
                reports[task][variant] = train(args, task, variant, None, 42)
                if variant != "D0":
                    compare_runs(args, task, "demonstrations", list(reports[task].values()))
        return
    for mix in MIXES:
        for task in tasks:
            reports[task][mix] = train(args, task, mix, mix, 42)
    selected = {t: choose_mix(args, t, reports[t]) for t in tasks}
    if args.mix_only:
        return
    for variant in HEADS:
        for task in tasks:
            reports[task][variant] = train(args, task, variant, selected[task], 42)
    for task in tasks:
        mix = selected[task]
        rows = reports[task]
        compare_runs(args, task, "reference", [rows["R0"], rows["R1"]])
        compare_runs(args, task, "heads", [rows.get(mix), rows["R0"], rows["R1"]])
        if args.repeats:
            variants = list(HEADS)
            if mix != "M0":
                variants.extend(["M0", mix])
            repeats = {v: [rows.get(v)] for v in variants}
            for seed in (43, 44):
                for v in variants:
                    repeats[v].append(train(args, task, v, mix if v in HEADS else v, seed))
                compare_runs(args, task, f"reference-s{seed}", [repeats[v][-1] for v in HEADS])
                if mix != "M0":
                    compare_runs(args, task, f"mix-s{seed}", [repeats[v][-1] for v in ("M0", mix)])
            for variant, paths in repeats.items():
                compare_runs(args, task, variant + "-repeats", paths, repeats=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--study", type=Path)
    parser.add_argument("--data", type=Path, default=Path("dataset/lerobot-v3-bc-v1"))
    parser.add_argument("--archive", type=Path, default=Path("dataset/lerobot-v3"))
    parser.add_argument("--real-data", type=Path, default=Path("dataset/lerobot-v3-real-bc-v1"))
    parser.add_argument("--task", choices=(*CONDITIONING, "both"), default="both")
    parser.add_argument("--dry-run", action="store_true")
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--demo-study", action="store_true", help="D0–D4 on the frozen simulation split only")
    mode.add_argument("--segment-study", action="store_true", help="D5/D6 Stack and D7 Stack and Lift")
    mode.add_argument("--mix-only", action="store_true")
    mode.add_argument("--repeats", action="store_true")
    parser.set_defaults(corrections=None)
    args = parser.parse_args()
    if args.segment_study and args.task != "both":
        parser.error("D7 pretraining requires both tasks")
    if args.segment_study and args.study is None:
        args.study = Path("runs/bc-segments-v1")
    if args.study is None:
        args.study = Path("runs/bc-demos-v2" if args.demo_study else "runs/bc-mixed-v1")
    tasks = list(CONDITIONING) if args.task == "both" else [args.task]
    if not args.dry_run:
        import torch
        if not torch.cuda.is_available():
            parser.error("Use --dry-run to preview without a CUDA VM")
        stage_data(args, tasks)
        subprocess.run([sys.executable, "-m", "unittest", "discover", "-s", "tests", "-v"], check=True)
    study(args, tasks)


if __name__ == "__main__":
    main()
