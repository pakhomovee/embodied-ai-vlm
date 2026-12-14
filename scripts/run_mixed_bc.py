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
from so101.data.lerobot_download import verify_bc_release
from so101.evaluation.protocol import SETS
from so101.trainer.bc import study_score
from so101.trainer.runtime import write_json

MIXES = {"M0": 0., "M1": .25, "M2": .5}
HEADS = {"R0": "linear_absolute", "R1": "measured_relative"}
CONDITIONING = {"lift": "none", "stack": "full"}


def stage_data(args, tasks):
    if not args.demo_study and args.data.resolve() == args.real_data.resolve():
        raise ValueError("Use separate release roots for simulation and real data")
    config = compose_run("download_dataset")
    releases = [("sim", config.bc_release, args.data)]
    if not args.demo_study:
        releases.append(("real", config.real_bc_release, args.real_data))
    for domain, release, root in releases:
        try:
            count = verify_bc_release(root, tasks, domain)
        except (ValueError, OSError) as exc:
            print(f"Staging {release.prefix} from S3 ({exc})", flush=True)
            python = ([sys.executable] if find_spec("boto3") else
                      ["uv", "run", "--no-project", "--python", "3.12", "--with", "boto3",
                       "--with", "hydra-core", "python"])
            command = [*python, "scripts/download_dataset.py", "--prefix", release.prefix,
                       "--output", str(root), *[v for task in tasks for v in ("--task", task)]]
            subprocess.run(command, check=True)
            count = verify_bc_release(root, tasks, domain)
        print(f"Verified {count} {domain} release files", flush=True)


def train(args, task, variant, mix, seed):
    label = f"{variant}-{mix}" if variant in HEADS else variant
    folder = args.study / f"{task}-{label}-s{seed}"
    options = (["--demo-variant", variant] if variant in DEMOS else
               ["--real-data", args.real_data / "real" / task, "--frame-cache", args.study / "frames",
                "--real-fraction", MIXES.get(mix, "<selected>")])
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
    demo_study = getattr(args, "demo_study", False)
    for task in tasks:
        folder = args.study / "preflight"
        run(args, folder, task, ["scripts/check_bc_fit.py", "--task", task, "--device", "cuda",
                                 "--data", args.data, "--representation", "absolute" if demo_study else HEADS["R1"],
                                 "--conditioning", CONDITIONING[task], "--output", folder / f"{task}.json"])
    reports = {task: {} for task in tasks}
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
    parser.add_argument("--real-data", type=Path, default=Path("dataset/lerobot-v3-real-bc-v1"))
    parser.add_argument("--task", choices=(*CONDITIONING, "both"), default="both")
    parser.add_argument("--dry-run", action="store_true")
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--demo-study", action="store_true", help="D0–D4 on the frozen simulation split only")
    mode.add_argument("--mix-only", action="store_true")
    mode.add_argument("--repeats", action="store_true")
    parser.set_defaults(corrections=None)
    args = parser.parse_args()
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
