"""Portable entry point for the single-actor SO-101 motor-history experiment."""
import argparse
import fcntl
import hashlib
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile

HERE = Path(__file__).resolve().parent
TRAINER = HERE / "trainer"
SIM_REV = "256cc90f64cde6bc86ef34b2b0f1ac2162949dc4"
MODEL_SHA = "8e722408152d343360c5f29f7f517d5ea49f51fe99e2c67547ad9a1b4d3b4028"
FOLDERS = ("so101-dagger1-20261227", "so101-dagger2-uncapped-r9", "so101-dagger3-capped-expert-r9")
VARIANTS = ("round1", "round2", "round3", "round4-9", "selection")


def digest(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def read(path):
    return json.loads(path.read_text())


def copy_once(src, dst):
    if not dst.exists():
        temp = dst.with_suffix(dst.suffix + ".part")
        shutil.copyfile(src, temp)
        temp.replace(dst)
    if digest(src) != digest(dst):
        raise ValueError(f"Conflicting files {src} and {dst}")


def git_at(folder, *arguments):
    return subprocess.check_output(["git", *arguments], cwd=folder, text=True).strip()


def materialize(storage, name):
    """Apply the deltas from the recorded collection snapshots to disposable copies."""
    parent = storage / "code"
    parent.mkdir(exist_ok=True)
    dest = parent / name
    with tempfile.TemporaryDirectory(dir=parent) as tmp:
        code = Path(tmp) / "trainer"
        shutil.copytree(TRAINER, code, symlinks=True,
                        ignore=shutil.ignore_patterns("__pycache__", "*.pyc"))
        for link in ("assets", "guidance"):
            (code / link).unlink()
            (code / link).symlink_to((TRAINER / link).resolve(strict=True), target_is_directory=True)
        git_at(code, "apply", "--whitespace=nowarn", str(HERE / "variants" / f"{name}.patch"))
        manifest = read(HERE / "variants" / f"{name}.json")
        for path, expected in manifest["sha256_after_patch"].items():
            if digest(code / path) != expected:
                raise ValueError(f"Variant {name} failed verification at {path}")
        if dest.exists():
            # Never replace a source tree in an existing experiment.
            for path in code.rglob("*"):
                old = dest / path.relative_to(code)
                if path.is_symlink() and old.resolve() != path.resolve():
                    raise ValueError(f"Moved experiment dependencies for {old}")
                if path.is_file() and digest(path) != digest(old):
                    raise ValueError(f"Code changed for {old}. Use a new storage directory.")
        else:
            code.rename(dest)
    return dest


def environment(code, data, *, gpu=False, fork=None):
    env = os.environ.copy()
    for key in list(env):
        if (key.startswith(("SO101_", "D1_")) and key != "D1_SIM") or key in ("PYTHONOPTIMIZE", "PYTHONHOME"):
            del env[key]
    env.update(RUN_CODE=str(code), RUN_DATA=str(data), D1_PY=sys.executable,
               PYTHONPATH=os.pathsep.join(map(str, [code / "src", code])),
               OMP_NUM_THREADS="1", MKL_NUM_THREADS="1", OPENBLAS_NUM_THREADS="1",
               NUMEXPR_NUM_THREADS="1", PYTHONDONTWRITEBYTECODE="1",
               PYTORCH_ALLOC_CONF="expandable_segments:True", SO101_CONSOLE="1",
               SO101_FORK_REPLAY="1", SO101_ROBUST_EXPERT="1", SO101_HIGH_CLEARANCE="1",
               SO101_UNWEDGE="1", SO101_GROUP_CAPTURE="1", SO101_RENDER_TIMEOUT="60",
               SO101_HEAVY_REPLAY="1", SO101_CPU_MESH=str(code / "mesh"),
               STREAMS="5" if code.name == "round1" else "6", WORKERS="5")
    if fork:
        env["SO101_FORK_SHA"] = fork
    if gpu:
        env.update(CUDA_VISIBLE_DEVICES="0", SO101_RENDER_DEVICE="cuda:0")
        icd = os.getenv("NVIDIA_ICD", "/usr/share/vulkan/icd.d/nvidia_icd.json")
        if not Path(icd).is_file():
            raise FileNotFoundError("Set NVIDIA_ICD to the NVIDIA Vulkan ICD JSON")
    else:
        env["CUDA_VISIBLE_DEVICES"] = ""
        icd = "/dev/null"
    env.update(VK_DRIVER_FILES=icd, VK_ICD_FILENAMES=icd)
    return env


def execute(code, data, command, *args, gpu=False, fork=None):
    if (data / "STOP").exists() or (data.parent / "STOP").exists():
        raise SystemExit("Stop requested")
    env = environment(code, data, gpu=gpu, fork=fork)
    subprocess.run([sys.executable, "-u", *command, *map(str, args)], cwd=code, env=env, check=True)


def module(code, data, name, *args, **kwargs):
    execute(code, data, ["-m", f"scripts.{name}"], *args, **kwargs)


def prepare(storage, stages):
    if "R82" not in os.environ:
        raise SystemExit("Set R82 to the original round-82.pt file")
    os.environ["R82"] = str(Path(os.environ["R82"]).expanduser().resolve(strict=True))
    variants = {name: materialize(storage, name) for name in VARIANTS}
    start = variants["round1"]
    module(start, stages[0], "seed_actor")
    module(start, stages[0], "parity", "cpu")
    for stage, code in zip(stages, (start, variants["selection"], TRAINER), strict=True):
        for f in ("initialized.pt", "actor0.pt", "source.json"):
            if stage != stages[0]:
                copy_once(stages[0] / "init" / f, stage / "init" / f)
        info = {"initialized": digest(stage / "init/initialized.pt"),
                "code": {str(p.relative_to(code)): digest(p) for p in sorted((code / "src").rglob("*.py"))}}
        path = stage / "run.json"
        if path.exists() and info != read(path):
            raise ValueError(f"Initialization or code changed at {path}")
        path.write_text(json.dumps(info, indent=2) + "\n")
    return variants


def simulator(check_only=False):
    if "D1_SIM" not in os.environ:
        raise SystemExit("Set D1_SIM to the pinned simulator checkout")
    sim = Path(os.environ["D1_SIM"]).expanduser().resolve(strict=True)
    if git_at(sim, "rev-parse", "HEAD") != SIM_REV:
        raise ValueError(f"Use simulator revision {SIM_REV}")
    git_at(sim, "diff", "--quiet", "HEAD", "--", "src", "configs", "assets", "scripts", "console")
    os.environ["D1_SIM"] = str(sim)
    real = Path(os.getenv("REAL", sim / "dataset/lerobot-v3/real")).expanduser().resolve()
    if not check_only:
        if real.parts[-3:] != ("dataset", "lerobot-v3", "real"):
            raise ValueError("REAL must end in dataset/lerobot-v3/real")
        for task in ("lift", "stack", "sort"):
            if not any((real / task / "data").glob("*/*.parquet")):
                raise FileNotFoundError(f"Missing TA recordings for {task} under {real}")
    return sim, real


def evaluate(data, r, *, check_only=False):
    sim, real = simulator(check_only)
    env = environment(TRAINER, data, gpu=not check_only)
    if (data / "STOP").exists() or (data.parent / "STOP").exists():
        raise SystemExit("Stop requested")
    for key in ("ALIGNMENT", "FORK_REPLAY", "CONSOLE", "CPU_MESH", "GROUP_CAPTURE"):
        env.pop("SO101_" + key, None)
    paths = [str(sim / "src"), str(sim)]
    if os.getenv("EVAL_EXTRA"):
        paths.append(os.environ["EVAL_EXTRA"])
    env.update(PYTHONPATH=os.pathsep.join(paths), D1_COMMIT=SIM_REV,
               REAL=str(real), MT06_DEVICE="cpu")
    script = "tests/valid_wrapper.py" if check_only else "scripts/validate_physical.py"
    subprocess.run([os.getenv("EVAL_PY", sys.executable), "-u", str(TRAINER / script), str(r)],
                   cwd=sim, env=env, check=True)
    if not check_only:
        execute(TRAINER, data, ["-c", f"from scripts.results import checked; checked({r},verify_file=True)"])


def train(storage, stages, last):
    parent, selection, canonical = stages
    simulator()
    variants = prepare(storage, stages)
    module(variants["round1"], parent, "parity", "cuda", gpu=True)
    fork = None
    for r in range(last + 1):
        if r:
            data = parent if r < 10 else canonical
            code = variants[f"round{r}" if r < 4 else "round4-9"] if r < 10 else TRAINER
            if not (data / f"checkpoints/round-{r:04d}.pt").exists():
                if r == 10:
                    module(variants["selection"], selection, "collect", r, gpu=True, fork=fork)
                    if not (canonical / "reports/relabel-0010.json").exists():
                        module(TRAINER, canonical, "relabel", fork=fork)
                else:
                    module(code, data, "collect", r, gpu=True, fork=fork)
                module(code, data, "domains", r, gpu=True, fork=fork)
                module(code, data, "train", r, gpu=True, fork=fork)
        # The evaluator resolves round 9 inside the canonical directory.
        if r == 9:
            fork = digest(parent / "checkpoints/round-0009.pt")
            for data in (selection, canonical):
                for f in ("checkpoints/round-0009.pt", "reports/train-0009.json"):
                    copy_once(parent / f, data / f)
        evaluate(canonical, r)
        module(TRAINER, canonical, "results")
        if r >= 10:
            module(TRAINER, canonical, "coverage_physical", r, fork=fork)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("command", choices=["prepare", "train", "evaluate"])
    parser.add_argument("--storage", type=Path, required=True)
    parser.add_argument("--through", type=int, default=16, help="Last training round, inclusive")
    parser.add_argument("--checkpoint", type=Path, help="Released round-0016.pt for standalone evaluation")
    parser.add_argument("--check-only", action="store_true", help="CPU wrapper test during standalone evaluation")
    args = parser.parse_args()
    if not __debug__:
        parser.error("Run with assertions enabled")
    if args.through < 1:
        parser.error("Use at least one round")
    standalone = args.command == "evaluate"
    if standalone != bool(args.checkpoint) or (args.check_only and not standalone):
        parser.error("Provide --checkpoint for evaluate only. --check-only applies to evaluate.")
    if standalone and digest(args.checkpoint) != MODEL_SHA:
        parser.error("Checkpoint SHA-256 does not match the published round 16")
    storage = args.storage.expanduser().resolve()
    if storage.is_relative_to(HERE.parents[1]):
        parser.error("Choose a dedicated directory outside the repository")
    storage.mkdir(parents=True, exist_ok=True)
    marker = storage / ".so101-recipe"
    kind = "evaluate-v1" if standalone else "train-v1"
    if not marker.exists():
        if any(storage.iterdir()):
            parser.error("Use an empty directory for a new experiment")
        marker.write_text(kind)
    with marker.open() as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        if lock.read() != kind:
            parser.error("Use separate directories for training and standalone evaluation")
        stages = [storage / name for name in FOLDERS]
        for stage in stages:
            for name in ("init", "reports", "logs", "checkpoints", "buffer"):
                (stage / name).mkdir(exist_ok=True, parents=True)
        if standalone:
            copy_once(args.checkpoint, stages[-1] / "checkpoints/round-0016.pt")
            report = Path("reports/training/train-0016.json")
            copy_once(HERE / report, stages[-1] / "reports" / report.name)
            evaluate(stages[-1], 16, check_only=args.check_only)
        elif args.command == "prepare":
            prepare(storage, stages)
        else:
            train(storage, stages, args.through)


if __name__ == "__main__":
    main()
