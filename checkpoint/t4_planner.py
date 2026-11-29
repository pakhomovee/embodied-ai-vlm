"""Run the frozen VLM experiment on the single coordinator-allocated T4."""

import importlib.metadata
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import time

ROOT = Path(__file__).resolve().parents[1]


def main(phase="all"):
    output = Path(os.environ["CRAFTAX_OUTPUT_DIR"]).resolve()
    output.mkdir(parents=True, exist_ok=True)
    gpu = subprocess.check_output(
        ["nvidia-smi", "--query-gpu=name,memory.total", "--format=csv,noheader"],
        text=True,
    ).strip()
    if "T4" not in gpu:
        raise RuntimeError(f"Expected T4, got {gpu}")
    env = dict(
        os.environ,
        JAX_PLATFORMS="cpu",
        OPENBLAS_NUM_THREADS="1",
        OMP_NUM_THREADS="1",
        TOKENIZERS_PARALLELISM="false",
        PYTHONUNBUFFERED="1",
    )
    start = time.monotonic()
    prefix = output / "prefix"
    cnn = ROOT / "checkpoint/jobs/cnn"
    expert = ROOT / "checkpoint/jobs/expert"
    common = [sys.executable, "-m", "checkpoint.planner"]
    stages = [
        (
            "setup",
            [
                sys.executable,
                "-m",
                "pip",
                "install",
                "craftax==1.7.0",
                "transformers==4.57.6",
                "flax==0.12.12",
                f"jax=={importlib.metadata.version('jax')}",
                "optax",
                "accelerate",
            ],
        ),
        ("perception", [*common, "recognize", "--out", str(output)]),
        ("cache", [*common, "cache", "--out", str(prefix), "--examples", "512"]),
        ("fit", [*common, "fit", "--out", str(prefix), "--expert", str(cnn)]),
        ("schedules", [*common, "trace", "--out", str(prefix), "--expert", str(cnn)]),
        (
            "completed",
            [*common, "completed", "--out", str(prefix), "--expert", str(expert)],
        ),
        ("episodes", [*common, "episodes", "--out", str(prefix), "--expert", str(cnn)]),
    ]
    if phase in ("plan-pairs", "overlap"):
        module = (
            "checkpoint.plan_comparison"
            if phase == "plan-pairs"
            else "checkpoint.overlap_profile"
        )
        stages = [stages[0], (phase, [sys.executable, "-m", module, str(output)])]
    if phase in ("generation_probe", "schedule_adapter", "prefix_intervention"):
        stages = [stages[0], (phase, [sys.executable, "-m", f"checkpoint.{phase}", str(output)])]
    if phase == "model-audit":
        stages = [
            stages[0],
            *[
                (
                    name,
                    [sys.executable, "-m", "checkpoint.token_audit", str(output), name],
                )
                for name in ("tokens", "moving", "images")
            ],
        ]
    if phase in ("schedules", "completed"):
        prefix.mkdir(parents=True, exist_ok=True)
        if phase == "schedules":
            shutil.copyfile(
                ROOT / "checkpoint/metrics/partial-plan/projection.npy",
                prefix / "projection.npy",
            )
            stages = [
                stage
                for stage in stages
                if stage[0] in ("setup", "schedules", "episodes")
            ]
            stages[-1][1].extend(["--maps", "5"])
        else:
            stages = [stage for stage in stages if stage[0] in ("setup", "completed")]
    try:
        for name, cmd in stages:
            print("Starting", name, flush=True)
            before = time.monotonic()
            ret = subprocess.run(
                cmd, cwd=ROOT, env=env, timeout=8 * 3600 if name == "images" else None
            )
            with (output / "stages.jsonl").open("a") as f:
                f.write(
                    json.dumps(
                        dict(
                            stage=name,
                            seconds=time.monotonic() - before,
                            exit_code=ret.returncode,
                        )
                    )
                    + "\n"
                )
            ret.check_returncode()
    finally:
        ledger = dict(
            gpu=gpu,
            t4_process_hours=(time.monotonic() - start) / 3600,
            rtx5090_hours=0,
            packages={pkg: importlib.metadata.version(pkg) for pkg in ["torch", "jax"]},
        )
        (output / "ledger.json").write_text(json.dumps(ledger, indent=1))


if __name__ == "__main__":
    main()
