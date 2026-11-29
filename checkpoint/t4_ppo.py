"""Serial T4 shape benchmark, fixed-transition Task A training and development evaluation."""

import json
import os
from pathlib import Path
import subprocess
import sys
import time
from t4_smoke import prepare

ROOT = Path(__file__).resolve().parents[1]


def run(out, env, envs, updates, resume=False, reward="goal"):
    out.mkdir(parents=True, exist_ok=True)
    cmd = [
        sys.executable,
        "-m",
        "checkpoint.ppo",
        "--out",
        str(out),
        "--envs",
        str(envs),
        "--updates",
        str(updates),
        "--reward",
        reward,
    ]
    if resume:
        cmd.append("--resume")
    print("PPO", envs, updates, "resume", resume, flush=True)
    with (
        (out / "process.log").open("a") as log,
        (out / "device-memory.csv").open("a") as mem,
    ):
        monitor = subprocess.Popen(
            [
                "nvidia-smi",
                "--query-gpu=timestamp,memory.used,memory.total",
                "--format=csv,noheader,nounits",
                "--loop-ms=500",
            ],
            stdout=mem,
        )
        try:
            result = subprocess.run(
                cmd, cwd=ROOT, env=env, stdout=log, stderr=subprocess.STDOUT
            )
        finally:
            monitor.terminate()
            monitor.wait()
    if result.returncode:
        details = (out / "process.log").read_text()
        print(details[-4000:], flush=True)
        if (
            "out of memory" in details.lower()
            or "resource_exhausted" in details.lower()
        ):
            raise MemoryError(f"{envs} environments exhausted device memory")
        result.check_returncode()
    report = json.loads((out / "metrics.jsonl").read_text().splitlines()[-1])
    assert (
        report["platform"] == "gpu"
        and report["reload_snapshot_equal"]
        and report["reload_actions_equal"]
        and report["params_and_pixels_verified"]
    )
    return report


def main():
    out = Path(os.environ["CRAFTAX_OUTPUT_DIR"]).resolve()
    out.mkdir(parents=True, exist_ok=True)
    start = time.monotonic()
    try:
        gpu, env = prepare()
        env["JAX_COMPILATION_CACHE_DIR"] = str(Path.cwd() / ".jax-cache")
        env["PYTHONUNBUFFERED"] = "1"
        results = []
        for n in [4, 8, 16]:
            folder = out / f"shape-{n}"
            try:
                r = run(folder, env, n, 20)
            except MemoryError:
                if not results:
                    raise
                break
            peak = max(
                int(row.split(",")[1])
                for row in (folder / "device-memory.csv").read_text().splitlines()
                if row.count(",") == 2
            )
            results.append(
                dict(
                    envs=n,
                    sps=r["transitions_per_s"],
                    compile_s=r["compile_s"],
                    warm_s=r["warm_s"],
                    host_peak_kib=r["host_peak_kib"],
                    gpu_peak_mib=peak,
                )
            )
            (out / "shapes.json").write_text(json.dumps(results, indent=1))
        n = max(results, key=lambda r: r["sps"])["envs"]
        # Fresh policy. Each durable chunk contributes exactly 32,768 transitions,
        # including its initial warm-up update, across all batch shapes.
        folder = out / "task-A"
        for chunk in range(4):
            run(folder, env, n, 32768 // (n * 64) - 1, resume=chunk > 0)
            subprocess.run(
                [sys.executable, "-m", "checkpoint.score_ppo", "--out", str(folder)],
                cwd=ROOT,
                env=dict(env, JAX_PLATFORMS="cpu"),
                check=True,
            )
            (folder / f"dev-{(chunk + 1) * 32768}.json").write_bytes(
                (folder / "eval-ordinary.json").read_bytes()
            )
    finally:
        (out / "ledger.json").write_text(
            json.dumps(
                dict(
                    t4_process_hours=(time.monotonic() - start) / 3600, rtx5090_hours=0
                )
            )
        )


if __name__ == "__main__":
    main()

