"""H0 runs one official ACT policy per task on the curated simulation demonstrations."""
import argparse
import os
from pathlib import Path


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=os.getenv("BC_DATA", "dataset/lerobot-v3-bc-v1"))
    parser.add_argument("--study", type=Path, default=os.getenv("H0_STUDY"))
    parser.add_argument("--task", choices=("both", "lift", "stack"), default="both")
    parser.add_argument("--cap-demos", type=int, help="Separate cap Lift study with N verified scripted holds")
    parser.add_argument("--smoke", action="store_true", help="Two updates and three-tick rollouts per task")
    parser.add_argument("--device", choices=("cuda", "cpu"), default="cuda")
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args()
    if args.device == "cpu" and not args.smoke:
        parser.error("Use --smoke for a short CPU integration check")
    tasks = ["lift", "stack"] if args.task == "both" else [args.task]
    if args.cap_demos is not None and (args.task != "lift" or args.cap_demos < 2):
        parser.error("Use --task lift and --cap-demos of at least 2")
    if args.study is None:
        if args.cap_demos:
            args.study = Path("runs/bc-cap-smoke-v1" if args.smoke else "runs/bc-cap-v1")
        else:
            args.study = Path("runs/bc-h0-smoke-v2" if args.smoke else "runs/bc-h0-v2")
    if args.data.resolve() == args.study.resolve() or args.data.resolve() in args.study.resolve().parents:
        parser.error("Keep the data release separate from H0 output")
    print(f"H0 {tasks} on {args.device} · data {args.data} · output {args.study}", flush=True)
    if args.cap_demos:
        print(f"Shampoo cap transfer study · {args.cap_demos} verified simulation demonstrations")
    if args.dry_run:
        return

    import fcntl
    import torch
    from botocore.exceptions import NoCredentialsError
    from scripts.download_dataset import main as download
    from so101.config import compose_run
    from so101.data.lerobot_download import verify_bc_release
    from so101.trainer.h0 import run_task

    if args.device == "cuda":
        if not torch.cuda.is_available():
            parser.error("H0 needs a visible CUDA GPU. Check nvidia-smi and the VM driver.")
        x = torch.randn(64, 64, device="cuda", requires_grad=True)
        (x @ x).mean().backward()
        torch.cuda.synchronize()
        print(torch.cuda.get_device_name(), torch.__version__, torch.version.cuda, flush=True)
    torch.set_num_threads(min(4, torch.get_num_threads()))
    args.study.mkdir(parents=True, exist_ok=True)
    with (args.study / "vm.lock").open("a") as lock:
        try:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            parser.error(f"An H0 job is already using {args.study}")
        cap_root = args.study / "cap-demos"
        # A verified cap archive already has its own schema, videos and checksums.
        if not args.cap_demos or not cap_root.exists():
            try:
                n = verify_bc_release(args.data, tasks)
            except (OSError, ValueError) as error:
                print(f"Checking pinned simulation files on S3 ({error})", flush=True)
                try:
                    download(["--domain", "sim", "--prefix", compose_run("download_dataset").bc_release.prefix,
                              "--output", str(args.data), *[v for task in tasks for v in ("--task", task)]])
                except NoCredentialsError:
                    parser.error("Set BC_DATA to the verified lerobot-v3-bc-v1 folder or configure the VM's "
                                 "AWS_PROFILE or Yandex S3 environment credentials.")
                n = verify_bc_release(args.data, tasks)
            print(f"Verified {n} files", flush=True)
        if args.cap_demos:
            from scripts.cap_lift import cap_release
            args.data = cap_release(args.data / "sim/lift", cap_root, args.cap_demos)
        for task in tasks:
            run_task(args, task)
    print(f"Finished. Open {args.study}/dashboard.html or share {args.study}/results.zip")


if __name__ == "__main__":
    main()
