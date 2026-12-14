"""Download a verified dataset release from the project bucket."""

import argparse
import json
import re
from pathlib import Path, PurePosixPath

from so101.config import compose_run
from so101.data.lerobot_download import download_lerobot_release
from so101.utils.s3 import download_release


ROOT = Path(__file__).resolve().parents[1]


def main(argv=None, *, default_domain=None):
    parser = argparse.ArgumentParser(
        description=__doc__,
        epilog="Set AWS_ACCESS_KEY_ID and AWS_SECRET_ACCESS_KEY in your shell, or use --profile.",
    )
    parser.add_argument("--domain", choices=("sim", "real"), help="Download one domain")
    parser.add_argument("--task", action="append", help="Download one task. Repeat to select more tasks.")
    parser.add_argument("--profile", help="AWS profile configured for Yandex Object Storage")
    parser.add_argument("--output", type=Path, help="Local release directory")
    parser.add_argument("--bucket", help="S3 bucket name")
    parser.add_argument("--prefix", help="LeRobot release prefix inside the bucket")
    parser.add_argument("--endpoint", help="S3-compatible endpoint URL")
    parser.add_argument("--version", help="Use a legacy local manifest such as v1")
    parser.add_argument("overrides", nargs="*", help="Hydra overrides for storage settings")
    args = parser.parse_args(argv)
    cfg = compose_run("download_dataset", args.overrides)
    dataset = ROOT / cfg.root
    bucket = args.bucket or cfg.bucket
    # The simulation shortcut stages exactly the datasets consumed by the BC launcher.
    use_bc = (default_domain == "sim" and args.domain != "real" and
              all(t in cfg.bc_release.tasks + cfg.bc_release.optional for t in (args.task or ())))
    prefix = (args.prefix or (cfg.bc_release.prefix if use_bc else cfg.prefix)).rstrip("/")
    domain = args.domain or default_domain
    allowed = defaults = cfg.tasks
    pin = None
    if not args.version:
        for kind, release in (("sim", cfg.bc_release), ("real", cfg.real_bc_release)):
            if prefix == release.prefix:
                if domain and domain != kind:
                    parser.error(f"{prefix} contains only the {kind} domain")
                domain = kind
                defaults = release.tasks
                allowed = list(defaults) + list(release.get("optional", []))
                pin = release.checksums_sha256
    tasks = args.task or defaults
    if not bucket or any(task not in allowed or not re.fullmatch(r"[a-zA-Z0-9_-]+", task) for task in tasks):
        parser.error(f"Supply a bucket and one of the configured tasks: {list(allowed)}")

    if args.version:
        if not args.task or len(args.task) != 1 or args.domain or args.prefix or default_domain:
            parser.error("Legacy --version requires exactly one --task. Use --domain and --prefix for LeRobot releases.")
        if not re.fullmatch(r"[a-zA-Z0-9][a-zA-Z0-9._-]*", args.version):
            parser.error("Use a release version such as v1.")
        task = args.task[0]
        manifest = dataset / "manifests" / task / f"{args.version}.json"
        if not manifest.is_file():
            parser.error(f"Missing release manifest: {manifest}")
        destination = args.output or dataset / "real" / task / args.version
    else:
        path = PurePosixPath(prefix)
        if not path.name or path.is_absolute() or path.as_posix() != prefix or ".." in path.parts or "\\" in prefix:
            parser.error("Use a relative S3 prefix such as lerobot-v3.")
        if cfg.workers < 1:
            parser.error("workers must be positive.")
        destination = args.output or dataset / path.name

    import boto3

    session = boto3.Session(profile_name=args.profile) if args.profile else boto3.Session()
    client = session.client("s3", endpoint_url=args.endpoint or cfg.endpoint, region_name=cfg.region)
    if args.version:
        files = json.loads(manifest.read_text())["files"]
        download_release(client, bucket, files, destination)
        count = len(files)
    else:
        domains = (domain,) if domain else ("real", "sim")
        collections = [(item, task) for item in domains for task in tasks]
        print(f"Staging {', '.join('/'.join(item) for item in collections)} from s3://{bucket}/{prefix}/", flush=True)

        def progress(done, total):
            if done == 1 or done % 25 == 0 or done == total:
                print(f"Verified {done}/{total} files", flush=True)

        count = download_lerobot_release(client, bucket, prefix, destination, collections,
                                         workers=cfg.workers, progress=progress, checksums_sha256=pin)
    print(f"Verified {count} files in {destination}")


if __name__ == "__main__":
    main()
