import argparse
import json
import re
from pathlib import Path

from so101.config import compose_run
from so101.utils.s3 import download_release


ROOT = Path(__file__).resolve().parents[1]


def main():
    parser = argparse.ArgumentParser(description="Download a verified course dataset release.")
    parser.add_argument("--task", required=True)
    parser.add_argument("--version", required=True)
    parser.add_argument("--bucket")
    parser.add_argument("--endpoint", default=None)
    parser.add_argument("overrides", nargs="*", help="Hydra overrides for storage settings")
    args = parser.parse_args()
    cfg = compose_run("download_dataset", args.overrides)
    dataset = ROOT / cfg.root
    bucket = args.bucket or cfg.bucket
    if not bucket or args.task not in cfg.tasks or not re.fullmatch(r"[a-zA-Z0-9_-]+", args.task):
        parser.error(f"Supply a bucket and one of the configured tasks: {list(cfg.tasks)}")
    if not re.fullmatch(r"[a-zA-Z0-9][a-zA-Z0-9._-]*", args.version):
        parser.error("Use a release version such as v1.")
    release = Path(args.task, args.version)
    manifest = dataset / "manifests" / args.task / f"{args.version}.json"
    if not manifest.is_file():
        parser.error(f"Missing release manifest: {manifest}")

    import boto3

    files = json.loads(manifest.read_text())["files"]
    client = boto3.client("s3", endpoint_url=args.endpoint or cfg.endpoint, region_name=cfg.region)
    destination = dataset / "real" / release
    download_release(client, bucket, files, destination)
    print(f"Verified {len(files)} files in {destination}")


if __name__ == "__main__":
    main()
