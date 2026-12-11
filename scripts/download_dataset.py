import argparse
import json
import re
from pathlib import Path

from so101.utils.s3 import download_release


DATASET = Path(__file__).resolve().parents[1] / "dataset"


def main():
    parser = argparse.ArgumentParser(description="Download a verified course dataset release.")
    parser.add_argument("--task", required=True, choices=["lift", "stack", "sort"])
    parser.add_argument("--version", required=True)
    parser.add_argument("--bucket", required=True)
    parser.add_argument("--endpoint", default="https://storage.yandexcloud.net")
    args = parser.parse_args()
    if not re.fullmatch(r"[a-zA-Z0-9][a-zA-Z0-9._-]*", args.version):
        parser.error("Use a release version such as v1.")
    release = Path(args.task, args.version)
    manifest = DATASET / "manifests" / args.task / f"{args.version}.json"
    if not manifest.is_file():
        parser.error(f"Missing release manifest: {manifest}")

    import boto3

    files = json.loads(manifest.read_text())["files"]
    client = boto3.client("s3", endpoint_url=args.endpoint, region_name="ru-central1")
    destination = DATASET / "real" / release
    download_release(client, args.bucket, files, destination)
    print(f"Verified {len(files)} files in {destination}")


if __name__ == "__main__":
    main()
