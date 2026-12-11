"""Download the Lift and Stack episode trees from the team's S3 bucket."""
from concurrent.futures import ThreadPoolExecutor
from getpass import getpass
import hashlib
import os
from pathlib import Path
import shutil
from tempfile import TemporaryDirectory
from zipfile import ZipFile


BUCKET = "so-101-demos"


def download_loose_files(client, task, destination):
    root = (destination / task).resolve()
    prefix = f"{task}/"

    def fetch(obj):
        key = obj["Key"]
        path = (root / key.removeprefix(prefix)).resolve()
        if not key.startswith(prefix) or root not in path.parents or ".." in key.split("/"):
            raise ValueError(f"Unexpected object key: {key}")
        if path.is_file() and path.stat().st_size == obj["Size"]:
            with path.open("rb") as stream:
                if hashlib.file_digest(stream, "md5").hexdigest() == obj["ETag"].strip('"'):
                    return
        path.parent.mkdir(parents=True, exist_ok=True)
        client.download_file(BUCKET, key, str(path))

    files = 0
    pages = client.get_paginator("list_objects_v2").paginate(Bucket=BUCKET, Prefix=prefix)
    with ThreadPoolExecutor(max_workers=8) as pool:
        for page in pages:
            objects = [obj for obj in page.get("Contents", []) if not obj["Key"].endswith("/")]
            list(pool.map(fetch, objects))
            files += len(objects)
            print(f"{task}: {files} files checked", flush=True)
    if not files:
        raise RuntimeError(f"No files found at s3://{BUCKET}/{prefix}")


def download_task(client, task, destination):
    key = f"{task}/{task}.zip"
    try:
        client.head_object(Bucket=BUCKET, Key=key)
    except client.exceptions.ClientError as error:
        if error.response["Error"]["Code"] in {"404", "NoSuchKey", "NotFound"}:
            return download_loose_files(client, task, destination)
        raise

    destination.mkdir(parents=True, exist_ok=True)
    root = destination.resolve() / task
    with TemporaryDirectory(dir=destination) as tmp:
        archive = Path(tmp) / f"{task}.zip"
        print(f"Downloading s3://{BUCKET}/{key}", flush=True)
        client.download_file(BUCKET, key, str(archive))
        with ZipFile(archive) as zipped:
            for entry in zipped.infolist():
                if entry.is_dir():
                    continue
                path = (destination / entry.filename).resolve()
                if not entry.filename.startswith(f"{task}/") or root not in path.parents:
                    raise ValueError(f"Unexpected archive entry: {entry.filename}")
                path.parent.mkdir(parents=True, exist_ok=True)
                staged = Path(tmp) / "extracting"
                with zipped.open(entry) as source, staged.open("wb") as target:
                    shutil.copyfileobj(source, target)
                staged.replace(path)
    print(f"Extracted {key} into {root}", flush=True)


def main():
    import boto3

    key_id = os.environ.get("AWS_ACCESS_KEY_ID") or input("Yandex static access key ID: ").strip()
    secret = os.environ.get("AWS_SECRET_ACCESS_KEY") or getpass("Secret access key: ")
    client = boto3.client("s3", endpoint_url="https://storage.yandexcloud.net", region_name="ru-central1",
                          aws_access_key_id=key_id, aws_secret_access_key=secret)
    for task in ("lift", "stack"):
        download_task(client, task, Path("dataset/sim"))


if __name__ == "__main__":
    main()
