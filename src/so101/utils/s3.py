"""Download the files described by a versioned dataset manifest."""

import hashlib
import re
from pathlib import Path
from tempfile import NamedTemporaryFile


def _matches(path: Path, size: int, digest: str) -> bool:
    if not path.is_file() or path.stat().st_size != size:
        return False
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest() == digest


def download_release(client, bucket: str, files: list[dict], destination: Path) -> None:
    """Return once every listed object is verified locally. Safe to retry."""
    root = destination.resolve()
    targets = {}
    if not files:
        raise ValueError("Empty dataset manifest")
    for entry in files:
        relative = Path(entry["path"])
        target = (root / relative).resolve()
        if relative.is_absolute() or root not in target.parents or target in targets:
            raise ValueError(f"Invalid or duplicate destination: {relative}")
        size, digest = entry["size"], entry["sha256"]
        if type(size) is not int or size < 0 or not re.fullmatch("[0-9a-f]{64}", digest):
            raise ValueError(f"Invalid size or SHA-256 for {relative}")
        targets[target] = (entry["key"], size, digest)

    for target, (key, size, digest) in targets.items():
        if _matches(target, size, digest):
            continue
        target.parent.mkdir(parents=True, exist_ok=True)
        with NamedTemporaryFile(dir=target.parent, delete_on_close=False) as stream:
            temp = Path(stream.name)
            client.download_fileobj(bucket, key, stream)
            stream.close()
            if not _matches(temp, size, digest):
                raise ValueError(f"Downloaded object failed verification: {key}")
            temp.replace(target)
