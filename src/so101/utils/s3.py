"""Download the files described by a versioned dataset manifest."""

from concurrent.futures import ThreadPoolExecutor, as_completed
import hashlib
import re
from pathlib import Path
from tempfile import NamedTemporaryFile


def _matches(path: Path, size: int | None, digest: str) -> bool:
    if not path.is_file() or (size is not None and path.stat().st_size != size):
        return False
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest() == digest


def download_release(client, bucket: str, files: list[dict], destination: Path, *, workers=1, progress=None) -> None:
    """Return once every listed object is verified locally. Safe to retry."""
    root = destination.resolve()
    targets = {}
    if not files:
        raise ValueError("Empty dataset manifest")
    if workers < 1:
        raise ValueError("Download workers must be positive")
    for entry in files:
        relative = Path(entry["path"])
        target = (root / relative).resolve()
        if relative.is_absolute() or root not in target.parents or target in targets:
            raise ValueError(f"Invalid or duplicate destination: {relative}")
        size, digest = entry.get("size"), entry["sha256"]
        if ("size" in entry and (type(size) is not int or size < 0)) or not re.fullmatch("[0-9a-f]{64}", digest):
            raise ValueError(f"Invalid size or SHA-256 for {relative}")
        targets[target] = (entry["key"], size, digest)

    def fetch(target, key, size, digest):
        if _matches(target, size, digest):
            return
        target.parent.mkdir(parents=True, exist_ok=True)
        with NamedTemporaryFile(dir=target.parent, delete_on_close=False) as stream:
            temp = Path(stream.name)
            client.download_fileobj(bucket, key, stream)
            stream.close()
            if not _matches(temp, size, digest):
                raise ValueError(f"Downloaded object failed verification: {key}")
            temp.replace(target)

    if workers == 1:
        for done, (target, item) in enumerate(targets.items(), 1):
            fetch(target, *item)
            if progress is not None:
                progress(done, len(targets))
        return

    with ThreadPoolExecutor(max_workers=workers) as pool:
        pending = [pool.submit(fetch, target, *item) for target, item in targets.items()]
        try:
            for done, future in enumerate(as_completed(pending), 1):
                future.result()
                if progress is not None:
                    progress(done, len(targets))
        finally:
            for future in pending:
                future.cancel()
