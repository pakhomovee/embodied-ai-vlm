"""Download and verify the exported LeRobot v3 release on object storage."""

import hashlib
from io import BytesIO
from pathlib import Path, PurePosixPath
import re
from tempfile import NamedTemporaryFile

from so101.utils.s3 import download_release


def download_lerobot_release(client, bucket: str, prefix: str, destination: Path, collections, *,
                             workers=1, progress=None, checksums_sha256=None) -> int:
    """Fetch the release metadata and the requested (domain, task) collections."""
    checksums = BytesIO()
    client.download_fileobj(bucket, f"{prefix}/SHA256SUMS", checksums)

    files = collection_files(checksums.getvalue(), prefix, collections, checksums_sha256)
    download_release(client, bucket, files, destination, workers=workers, progress=progress)
    with NamedTemporaryFile(dir=destination, delete_on_close=False) as stream:
        stream.write(checksums.getvalue())
        stream.close()
        Path(stream.name).replace(destination / "SHA256SUMS")
    return len(files)


def collection_files(checksums, prefix, collections, checksums_sha256):
    """Select the same pinned file set for download and offline training checks."""
    if checksums_sha256 and hashlib.sha256(checksums).hexdigest() != checksums_sha256:
        raise ValueError(f"{prefix}/SHA256SUMS differs from the pinned release")

    selected = set(collections)
    found = set()
    paths = set()
    files = []
    for line in checksums.decode("utf-8").splitlines():
        match = re.fullmatch(r"([0-9a-f]{64})  (.+)", line)
        if match is None:
            raise ValueError(f"Invalid SHA256SUMS entry: {line!r}")
        digest, name = match.groups()
        path = PurePosixPath(name)
        if (path.is_absolute() or path.as_posix() != name or ".." in path.parts or "\\" in name
                or name in {".", "SHA256SUMS"} or name in paths):
            raise ValueError(f"Invalid or duplicate SHA256SUMS path: {name!r}")
        paths.add(name)
        collection = path.parts[:2]
        if name == "manifest.json" or (len(path.parts) > 2 and collection in selected):
            files.append({"path": name, "key": f"{prefix}/{name}", "sha256": digest})
            if name != "manifest.json":
                found.add(collection)

    if "manifest.json" not in paths:
        raise ValueError("SHA256SUMS is missing manifest.json")
    if missing := selected - found:
        names = ", ".join("/".join(parts) for parts in sorted(missing))
        raise ValueError(f"Requested collections missing from SHA256SUMS: {names}")

    return files


def verify_bc_release(root, tasks, domain="sim"):
    """Fail before allocating a GPU or a run directory if local files are stale or incomplete."""
    from so101.config import compose_run

    config = compose_run("download_dataset")
    if domain not in ("sim", "real"):
        raise ValueError(f"Unknown BC release domain {domain}")
    cfg = config.bc_release if domain == "sim" else config.real_bc_release
    root = Path(root).resolve()
    selected = [(domain, task) for task in tasks]
    checksums = (root / "SHA256SUMS").read_bytes()
    files = collection_files(checksums, cfg.prefix, selected, cfg.checksums_sha256)
    for entry in files:
        path = (root / entry["path"]).resolve()
        if root not in path.parents or not path.is_file():
            raise ValueError(f"Missing or invalid LeRobot file: {path}")
        with path.open("rb") as stream:
            if hashlib.file_digest(stream, "sha256").hexdigest() != entry["sha256"]:
                raise ValueError(f"LeRobot checksum mismatch: {path}")
    return len(files)


def verify_interventions(root):
    return verify_collection(root)


def verify_collection(root):
    """Verify every file in an independently versioned local collection."""
    root = Path(root).resolve()
    sums = root / "SHA256SUMS"
    expected = {p.relative_to(root).as_posix() for p in root.rglob("*") if p.is_file() and p != sums}
    checksums = sums.read_bytes()
    for line in checksums.decode().splitlines():
        sha, _, name = line.partition("  ")
        if name not in expected or root not in (root / name).resolve().parents:
            raise ValueError(f"Unknown or duplicate collection file: {name}")
        with (root / name).open("rb") as f:
            if hashlib.file_digest(f, "sha256").hexdigest() != sha:
                raise ValueError(f"Collection checksum mismatch: {name}")
        expected.remove(name)
    if expected or not checksums:
        raise ValueError("Incomplete collection checksums")
    return hashlib.sha256(checksums).hexdigest()
