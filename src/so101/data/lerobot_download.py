"""Download and verify the exported LeRobot v3 release on object storage."""

from io import BytesIO
from pathlib import Path, PurePosixPath
import re
from tempfile import NamedTemporaryFile

from so101.utils.s3 import download_release


def download_lerobot_release(client, bucket: str, prefix: str, destination: Path, collections, *,
                             workers=1, progress=None) -> int:
    """Fetch the release metadata and the requested (domain, task) collections."""
    checksums = BytesIO()
    client.download_fileobj(bucket, f"{prefix}/SHA256SUMS", checksums)

    selected = set(collections)
    found = set()
    paths = set()
    files = []
    for line in checksums.getvalue().decode("utf-8").splitlines():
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

    download_release(client, bucket, files, destination, workers=workers, progress=progress)
    with NamedTemporaryFile(dir=destination, delete_on_close=False) as stream:
        stream.write(checksums.getvalue())
        stream.close()
        Path(stream.name).replace(destination / "SHA256SUMS")
    return len(files)
