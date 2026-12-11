"""Download and verify the official CrafterDojo sample."""
import hashlib
import json
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
import subprocess
import time

ROOT = Path(__file__).resolve().parent
MANIFEST = ROOT.parent / "crafterdojo/upstream/docs/dataset/croissant/CrafterDojo-sample.json"


def checksum(path):
    with path.open("rb") as file:
        return hashlib.file_digest(file, "sha256").hexdigest()


def download(entry):
    target = ROOT / "data" / entry["@id"]
    if target.is_file() and checksum(target) == entry["sha256"]:
        return target
    target.parent.mkdir(parents=True, exist_ok=True)
    partial = target.with_suffix(target.suffix + ".part")
    size = int(entry["contentSize"])
    for attempt in range(8):
        if partial.is_file() and partial.stat().st_size >= size:
            if checksum(partial) == entry["sha256"]:
                partial.replace(target)
                return target
            partial.unlink()
        subprocess.run(
            ["curl", "-fLsS", "--http1.1", "--connect-timeout", "25",
             "--speed-limit", "1024", "--speed-time", "40",
             "-C", "-", "-o", str(partial), entry["contentUrl"]],
            check=False,
        )
        if partial.is_file() and partial.stat().st_size == size:
            if checksum(partial) == entry["sha256"]:
                partial.replace(target)
                return target
            partial.unlink()
        time.sleep(min(2 ** attempt, 10))
    raise RuntimeError(f"Could not verify {target.name}. Run again to resume.")


if __name__ == "__main__":
    entries = json.loads(MANIFEST.read_text())["distribution"]
    errors = []
    with ThreadPoolExecutor(max_workers=5) as pool:
        for future in as_completed([pool.submit(download, entry) for entry in entries]):
            try:
                print(future.result().relative_to(ROOT), flush=True)
            except RuntimeError as error:
                errors.append(str(error))
    if errors:
        raise SystemExit("\n".join(errors))
    print(f"Verified {len(entries)} files.")
