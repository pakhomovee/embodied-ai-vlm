"""Resumable offline run. Requires the original data and a working local SAPIEN renderer."""

import subprocess
import sys

from scripts.phase4.extract import OUT, ROOT
from scripts.phase4.report import filehash

if __name__ == "__main__":
    import json

    manifest = OUT / "provenance.json"
    if manifest.exists():
        miss = [
            name
            for name, checksum in json.loads(manifest.read_text())["files"].items()
            if not (ROOT / name).is_file() or filehash(ROOT / name) != checksum
        ]
        if miss:
            raise RuntimeError(
                f"Changed sources {miss[:4]}. Archive runs/phase4 before starting a new benchmark."
            )
    for name in (
        "extract",
        "reconstruct",
        "validate",
        "synthetic",
        "review",
        "physics nominal robust action",
        "tables",
        "tables --action",
        "contact_intervals",
        "spotcheck",
        "robustness",
        "benchmark",
        "render",
        "viewer",
        "report",
        "acceptance",
    ):
        stage, *args = name.split()
        subprocess.run(
            [sys.executable, "-m", "scripts.phase4." + stage, *args], check=True
        )
