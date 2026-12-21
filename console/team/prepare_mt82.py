"""Build the round-82 inference directory from two immutable releases."""
import hashlib
from pathlib import Path
import tempfile
import shutil

from huggingface_hub import hf_hub_download

ROOT = Path(__file__).resolve().parents[2]
MODEL = "StanleyYang/so101-multitask-22854fb2"
REV = "ec79519d2e0f2fbb069cac5006db32e6d2bf976c"
RUN = "22854fb2efef489d8891df28c087a6ab"
CHECKSUM = "5b5f2977cbd7b2feb2c7709456a8e95cd2d29b03a95b25bb25786643b27b8ae0"
RUNTIME = "42c43b2590d47436a0a11063f2b0e8bc3e0efc51"
DEST = ROOT / "runs/mt06" / REV[:8]


def prepare():
    DEST.mkdir(parents=True, exist_ok=True)
    name = f"runs/{RUN}/round-000082/checkpoint.pt"
    path = DEST / name
    if not path.is_file():
        hf_hub_download(MODEL, name, revision=REV, local_dir=DEST)
    with path.open("rb") as stream:
        if hashlib.file_digest(stream, "sha256").hexdigest() != CHECKSUM:
            raise ValueError("Unexpected round-82 checkpoint checksum")
    with tempfile.TemporaryDirectory(dir=DEST) as tmp:
        folder = Path(tmp)
        for file in ("modeling_so101.py", "gripper.py", "config.json"):
            source = ROOT / "runs/mt06" / RUNTIME[:8] / file
            if not source.is_file():
                source = hf_hub_download("StanleyYang/so101-multitask-dagger-mt06-ensemble",
                                         file, revision=RUNTIME)
            shutil.copyfile(source, folder / file)
        for file in folder.iterdir():
            file.replace(DEST / file.name)
    print("Round 82 ready in", DEST)


if __name__ == "__main__":
    prepare()
