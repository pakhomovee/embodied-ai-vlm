"""The launcher gives each job a fresh temporary directory for its servo library."""

from hashlib import file_digest
import json
import os
from pathlib import Path

D = Path(__file__).resolve().parent
ROOT = Path(os.environ["HOME_RUN"])


def read(path):
    return json.loads(path.read_text())


def digest(path):
    with path.open("rb") as f:
        return file_digest(f, "sha256").hexdigest()


def atomic(path, data):
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(data))
    tmp.replace(path)


def gpu():
    import torch

    if not torch.cuda.is_available():
        raise RuntimeError(
            "Fresh rollouts need CUDA and Vulkan. Use rescore.py for CPU-only validation."
        )
    return {"free_mib": torch.cuda.mem_get_info()[0] // 2**20}
