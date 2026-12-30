"""Read an unsampled multitask BC episode without a simulator or GPU."""
import hashlib
import json
import zlib

import numpy as np


def load_episode(path, *, images=True):
    """Return (metadata, arrays). The first axis is time except for calibration a,b."""
    with np.load(path, allow_pickle=False) as f:
        meta = json.loads(str(f["row"]))
        arrays = {key: f[key] for key in f.files if key not in ("row", "delta")}
        if images:
            delta = f["delta"]
            if hashlib.sha256(delta).hexdigest() != meta["sha256"]:
                raise ValueError(f"RGB checksum mismatch for {path}")
            shape = (meta["steps"], len(meta["views"]), 3, 144, 192)
            changes = np.frombuffer(zlib.decompress(delta), np.uint8).reshape(shape)
            arrays["rgb"] = np.cumsum(changes, axis=0, dtype=np.uint8)
    return meta, arrays
