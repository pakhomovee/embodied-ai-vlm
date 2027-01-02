"""Pick one immutable controller configuration at process startup.

A saved evaluation carries its own revision. Changing environment variables
between queries cannot change a decision in a running process.
"""

import os
from pathlib import Path


def select_revision(requested, frozen):
    if frozen is not None and requested is not None and requested != frozen:
        raise ValueError(f"This evaluation was frozen at WALL_REVISION={frozen}")
    revision = frozen if frozen is not None else requested if requested is not None else "216"
    if revision not in ("216", "218", "221"):
        raise ValueError("WALL_REVISION must be 216, 218 or 221")
    return revision


_lock = Path(__file__).with_name("revision.txt")
REVISION = select_revision(
    os.getenv("WALL_REVISION"), _lock.read_text().strip() if _lock.exists() else None
)
VERSION = "wall-" + REVISION
UPPER_REPAIR = REVISION in ("218", "221")
EXPERIMENTAL = REVISION == "221"
