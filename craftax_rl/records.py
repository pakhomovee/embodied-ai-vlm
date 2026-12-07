"""Wait for atomically published engine records before scheduling training."""
import asyncio
import time
from pathlib import Path


async def wait_for_records(directories, timeout=300.0, poll=0.5):
    """Return missing/empty records after a shared deadline; never advertise them as ready."""
    if timeout < 0 or poll <= 0:
        raise ValueError("timeout must be nonnegative and poll must be positive")
    paths = [Path(d) / "rollout.pt" for d in directories]
    deadline = time.monotonic() + timeout
    while True:
        missing = []
        for path in paths:
            try:
                ready = path.is_file() and path.stat().st_size > 0
            except OSError:
                ready = False
            if not ready:
                missing.append(str(path))
        remaining = deadline - time.monotonic()
        if not missing or remaining <= 0:
            return missing
        await asyncio.sleep(min(poll, remaining))
