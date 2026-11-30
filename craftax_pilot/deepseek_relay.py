"""Process-bound DeepSeek runs for the embodied-AI workspace (Linux)."""
import contextlib
import fcntl
import json
import os
from pathlib import Path
import tempfile
import time
import uuid

DROP = Path("/root/workspaces/embodied-ai/.deepseek-runs")
SEALS = fcntl.F_SEAL_WRITE | fcntl.F_SEAL_GROW | fcntl.F_SEAL_SHRINK | fcntl.F_SEAL_SEAL


class DeepSeekRun(contextlib.ExitStack):
    """Open one run around the entire request loop. Each new run needs approval."""
    def __init__(self, purpose, max_calls, *, drop=DROP):
        super().__init__()
        self.drop = Path(drop)
        self.purpose = purpose
        self.max_calls = max_calls
        self.seq = 0
        self.pid = os.getpid()
        self.ident = uuid.uuid4().hex
        self.used = False

    def __enter__(self):
        if self.used:
            raise RuntimeError("Create a new DeepSeekRun for each invocation")
        if self.drop == DROP:
            groups = Path("/proc/self/cgroup").read_text().splitlines()
            if any(Path(line).name.startswith("session-") and line.endswith(".scope") for line in groups):
                raise RuntimeError("Start this program from the embodied-AI Codex Chat UI; this is a login shell")
        self.used = True
        try:
            # The host reads only a sealed message owned and locked by this PID.
            self.slot = os.memfd_create("deepseek-slot")
            self.callback(os.close, self.slot)
            self.ticket = self.drop / f"{self.ident}.{self.slot}.run"
            self.reply = self.drop / (self.ident + ".reply")
            self.callback(self.reply.unlink, missing_ok=True)
            with tempfile.NamedTemporaryFile(dir=self.drop, delete=False) as tmp:
                self.lease = os.dup(tmp.fileno())
            self.callback(os.close, self.lease)
            fcntl.lockf(self.lease, fcntl.LOCK_EX)
            self._packet({"purpose": self.purpose, "max_calls": self.max_calls})
            os.rename(tmp.name, self.ticket)
            self.callback(self.ticket.unlink, missing_ok=True)
            self._wait(3650)
            return self
        except BaseException:
            self.close()
            raise

    def _packet(self, fields):
        fd = os.memfd_create("deepseek-message", os.MFD_ALLOW_SEALING)
        try:
            with os.fdopen(os.dup(fd), "wb") as out:
                out.write(json.dumps(dict(seq=self.seq, **fields), allow_nan=False).encode())
            fcntl.fcntl(fd, fcntl.F_ADD_SEALS, SEALS)
            os.dup2(fd, self.slot, inheritable=False)
        finally:
            os.close(fd)
        fcntl.lockf(self.slot, fcntl.LOCK_SH, 0, 0, os.SEEK_SET)

    def _wait(self, seconds):
        deadline = time.monotonic() + seconds
        while time.monotonic() < deadline:
            try:
                msg = json.loads(self.reply.read_bytes())
            except FileNotFoundError:
                pass
            else:
                if msg.get("seq") == self.seq or msg.get("terminal"):
                    if "error" in msg:
                        raise RuntimeError(msg["error"])
                    return msg
            time.sleep(0.1 if self.seq else 0.5)
        raise TimeoutError("DeepSeek relay did not respond; inspect the relay service and Telegram approval")

    def complete(self, messages, *, max_tokens=64):
        if os.getpid() != self.pid or not self.ticket.exists():
            raise RuntimeError("DeepSeek run belongs to its original live program")
        self.seq += 1
        self._packet({"messages": messages, "max_tokens": max_tokens})
        return self._wait(100)["response"]
