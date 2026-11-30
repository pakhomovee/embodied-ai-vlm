"""Host adapter for the installed harness queue. Job code runs only on Colab."""
import fcntl
import json
import os
from pathlib import Path
import re
import shutil
import stat
import sqlite3
from threading import Thread
import subprocess
import sys
import tarfile
import tempfile
import time
from uuid import uuid4

from codex_harness.queue import Queue, Worker
from allocation_limit import install as install_allocation_limit

BASE = Path(__file__).resolve().parent
DROP = Path("/root/workspaces/embodied-ai/gpu-queue")
STATE = BASE / "gpu-state"
CLI = "/root/.local/share/cifar-t4-demo/env/bin/colab"
# The service opens the workspace directory once, without following links.
def open_drop():
    return os.open(DROP, os.O_RDONLY | os.O_DIRECTORY | os.O_NOFOLLOW)


def publish(name, source):
    folder = open_drop()
    temp = ".host-" + uuid4().hex
    try:
        fd = os.open(temp, os.O_WRONLY | os.O_EXCL | os.O_CREAT, 0o600, dir_fd=folder)
        with os.fdopen(fd, "wb") as dest:
            shutil.copyfileobj(source, dest)
        os.replace(temp, name, src_dir_fd=folder, dst_dir_fd=folder)
    finally:
        os.close(folder)


class EmbodiedWorker(Worker):
    def prepare(self, commit, archive):
        with tempfile.TemporaryDirectory(dir=STATE) as scratch:
            root = Path(scratch)
            folder = open_drop()
            try:
                fd = os.open(commit + ".bundle", os.O_RDONLY | os.O_NOFOLLOW | os.O_NONBLOCK, dir_fd=folder)
            finally:
                os.close(folder)
            with os.fdopen(fd, "rb") as src, (root / "source.bundle").open("xb") as dest:
                info = os.fstat(src.fileno())
                if not stat.S_ISREG(info.st_mode) or info.st_nlink != 1:
                    raise ValueError("Expected a regular bundle file")
                shutil.copyfileobj(src, dest)
            subprocess.run(["git", "clone", "--bare", "-q", str(root / "source.bundle"), str(root / "repo")], check=True)
            self.config = dict(self.config, repository=str(root / "repo"))
            super().prepare(commit, archive)

    def check(self, archive):
        with tarfile.open(archive) as source:
            entries = {item.name: item for item in source}
            script = next((entries[n] for n in ("gpu_job.py", "t4_smoke.py") if n in entries), None)
            if script is None or not script.isfile():
                raise ValueError("Bundle needs gpu_job.py or t4_smoke.py at its root")
            compile(source.extractfile(script).read(), script.name, "exec")

    def run(self, archive):
        session = "embodied-queue-" + archive.stem
        folder = STATE / ("result-" + archive.stem)
        folder.mkdir()
        driver = folder / "driver.py"
        driver.write_text(REMOTE)
        marker = STATE / "active-session"
        if marker.exists():
            raise RuntimeError("Inspect previous Colab session recorded in " + str(marker))
        def call(cmd, *args, timeout=180):
            subprocess.run([CLI, "--auth", "adc", cmd, "-s", session, *map(str, args)], check=True, timeout=timeout)
        marker.write_text(session)
        call("new", "--gpu", "T4", timeout=900)
        try:
            with sqlite3.connect(STATE / "queue.sqlite") as db:
                db.execute("UPDATE colab_allocation_limit SET failures=0")
            call("upload", archive, "content/embodied-source.tar")
            try:
                call("exec", "-f", driver, "--timeout", "3600", timeout=3650)
            finally:
                for remote, suffix in [("gpu.log", ".log"), ("outputs.tar.gz", "-outputs.tar.gz")]:
                    dest = folder / remote
                    try:
                        call("download", "content/" + remote, dest)
                    except subprocess.SubprocessError:
                        if remote == "gpu.log":
                            continue
                        raise
                    with dest.open("rb") as result:
                        publish("job-" + archive.stem + suffix, result)
            call("download", "content/gpu-ok", folder / "ok")
            if (folder / "ok").read_text() != "passed":
                raise RuntimeError("Remote job did not complete")
        finally:
            call("stop")
            marker.unlink()


REMOTE = """
import os, sys, subprocess, tarfile
from pathlib import Path
root = Path('/content/embodied-src')
root.mkdir()
with tarfile.open('/content/embodied-source.tar') as archive:
    archive.extractall(root, filter='data')
out = Path('/content/embodied-results')
out.mkdir()
entry = root / 'gpu_job.py'
if not entry.exists():
    entry = root / 't4_smoke.py'
with open('/content/gpu.log', 'w') as log:
    run = subprocess.run([sys.executable, '-u', str(entry)], cwd=root,
                         env=dict(os.environ, CRAFTAX_OUTPUT_DIR=str(out)), stdout=log, stderr=subprocess.STDOUT)
with tarfile.open('/content/outputs.tar.gz', 'w:gz') as archive:
    archive.add(out, arcname='results')
run.check_returncode()
Path('/content/gpu-ok').write_text('passed')
"""


def receive(queue):
    folder = open_drop()
    try:
        names = os.listdir(folder)
    finally:
        os.close(folder)
    known = {row["sha"] for row in queue.jobs()}
    for name in sorted(names):
        if re.fullmatch("[0-9a-f]{40}\\.bundle", name) and name[:-7] not in known:
            queue.submit(name[:-7])


def recover_allocation(marker):
    """Reconcile only this queue's session, using an authenticated server inventory."""
    from colab_cli.auth import AuthProvider
    from colab_cli.common import State

    name = marker.read_text().strip()
    if not re.fullmatch(r"embodied-queue-[0-9]+", name):
        raise RuntimeError("Unexpected session marker; inspect it on the host")
    state = State()
    state.auth_provider = AuthProvider.ADC
    # The CLI's sessions command may print an empty list on authentication failure.
    # The underlying list_assignments call propagates errors instead.
    active = {a.endpoint for a in state.client.list_assignments()}
    local = state.store.list()
    tracked = local.get(name)
    if tracked and tracked.endpoint in active:
        subprocess.run([CLI, "--auth", "adc", "stop", "-s", name], check=True, timeout=90)
        active = {a.endpoint for a in state.client.list_assignments()}
        if tracked.endpoint in active:
            raise RuntimeError("Previous queue session is still allocated")
    elif active.difference(s.endpoint for s in local.values()):
        raise RuntimeError("An unnamed Colab assignment exists; ownership needs host review")
    marker.replace(marker.with_name(name + ".reconciled"))
    print(f"Reconciled {name}; dispatch can resume", flush=True)


def main():
    import io
    queue = Queue(STATE, BASE / "gpu.toml")
    with (STATE / "dispatcher.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        with queue.connect() as db:
            install_allocation_limit(db)
        marker = STATE / "active-session"
        def work(stage):
            try:
                return queue.once(stage)
            except Exception as exc:
                print(exc, file=sys.stderr, flush=True)
                return False

        def dispatch():
            while True:
                if marker.exists():
                    try:
                        recover_allocation(marker)
                    except Exception as exc:
                        print(f"Allocation reconciliation blocked: {type(exc).__name__}", flush=True)
                        time.sleep(60)
                        continue
                if work("run"):
                    continue
                time.sleep(2)

        once = "--precheck-only" in sys.argv
        if not once:
            Thread(target=dispatch, daemon=True).start()
        while True:
            receive(queue)
            work("precheck")
            status = json.dumps(queue.jobs(), indent=2).encode()
            publish("status.json", io.BytesIO(status))
            if once:
                break
            time.sleep(3)


if __name__ == "__main__":
    main()
