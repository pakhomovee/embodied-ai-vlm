"""Presentation takes from the two live previews. No robot or camera device I/O."""
from datetime import datetime
import json
from pathlib import Path
import queue
import shutil
import subprocess
import threading
import time

from scripts.align_iphone import ffmpeg

ROOT = Path(__file__).resolve().parents[1] / "runs" / "presentation"
FPS = 30
VIEWS = {"top": (1280, 720), "wrist": (640, 480)}
CODEC = ["-an", "-c:v", "libx264", "-threads:v", "2", "-preset", "veryfast",
         "-crf", "17", "-pix_fmt", "yuv420p", "-movflags", "+faststart"]


def encoder(path, size):
    width, height = size
    return subprocess.Popen(
        [ffmpeg(), "-nostdin", "-loglevel", "error", "-n", "-f", "rawvideo",
         "-pix_fmt", "bgr24", "-s", f"{width}x{height}", "-r", str(FPS),
         "-i", "pipe:0", "-filter_threads", "1", *CODEC, str(path)],
        stdin=subprocess.PIPE,
    )


def combine(folder):
    # Both views have the same height, original aspect ratios and no UI overlays.
    output = folder / "side-by-side.mp4"
    temp = folder / "rendering.mp4"
    subprocess.run(
        [ffmpeg(), "-nostdin", "-loglevel", "error", "-n",
         "-i", str(folder / "top.mp4"), "-i", str(folder / "wrist.mp4"),
         "-filter_complex_threads", "1", "-filter_complex",
         "[0:v]scale=1024:576,setsar=1[t];[1:v]scale=768:576,setsar=1[w];[t][w]hstack",
         *CODEC, str(temp)], check=True, timeout=180,
    )
    temp.rename(output)


class Take:
    def __init__(self, task, frames, ports, root=ROOT):
        self.folder = root / f"{task}-{datetime.now():%Y%m%d-%H%M%S-%f}"
        self.frames = frames
        self.devices = (ports["front"], ports["right_wrist"])
        self.stop = threading.Event()
        self.buffer = queue.Queue(maxsize=10)
        self.writers = {}
        self.error = None
        self.count = 0
        self.dropped = 0
        self.status = "Preparing cameras"

    def start(self):
        self.folder.mkdir(parents=True)
        if shutil.disk_usage(self.folder).free < 512 * 1024**2:
            raise OSError("Less than 512 MB free for video")
        first = self.pair()
        if first is None or any(time.monotonic() - stamp > .4 for stamp, _ in first):
            raise RuntimeError("Both live camera feeds are required for recording")
        try:
            for name, size in VIEWS.items():
                self.writers[name] = encoder(self.folder / f"{name}.mp4", size)
        except Exception:
            self.close_writers()
            raise
        self.start_time = time.monotonic()
        self.buffer.put_nowait((0, first))
        self.status = "● Recording both cameras"
        self.worker = threading.Thread(target=self.encode, daemon=False)
        self.worker.start()
        self.sampler = threading.Thread(target=self.sample, daemon=True)
        self.sampler.start()
        print("Recording", self.folder, flush=True)

    def pair(self):
        samples = tuple(self.frames.get(device) for device in self.devices)
        if any(s is None for s in samples):
            return None
        return samples

    def sample(self):
        # LocalVideo publishes immutable arrays. The sampler never blocks the
        # camera readers or the policy, even if encoding falls behind.
        i = 1
        while not self.stop.wait(max(0, self.start_time + i / FPS - time.monotonic())):
            i = max(i, round((time.monotonic() - self.start_time) * FPS))
            pair = self.pair()
            if pair is not None:
                try:
                    self.buffer.put_nowait((i, pair))
                except queue.Full:
                    pass
            i += 1

    def write(self, pair, stream):
        for (name, (w, h)), (stamp, image) in zip(VIEWS.items(), pair, strict=True):
            if image.shape != (h, w, 3) or image.dtype.name != "uint8":
                raise ValueError(f"Unexpected {name} frame format")
            self.writers[name].stdin.write(memoryview(image).cast("B"))
        stream.write(f"{self.count},{pair[0][0]-self.start_time:.6f},{pair[1][0]-self.start_time:.6f}\n")
        self.count += 1

    def close_writers(self):
        for writer in self.writers.values():
            try:
                writer.stdin.close()
            except OSError as exc:
                self.error = str(exc)
            try:
                if writer.wait(timeout=10):
                    self.error = "Camera encoder failed"
            except subprocess.TimeoutExpired:
                writer.kill()
                writer.wait()
                self.error = "Camera encoder timed out"

    def encode(self):
        try:
            with (self.folder / "timing.csv").open("x") as stream:
                stream.write("frame,top_received_s,wrist_received_s\n")
                while True:
                    item = self.buffer.get()
                    if item is None:
                        break
                    i, pair = item
                    while self.count < i:
                        self.write(previous, stream)
                        self.dropped += 1
                    self.write(pair, stream)
                    previous = pair
        except Exception as exc:
            self.error = str(exc)
            self.stop.set()
        finally:
            self.close_writers()
        if not self.error:
            self.status = "Saved both views · combining…"
            try:
                combine(self.folder)
            except Exception as exc:
                self.error = f"Side-by-side failed: {exc}"
        self.status = "Video error · see terminal" if self.error else f"Saved {self.count / FPS:.1f}s · both views"
        print(self.status, self.folder, self.error or "", flush=True)
        (self.folder / "take.json").write_text(json.dumps(
            dict(fps=FPS, frames=self.count, repeated_pairs=self.dropped, error=self.error), indent=2))

    def finish(self):
        self.status = "Saving video…"
        self.stop.set()
        self.sampler.join()
        # Flush asynchronously so Stop and torque release remain responsive.
        def flush():
            while self.worker.is_alive():
                try:
                    self.buffer.put(None, timeout=.1)
                    break
                except queue.Full:
                    continue
        threading.Thread(target=flush, daemon=False).start()
