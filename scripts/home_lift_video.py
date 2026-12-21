"""Write timestamp-paced, side-by-side policy camera views off the control thread."""

import queue
import tempfile
import threading
from pathlib import Path

import cv2 as cv
import numpy as np


class LiftVideo:
    fps = 30

    def __init__(self, log, wrist_grid):
        self.grid = wrist_grid
        with tempfile.NamedTemporaryFile(dir=log.parent, prefix=log.stem + "-", suffix=".mp4", delete=False) as file:
            self.path = Path(file.name)
        self.writer = cv.VideoWriter(str(self.path), cv.VideoWriter_fourcc(*"mp4v"), self.fps, (1280, 504))
        if not self.writer.isOpened():
            self.path.unlink(missing_ok=True)
            raise OSError(f"Could not open video encoder for {self.path}")
        self.queue = queue.Queue(maxsize=8)
        self.dropped = 0
        self.frames = 0
        self.error = None
        self.worker = threading.Thread(target=self.encode, name="Lift MP4 encoder")
        self.worker.start()

    def submit(self, stamp, step, images):
        if self.error is not None:
            raise OSError(f"Recording failed: {self.path}") from self.error
        try:
            self.queue.put_nowait((stamp, step, images))
        except queue.Full:
            self.dropped += 1

    def encode(self):
        from scripts.mt01_wrist_projection import remap_wrist

        first = previous = None
        try:
            while (item := self.queue.get()) is not None:
                stamp, step, images = item
                if first is None:
                    first = stamp
                index = round((stamp - first) * self.fps)
                while self.frames < index:
                    self.writer.write(previous)
                    self.frames += 1
                wrist = remap_wrist(images["wrist"], self.grid)
                frame = cv.cvtColor(np.hstack((images["front"], wrist)), cv.COLOR_RGB2BGR)
                frame = cv.copyMakeBorder(frame, 0, 24, 0, 0, cv.BORDER_CONSTANT, value=(20, 20, 20))
                cv.putText(frame, f"Front    Step {step}    {stamp-first:.2f} s", (8, 497),
                           cv.FONT_HERSHEY_SIMPLEX, .5, (255, 255, 255), 1, cv.LINE_AA)
                cv.putText(frame, "Wrist", (648, 497), cv.FONT_HERSHEY_SIMPLEX,
                           .5, (255, 255, 255), 1, cv.LINE_AA)
                previous = frame
                if self.frames == index:
                    self.writer.write(frame)
                    self.frames += 1
        except Exception as exc:
            self.error = exc
        finally:
            self.writer.release()

    def close(self):
        while self.worker.is_alive():
            try:
                self.queue.put(None, timeout=.1)
                break
            except queue.Full:
                continue
        self.worker.join()
        if self.error is not None:
            raise OSError(f"Could not finish {self.path}") from self.error
        if not self.frames:
            self.path.unlink(missing_ok=True)
