"""Timed free-camera paths for stationary TA scenes."""
import json
import time


class Flight:
    def __init__(self, path, scene):
        self.path = path
        self.scene = scene
        self.start = None
        self.file = None

    def begin(self, camera):
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self.file = self.path.open("x", buffering=1)
        print(json.dumps({"scene": self.scene, "columns": ["seconds", "x", "y", "z", "yaw", "elevation"]}), file=self.file)
        self.start = time.monotonic()
        self.sample(camera, self.start)
        print(f"Recording {self.path}", flush=True)

    def sample(self, camera, now):
        row = [now - self.start, *camera.pose().p.tolist(), float(camera.yaw), float(camera.elevation)]
        print(json.dumps(row), file=self.file)

    def finish(self, camera):
        if self.file:
            self.sample(camera, time.monotonic())
            self.file.close()
            self.file = None
            print(f"Saved {self.path}", flush=True)
