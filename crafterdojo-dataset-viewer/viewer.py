"""Serve local CrafterPlay frames and CrafterCaption annotations."""
import argparse
from functools import lru_cache
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import io
import json
from pathlib import Path
import pickle
import re
import shutil
import subprocess
from urllib.parse import urlsplit

ROOT = Path(__file__).resolve().parent


class CaptionUnpickler(pickle.Unpickler):
    def find_class(self, module, name):
        raise pickle.UnpicklingError(f"Unexpected caption object: {module}.{name}")


@lru_cache(maxsize=16)
def captions(path, steps):
    records = CaptionUnpickler(io.BytesIO(path.read_bytes())).load()
    return sorted(
        (start, end, text, rule)
        for (start, end), text, rule in records
        if 0 <= start < end <= steps + 1 and end - start <= 6
    )


@lru_cache(maxsize=128)
def frames(path, start, count):
    columns = min(count, 6)
    rows = (count + columns - 1) // columns
    return subprocess.check_output(
        ["ffmpeg", "-v", "error", "-i", str(path),
         "-vf", f"trim=start_frame={start}:end_frame={start + count},tile={columns}x{rows}",
         "-frames:v", "1", "-threads", "1", "-f", "image2pipe", "-c:v", "png", "-"],
        timeout=30,
    )


def episodes(root):
    found = {}
    for policy in ("survival-10B", "gatherer-10B"):
        for base in (root / "raw" / policy, root / policy):
            base = base / "Craftax-Classic-Symbolic-v1"
            for video in sorted((base / "video").glob("video_*.mp4")):
                episode = video.stem.removeprefix("video_")
                label = base / "caption" / f"episode_{episode}.pkl"
                length = base / "len" / f"len_{episode}.txt"
                if label.is_file() and length.is_file():
                    found[f"{policy}/{episode}"] = (video, label, int(length.read_text()))
    return found


class Viewer(BaseHTTPRequestHandler):
    def send_data(self, data, content_type):
        self.send_response(200)
        self.send_header("Content-Type", content_type)
        self.send_header("Content-Length", str(len(data)))
        self.end_headers()
        self.wfile.write(data)

    def send_json(self, value):
        self.send_data(json.dumps(value).encode(), "application/json")

    def do_GET(self):
        path = urlsplit(self.path).path
        if path == "/":
            self.send_data((ROOT / "index.html").read_bytes(), "text/html; charset=utf-8")
            return
        if path == "/episodes":
            self.server.episodes = episodes(self.server.data_root)
            self.send_json(list(self.server.episodes))
            return
        match = re.fullmatch(r"/(captions|frames)/([^/]+/\d{5})(?:/(\d+)/(\d+))?", path)
        if not match or match[2] not in self.server.episodes:
            self.send_error(404)
            return
        video, label, steps = self.server.episodes[match[2]]
        if match[1] == "captions" and match[3] is None:
            try:
                records = captions(label, steps)
            except (OSError, pickle.UnpicklingError, ValueError) as error:
                self.log_error("%s", error)
                self.send_error(500, "Unable to read captions")
            else:
                self.send_json({"steps": steps, "captions": records})
            return
        if match[1] == "frames" and match[3] is not None:
            start, count = int(match[3]), int(match[4])
            if 1 <= count <= 48 and start + count <= steps + 1:
                try:
                    png = frames(video, start, count)
                except (subprocess.SubprocessError, OSError) as error:
                    self.log_error("%s", error)
                else:
                    if png:
                        self.send_data(png, "image/png")
                        return
                self.send_error(500, "Unable to decode frames")
                return
        self.send_error(400)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=ROOT / "data")
    parser.add_argument("--port", type=int, default=8765)
    args = parser.parse_args()
    if not shutil.which("ffmpeg"):
        parser.error("ffmpeg is required")
    with ThreadingHTTPServer(("127.0.0.1", args.port), Viewer) as server:
        server.data_root = args.data
        server.episodes = episodes(args.data)
        print(f"http://127.0.0.1:{server.server_port} · {len(server.episodes)} episodes", flush=True)
        server.serve_forever()
