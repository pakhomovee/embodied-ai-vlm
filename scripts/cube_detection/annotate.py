"""Local MobileSAM annotation server and binary-mask export."""

import argparse
import base64
import csv
import json
import sys
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import urlparse

import cv2
import numpy as np

from .sample import DATA, ROOT

SITE = Path(__file__).with_name("annotate.html")
LABELS = DATA / "labels"
STATUS = {"visible", "occluded", "out_of_view", "unsure"}


def png(mask):
    return cv2.imencode(".png", mask)[1].tobytes()


def decode_mask(encoded):
    mask = cv2.imdecode(
        np.frombuffer(base64.b64decode(encoded, validate=True), np.uint8),
        cv2.IMREAD_UNCHANGED,
    )
    if mask is None or mask.shape[:2] != (480, 640):
        raise ValueError("Mask must be a 640 × 480 PNG")
    if mask.ndim == 3 and mask.shape[2] == 4:
        mask = mask[:, :, 3]
    if mask.ndim != 2:
        raise ValueError("Mask must have one channel or an alpha channel")
    binary = (mask > 127).astype(np.uint8) * 255
    if not binary.any():
        raise ValueError("A visible cube needs a nonempty mask")
    return binary


def load_labels(identifier):
    file = LABELS / f"{identifier}.json"
    return json.loads(file.read_text()) if file.exists() else {}


class AnnotationServer(ThreadingHTTPServer):
    def __init__(self, address):
        self.manifest = json.loads((DATA / "manifest.json").read_text())
        self.rows = {row["id"]: row for row in self.manifest["rows"]}
        self.predictor = None
        self.image_id = None
        self.model_lock = threading.Lock()
        self.save_lock = threading.Lock()
        LABELS.mkdir(exist_ok=True)
        super().__init__(address, Handler)

    def predict(self, identifier, points, labels, box):
        with self.model_lock:
            if self.predictor is None:
                self.initialize_model()
            if identifier != self.image_id:
                image = cv2.imread(str(ROOT / self.rows[identifier]["source"]))
                self.predictor.set_image(cv2.cvtColor(image, cv2.COLOR_BGR2RGB))
                self.image_id = identifier
            import torch

            with torch.inference_mode():
                masks, scores, _ = self.predictor.predict(
                    point_coords=np.asarray(points, dtype=np.float32)
                    if points
                    else None,
                    point_labels=np.asarray(labels, dtype=np.int32) if points else None,
                    box=np.asarray(box, dtype=np.float32) if box is not None else None,
                    multimask_output=True,
                )
            return [
                {
                    "png": base64.b64encode(png(mask.astype(np.uint8) * 255)).decode(),
                    "score": float(scores[index]),
                }
                for index in np.argsort(-scores)
                for mask in [masks[index]]
            ]

    def initialize_model(self):
        cache = ROOT / "runs/cube-detection"
        sys.path[:0] = [str(cache / "MobileSAM"), str(cache / "deps")]
        import torch
        from mobile_sam import SamPredictor, sam_model_registry

        torch.set_num_threads(5)
        checkpoint = cache / "MobileSAM/weights/mobile_sam.pt"
        model = sam_model_registry["vit_t"](checkpoint=str(checkpoint)).eval().to("cpu")
        self.predictor = SamPredictor(model)


class Handler(BaseHTTPRequestHandler):
    def reply(self, body, mime, status=200):
        self.send_response(status)
        self.send_header("Content-Type", mime)
        self.send_header("Content-Length", str(len(body)))
        self.send_header("Cache-Control", "no-store")
        self.send_header("X-Content-Type-Options", "nosniff")
        self.end_headers()
        self.wfile.write(body)

    def json(self, data, status=200):
        self.reply(json.dumps(data).encode(), "application/json", status)

    def local(self):
        port = self.server.server_port
        if self.headers.get("Host") not in {f"127.0.0.1:{port}", f"localhost:{port}"}:
            self.json({"error": "Use the local annotation URL"}, 403)
            return False
        return True

    def do_GET(self):
        if not self.local():
            return
        path = urlparse(self.path).path
        if path == "/":
            self.reply(SITE.read_bytes(), "text/html; charset=utf-8")
        elif path == "/api/manifest":
            progress = {}
            for file in LABELS.glob("*.json"):
                if file.stem in self.server.rows:
                    progress[file.stem] = {
                        k: v["status"] for k, v in load_labels(file.stem).items()
                    }
            self.json({"rows": self.server.manifest["rows"], "progress": progress})
        elif path.startswith(("/image/", "/api/labels/")):
            identifier = path.rsplit("/", 1)[-1]
            row = self.server.rows.get(identifier)
            if row is None:
                self.json({"error": "Unknown frame"}, 404)
            elif path.startswith("/image/"):
                source = ROOT / row["source"]
                self.reply(
                    source.read_bytes(),
                    "image/png" if source.suffix == ".png" else "image/jpeg",
                )
            else:
                self.json(load_labels(identifier))
        else:
            self.json({"error": "Unknown route"}, 404)

    def do_POST(self):
        if not self.local():
            return
        origin = self.headers.get("Origin")
        if origin is not None and origin != f"http://{self.headers.get('Host')}":
            self.json({"error": "Cross-origin write rejected"}, 403)
            return
        try:
            size = int(self.headers.get("Content-Length", "0"))
            if (
                not 0 < size <= 1_000_000
                or self.headers.get_content_type() != "application/json"
            ):
                raise ValueError("Expected a JSON body up to 1 MB")
            body = json.loads(self.rfile.read(size))
            identifier = body["id"]
            row = self.server.rows[identifier]
            if self.path == "/api/predict":
                points, labels, box = prompts(body)
                self.json(self.server.predict(identifier, points, labels, box))
            elif self.path == "/api/save":
                color = body["cube"]
                status = body["status"]
                if color not in row["cubes"] or status not in STATUS:
                    raise ValueError("Invalid cube or status")
                record = {
                    "status": status,
                    "partial": bool(body.get("partial"))
                    if status == "visible"
                    else False,
                }
                if status == "visible":
                    record["png"] = base64.b64encode(
                        png(decode_mask(body["png"]))
                    ).decode()
                with self.server.save_lock:
                    all_labels = load_labels(identifier)
                    all_labels[color] = record
                    file = LABELS / f"{identifier}.json"
                    temporary = file.with_suffix(".tmp")
                    temporary.write_text(json.dumps(all_labels))
                    temporary.replace(file)
                self.json({k: v["status"] for k, v in all_labels.items()})
            else:
                self.json({"error": "Unknown route"}, 404)
        except (ValueError, KeyError, TypeError) as error:
            self.json({"error": str(error)}, 400)
        except (OSError, RuntimeError, ImportError, cv2.error) as error:
            self.log_error("%s", error)
            self.json({"error": str(error)}, 500)


def prompts(body):
    points = body.get("points", [])
    labels = body.get("labels", [])
    box = body.get("box")
    if (
        len(points) != len(labels)
        or len(points) > 40
        or any(label not in (0, 1) for label in labels)
    ):
        raise ValueError("Invalid point prompts")
    if any(len(p) != 2 or not (0 <= p[0] < 640 and 0 <= p[1] < 480) for p in points):
        raise ValueError("Prompt point is outside the frame")
    if box is not None and (
        len(box) != 4
        or not (0 <= box[0] < box[2] <= 640 and 0 <= box[1] < box[3] <= 480)
    ):
        raise ValueError("Invalid box")
    if box is None and 1 not in labels:
        raise ValueError("Add a foreground point or draw a box first")
    return points, labels, box


def export():
    dest = DATA / "export"
    dest.mkdir(exist_ok=True)
    rows = json.loads((DATA / "manifest.json").read_text())["rows"]
    fields = [
        "id",
        "task",
        "episode",
        "frame",
        "camera",
        "split",
        "source",
        "cube",
        "status",
        "partial",
        "mask",
    ]
    count = 0
    with (dest / "annotations.csv").open("w") as stream:
        writer = csv.DictWriter(stream, fieldnames=fields, extrasaction="ignore")
        writer.writeheader()
        for row in rows:
            for cube, record in load_labels(row["id"]).items():
                mask_path = ""
                if record["status"] == "visible":
                    file = dest / row["split"] / f"{row['id']}-{cube}.png"
                    file.parent.mkdir(exist_ok=True)
                    file.write_bytes(base64.b64decode(record["png"]))
                    mask_path = str(file.relative_to(dest))
                writer.writerow({**row, **record, "cube": cube, "mask": mask_path})
                count += 1
    print(f"Exported {count} saved cube states to {dest}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--port", type=int, default=8765)
    parser.add_argument("--export", action="store_true")
    args = parser.parse_args()
    if args.export:
        export()
    else:
        with AnnotationServer(("127.0.0.1", args.port)) as server:
            print(f"http://127.0.0.1:{server.server_port}", flush=True)
            server.serve_forever()
