"""Browse recorded Craftax rollouts locally. Edit constants below if needed."""
import base64
import io
import json
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

import jax
import numpy as np
from PIL import Image
from craftax.craftax_classic.constants import Action
from craftax.craftax_classic.renderer import render_craftax_pixels
from craftax.craftax_env import make_craftax_env_from_name

import play

HOST, PORT = "127.0.0.1", 8766
ROLLOUT = play.ROOT / "runs" / "history10-seed-10000.jsonl"
HTML = (play.ROOT / "rollout-viewer.html").read_bytes()


class Handler(BaseHTTPRequestHandler):
    def respond(self, status, data, kind="application/json"):
        self.send_response(status)
        self.send_header("Content-Type", kind)
        self.send_header("Cache-Control", "no-store")
        self.send_header("Content-Length", str(len(data)))
        self.end_headers()
        self.wfile.write(data)

    def do_GET(self):
        if self.path == "/":
            self.respond(200, HTML, "text/html; charset=utf-8")
        elif self.path == "/rollout":
            try:
                self.respond(200, ROLLOUT.read_bytes(), "application/x-ndjson; charset=utf-8")
            except OSError as exc:
                self.respond(500, str(exc).encode(), "text/plain; charset=utf-8")
        else:
            self.respond(404, b'{}')

    def do_POST(self):
        if self.path != "/replay" or self.headers.get("Origin") not in (None, f"http://{HOST}:{PORT}", f"http://localhost:{PORT}"):
            self.respond(403, b'{}')
            return
        try:
            length = int(self.headers.get("Content-Length", "0"))
            if length <= 0 or length > 10_000_000:
                raise ValueError("Invalid rollout size")
            data = json.loads(self.rfile.read(length))
            env = make_craftax_env_from_name("Craftax-Classic-Symbolic-v1", auto_reset=False)
            params = env.default_params
            key, reset_key = jax.random.split(jax.random.PRNGKey(int(data["seed"])))
            _, state = env.reset(reset_key, params)
            render = jax.jit(lambda s: render_craftax_pixels(s, 16))
            frames = []
            for record in data["steps"]:
                # Logs describe the state before the recorded action.
                if play.observation(state) != record["observation"]:
                    raise ValueError(f"Replay diverged at step {record.get('step', len(frames))}. Check the seed and Craftax version.")
                pixels = np.asarray(render(state), dtype=np.uint8)
                image = io.BytesIO()
                Image.fromarray(pixels).save(image, format="PNG")
                frames.append(base64.b64encode(image.getvalue()).decode("ascii"))
                if record.get("error"):
                    continue
                key, step_key = jax.random.split(key)
                _, state, _, _, _ = env.step(step_key, state, Action[record["action"]].value, params)
            self.respond(200, json.dumps({"frames": frames}).encode())
        except (ValueError, KeyError, TypeError, json.JSONDecodeError) as exc:
            self.respond(400, json.dumps({"error": str(exc)}).encode())

    def log_message(self, *_args):
        pass


def main():
    server = ThreadingHTTPServer((HOST, PORT), Handler)
    print(f"Open http://{HOST}:{PORT} (Ctrl-C to stop)", flush=True)
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        server.server_close()


if __name__ == "__main__":
    main()
