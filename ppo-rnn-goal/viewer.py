"""Serve an interactive local viewer for the goal-conditioned PPO-RNN."""
import json
import base64
import io
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from threading import Lock
from urllib.parse import urlsplit

import jax
import jax.numpy as jnp
import numpy as np
from craftax.craftax_classic.constants import Action
from craftax.craftax_classic import renderer
from craftax.craftax_classic.constants import BLOCK_PIXEL_SIZE_IMG
from PIL import Image

from data import GOAL_IDS, NEUTRAL
from policy import GoalPolicy

ROOT = Path(__file__).resolve().parent
ADAPTER = ROOT / "hpc-artifacts" / "adapter.msgpack"


class Session:
    def __init__(self):
        self.lock = Lock()
        self.env, self.expert = load_rollouts().load_expert(CONFIG)
        self.params = self.env.default_params
        self.policy = GoalPolicy(self.expert, self.env.action_space(self.params).n)
        if hasattr(renderer, "make_craftax_pixel_renderer"):
            self.render = jax.jit(renderer.make_craftax_pixel_renderer(BLOCK_PIXEL_SIZE_IMG))
        else:
            self.render = jax.jit(lambda state: renderer.render_craftax_pixels(state, BLOCK_PIXEL_SIZE_IMG))
        self.adapter = (self.policy.load_adapter(ADAPTER) if ADAPTER.is_file()
                        else self.policy.init_adapter(jax.random.PRNGKey(0)))
        self.step_fn = jax.jit(self.env.step)
        self.reset(0, NEUTRAL)

    def reset(self, seed, goal):
        self.key = jax.random.PRNGKey(seed)
        self.key, reset_key = jax.random.split(self.key)
        self.obs, self.state = self.env.reset(reset_key, self.params)
        self.hidden = self.expert.init_hidden(1)
        self.done = False
        self.goal = goal
        self.steps = 0
        return self.snapshot()

    def snapshot(self):
        from observation import symbolic
        state = symbolic(self.state)
        buffer = io.BytesIO()
        Image.fromarray(np.asarray(self.render(self.state), dtype=np.uint8)).save(buffer, format="PNG")
        goal = next(name for name, value in GOAL_IDS.items() if value == self.goal)
        return {"observation": state, "frame": "data:image/png;base64," + base64.b64encode(buffer.getvalue()).decode("ascii"),
                "steps": self.steps, "done": bool(self.done), "goal": goal,
                "adapter_loaded": ADAPTER.is_file()}

    def step(self, goal):
        if self.done:
            return self.snapshot()
        self.goal = goal
        self.key, action_key, env_key = jax.random.split(self.key, 3)
        action, self.hidden = self.policy.act(
            self.adapter, self.obs[None], jnp.asarray([False]), self.hidden,
            action_key, jnp.asarray([goal]),
        )
        action = int(action[0])
        self.obs, self.state, _, done, _ = self.step_fn(env_key, self.state, action, self.params)
        self.done = bool(done)
        self.steps += 1
        result = self.snapshot()
        result["action"] = Action(action).name.lower()
        return result


def load_config():
    # Keep one shared definition of the expert checkpoint used by training.
    import sys
    sys.path.insert(0, str(ROOT.parent / "rollout-dataset"))
    import generate
    return generate.Config()


def load_rollouts():
    import sys
    sys.path.insert(0, str(ROOT.parent / "rollout-dataset"))
    import generate
    return generate


class Viewer(BaseHTTPRequestHandler):
    def send_json(self, value, status=200):
        data = json.dumps(value).encode()
        self.send_response(status)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(data)))
        self.end_headers()
        self.wfile.write(data)

    def do_GET(self):
        path = urlsplit(self.path).path
        if path == "/":
            data = (ROOT / "viewer.html").read_bytes()
            self.send_response(200)
            self.send_header("Content-Type", "text/html; charset=utf-8")
            self.send_header("Content-Length", str(len(data)))
            self.end_headers()
            self.wfile.write(data)
        elif path == "/goals":
            self.send_json({"goals": [{"id": k, "label": k.replace("_", " ").title()}
                                       for k in GOAL_IDS], "actions": [a.name.lower() for a in Action]})
        else:
            self.send_error(404)

    def do_POST(self):
        try:
            request = json.loads(self.rfile.read(int(self.headers.get("Content-Length", 0))))
            goal = GOAL_IDS.get(request.get("goal", "neutral"), NEUTRAL)
            with self.server.session.lock:
                if urlsplit(self.path).path == "/reset":
                    result = self.server.session.reset(int(request.get("seed", 0)), goal)
                elif urlsplit(self.path).path == "/step":
                    result = self.server.session.step(goal)
                else:
                    self.send_error(404)
                    return
            self.send_json(result)
        except Exception as error:
            self.send_json({"error": str(error)}, 500)

    def log_message(self, *_):
        pass


if __name__ == "__main__":
    CONFIG = load_config()
    session = Session()
    with ThreadingHTTPServer(("127.0.0.1", 8766), Viewer) as server:
        server.session = session
        print(f"http://127.0.0.1:{server.server_port}", flush=True)
        server.serve_forever()
