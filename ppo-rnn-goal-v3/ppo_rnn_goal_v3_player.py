"""Serve an interactive local viewer for the V3 goal-conditioned PPO-RNN."""
import base64
import io
import json
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from threading import Lock
from urllib.parse import urlsplit
import webbrowser

from flax import serialization

import jax
import jax.numpy as jnp
import numpy as np
from craftax.craftax_classic import renderer
from craftax.craftax_classic.constants import Action, BLOCK_PIXEL_SIZE_IMG
from PIL import Image

from collection import Config, GOALS, load_expert
from observation import symbolic
from policy import GoalPolicy
ROOT = Path(__file__).resolve().parent
NEUTRAL = 0
GOAL_IDS = {"neutral": NEUTRAL, **{goal.id: i for i, goal in enumerate(GOALS, 1)}}
CHECKPOINTS = (ROOT / "artifacts/1993546/best.msgpack", ROOT / "artifacts/best.msgpack")


class Session:
    def __init__(self):
        self.lock = Lock()
        self.env, self.expert = load_expert(Config())
        self.params = self.env.default_params
        self.policy = GoalPolicy(self.expert, len(GOAL_IDS))
        if hasattr(renderer, "make_craftax_pixel_renderer"):
            self.render = jax.jit(renderer.make_craftax_pixel_renderer(BLOCK_PIXEL_SIZE_IMG))
        else:
            self.render = jax.jit(lambda state: renderer.render_craftax_pixels(state, BLOCK_PIXEL_SIZE_IMG))
        checkpoint = next((path for path in CHECKPOINTS if path.is_file()), None)
        if checkpoint is None:
            raise FileNotFoundError(f"Place a trained V3 checkpoint at {CHECKPOINTS[0]} or {CHECKPOINTS[1]}")
        self.checkpoint = str(checkpoint.relative_to(ROOT))
        self.adapter = serialization.from_bytes(self.policy.init(jax.random.PRNGKey(0)),
                                                checkpoint.read_bytes())
        self.policy_step = jax.jit(self.policy.step)
        self.step_fn = jax.jit(self.env.step)
        self.reset(0, NEUTRAL)

    def reset(self, seed, goal):
        self.key = jax.random.PRNGKey(seed)
        self.key, reset_key = jax.random.split(self.key)
        self.obs, self.state = self.env.reset(reset_key, self.params)
        self.hidden = self.expert.init_hidden(1)
        self.done, self.goal, self.steps = False, goal, 0
        return self.snapshot()

    def snapshot(self):
        observation = symbolic(self.state)
        buffer = io.BytesIO()
        Image.fromarray(np.asarray(self.render(self.state), dtype=np.uint8)).save(buffer, format="PNG")
        goal = next(name for name, value in GOAL_IDS.items() if value == self.goal)
        return {
            "observation": observation,
            "frame": "data:image/png;base64," + base64.b64encode(buffer.getvalue()).decode("ascii"),
            "steps": self.steps,
            "done": bool(self.done),
            "goal": goal,
            "checkpoint": self.checkpoint,
        }

    def step(self, goal):
        if self.done:
            return self.snapshot()
        self.goal = goal
        self.key, action_key, env_key = jax.random.split(self.key, 3)
        self.hidden, logits, baseline, _ = self.policy_step(
            self.adapter, self.obs[None], jnp.asarray([False]), self.hidden, jnp.asarray([goal]))
        action = int(jax.random.categorical(action_key, baseline if goal == NEUTRAL else logits)[0])
        self.obs, self.state, _, done, _ = self.step_fn(env_key, self.state, action, self.params)
        self.done = bool(done)
        self.steps += 1
        result = self.snapshot()
        result["action"] = Action(action).name.lower()
        return result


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
            data = (ROOT / "ppo_rnn_goal_v3_player.html").read_bytes()
            self.send_response(200)
            self.send_header("Content-Type", "text/html; charset=utf-8")
            self.send_header("Content-Length", str(len(data)))
            self.end_headers()
            self.wfile.write(data)
        elif path == "/goals":
            self.send_json({"goals": [{"id": key, "label": key.replace("_", " ").title()}
                                       for key in GOAL_IDS],
                            "actions": [action.name.lower() for action in Action]})
        else:
            self.send_error(404)

    def do_POST(self):
        try:
            request = json.loads(self.rfile.read(int(self.headers.get("Content-Length", 0))))
            goal = GOAL_IDS.get(request.get("goal", "neutral"), NEUTRAL)
            with self.server.session.lock:
                path = urlsplit(self.path).path
                if path == "/reset":
                    result = self.server.session.reset(int(request.get("seed", 0)), goal)
                elif path == "/step":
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
    print("Loading the V3 policy and preparing the player…", flush=True)
    session = Session()
    with ThreadingHTTPServer(("127.0.0.1", 8768), Viewer) as server:
        server.session = session
        url = f"http://127.0.0.1:{server.server_port}"
        print(f"V3 gameplay player at {url}", flush=True)
        webbrowser.open(url)
        server.serve_forever()
