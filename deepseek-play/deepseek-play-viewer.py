"""Interactive local viewer for the text-based Craftax player."""
import base64
import io
import json
import threading
import time
import traceback
import webbrowser
from collections import deque
from datetime import datetime
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

import jax
import numpy as np
from PIL import Image
from craftax.craftax_classic.constants import Achievement
from craftax.craftax_classic.renderer import render_craftax_pixels
from craftax.craftax_env import make_craftax_env_from_name
import play

HOST, PORT = "127.0.0.1", 8765
HTML = (play.ROOT / "viewer.html").read_bytes()

class Game:
    def __init__(self):
        self.lock = threading.Lock()
        self.env = make_craftax_env_from_name("Craftax-Classic-Symbolic-v1", auto_reset=False)
        self.params = self.env.default_params
        self.render = jax.jit(lambda state: render_craftax_pixels(state, 16))
        self.prompt = (play.PROMPTS / "system.txt").read_text()
        self.busy = False
        self.reset()

    def reset(self):
        self.key, reset_key = jax.random.split(jax.random.PRNGKey(play.SEED))
        _, self.state = self.env.reset(reset_key, self.params)
        self.history = deque(maxlen=play.HISTORY_TURNS)
        self.plan = None
        self.feedback = "No previous action."
        self.steps, self.reward = 0, 0.0
        self.cost_usd = 0.0
        self.decision = None
        self.done, self.playing, self.error = False, False, None
        (play.ROOT / "runs").mkdir(exist_ok=True)
        self.log = play.ROOT / "runs" / ("viewer-" + datetime.now().strftime("%Y%m%d-%H%M%S-%f") + ".jsonl")
        self.update_frame()

    def update_frame(self):
        pixels = np.asarray(self.render(self.state), dtype=np.uint8)
        buf = io.BytesIO()
        Image.fromarray(pixels).save(buf, format="PNG")
        self.frame = base64.b64encode(buf.getvalue()).decode("ascii")
        self.current_view = play.observation(self.state) + "\nLAST ACTION FEEDBACK: " + self.feedback

    def snapshot(self):
        with self.lock:
            return {"frame": self.frame, "context": play.build_messages(self.prompt, self.plan, list(self.history), self.current_view, play.is_planning_turn(self.steps)),
                    "step": self.steps, "playing": self.playing, "busy": self.busy,
                    "done": self.done, "error": self.error, "reward": self.reward,
                    "cost_usd": self.cost_usd, "decision": self.decision,
                    "achievements": [a.name.lower() for a in Achievement if bool(self.state.achievements[a.value])]}

    def control(self, command):
        with self.lock:
            if command == "pause":
                self.playing = False
            elif command == "play" and not self.done and not self.error:
                self.playing = True
            elif command == "step" and not self.done and not self.error and not self.busy and not self.playing:
                self.busy = True
                threading.Thread(target=self.advance, daemon=True).start()
            elif command == "reset" and not self.busy:
                self.reset()
            else:
                raise ValueError("Command unavailable while busy, finished, or in error")

    def advance(self):
        requests = []
        try:
            with self.lock:
                view, history, plan = self.current_view, list(self.history), self.plan
                planning = play.is_planning_turn(self.steps)
            action, answer, new_plan, prompt_tokens = play.choose_action(self.prompt, plan, history, view, planning, requests)
            with self.lock:
                self.key, step_key = jax.random.split(self.key)
                _, next_state, reward, done, _ = self.env.step(step_key, self.state, action.value, self.params)
                self.history.append((view, answer))
                if new_plan is not None:
                    self.plan = new_plan
                self.steps += 1
                self.reward += float(reward)
                self.done = bool(done) or self.steps >= play.MAX_STEPS
                self.feedback = play.action_feedback(self.state, next_state, action)
                self.state = next_state
                self.update_frame()
                record = {"step": self.steps, "observation": view.split("\nLAST ACTION FEEDBACK: ", 1)[0], "previous_feedback": view.split("\nLAST ACTION FEEDBACK: ", 1)[-1], "response": answer,
                          "feedback": self.feedback, "action": action.name, "reward": float(reward), "done": bool(done),
                          "prompt_tokens": prompt_tokens, "plan": new_plan, "requests": requests,
                          "capped": self.steps >= play.MAX_STEPS and not bool(done)}
                record["cost_usd"] = sum(r.get("cost_usd", 0) for r in requests)
                self.cost_usd += record["cost_usd"]
                record["total_cost_usd"] = self.cost_usd
                self.decision = record
                with self.log.open("a") as log:
                    log.write(json.dumps(record) + "\n")
                if self.done:
                    self.playing = False
        except Exception as exc:
            traceback.print_exc()
            with self.lock:
                self.error = str(exc)
                self.playing = False
                cost = sum(r.get("cost_usd", 0) for r in requests)
                self.cost_usd += cost
                with self.log.open("a") as log:
                    log.write(json.dumps({"step": self.steps, "error": str(exc), "requests": requests, "cost_usd": cost, "total_cost_usd": self.cost_usd}) + "\n")
        finally:
            with self.lock:
                self.busy = False

    def loop(self):
        while True:
            with self.lock:
                start = self.playing and not self.busy and not self.done
                if start:
                    self.busy = True
            if start:
                self.advance()
            else:
                time.sleep(0.1)

class Handler(BaseHTTPRequestHandler):
    def respond(self, status, content, content_type):
        self.send_response(status)
        self.send_header("Content-Type", content_type)
        self.send_header("Cache-Control", "no-store")
        self.send_header("Content-Length", str(len(content)))
        self.end_headers()
        self.wfile.write(content)

    def do_GET(self):
        if self.path == "/":
            self.respond(200, HTML, "text/html; charset=utf-8")
        elif self.path == "/state":
            self.respond(200, json.dumps(game.snapshot()).encode(), "application/json")
        else:
            self.respond(404, b"Not found", "text/plain")

    def do_POST(self):
        if self.headers.get("Origin") not in (None, f"http://{HOST}:{PORT}", f"http://localhost:{PORT}"):
            self.respond(403, b"Forbidden", "text/plain")
            return
        if self.path not in ("/play", "/pause", "/step", "/reset"):
            self.respond(404, b"Not found", "text/plain")
            return
        try:
            game.control(self.path[1:])
            self.respond(200, b"{}", "application/json")
        except ValueError as exc:
            self.respond(409, json.dumps({"error": str(exc)}).encode(), "application/json")

    def log_message(self, *_args):
        pass

def main():
    global game
    print("Preparing Craftax viewer (first startup may take a minute)...", flush=True)
    game = Game()
    threading.Thread(target=game.loop, daemon=True).start()
    server = ThreadingHTTPServer((HOST, PORT), Handler)
    print(f"Open http://{HOST}:{PORT} (Ctrl-C to stop)", flush=True)
    webbrowser.open(f"http://{HOST}:{PORT}")
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        server.server_close()

if __name__ == "__main__":
    main()
