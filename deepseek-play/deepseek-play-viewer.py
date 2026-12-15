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
from urllib.parse import parse_qs, urlparse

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
        self.usage_totals = {"prompt_tokens": 0, "completion_tokens": 0, "total_tokens": 0,
                             "prompt_cache_hit_tokens": 0, "prompt_cache_miss_tokens": 0,
                             "cache_cost_usd": 0.0, "uncached_cost_usd": 0.0, "output_cost_usd": 0.0,
                             "latency_seconds": 0.0, "requests": 0}
        self.decision = None
        self.timeline = []
        self.done, self.playing, self.error = False, False, None
        (play.ROOT / "runs").mkdir(exist_ok=True)
        self.log = play.ROOT / "runs" / ("viewer-" + datetime.now().strftime("%Y%m%d-%H%M%S-%f") + ".jsonl")
        self.update_frame()
        self.timeline.append(self.timeline_entry())

    def timeline_entry(self):
        return {"frame": self.frame, "context": play.build_messages(self.prompt, self.plan, list(self.history), self.current_view, play.is_planning_turn(self.steps)),
                "step": self.steps, "reward": self.reward, "decision": self.decision,
                "achievements": [a.name.lower() for a in Achievement if bool(self.state.achievements[a.value])]}

    def update_frame(self):
        pixels = np.asarray(self.render(self.state), dtype=np.uint8)
        buf = io.BytesIO()
        Image.fromarray(pixels).save(buf, format="PNG")
        self.frame = base64.b64encode(buf.getvalue()).decode("ascii")
        self.current_view = play.observation(self.state) + "\nLAST ACTION FEEDBACK: " + self.feedback

    def snapshot(self, selected=None):
        with self.lock:
            earliest = self.timeline[0]["step"]
            item = self.timeline[-1] if selected is None else self.timeline[max(0, min(int(selected) - earliest, len(self.timeline)-1))]
            return {"frame": item["frame"], "context": item["context"], "latest": self.steps,
                    "earliest": earliest,
                    "step": item["step"], "playing": self.playing, "busy": self.busy,
                    "done": self.done, "error": self.error, "reward": item["reward"],
                    "cost_usd": self.cost_usd, "usage_totals": self.usage_totals, "decision": item["decision"],
                    "achievements": item["achievements"]}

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
                if new_plan is not None:
                    self.plan = new_plan
                    self.history.clear()
                    self.timeline.clear()
                self.history.append((view, answer))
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
                for request in requests:
                    usage = request.get("usage", {})
                    totals = self.usage_totals
                    for key in ("prompt_tokens", "completion_tokens", "total_tokens", "prompt_cache_hit_tokens", "prompt_cache_miss_tokens"):
                        totals[key] += usage.get(key, 0)
                    totals["cache_cost_usd"] += usage.get("prompt_cache_hit_tokens", 0) * play.RATES["cache_hit"] / 1_000_000
                    totals["uncached_cost_usd"] += usage.get("prompt_cache_miss_tokens", 0) * play.RATES["cache_miss"] / 1_000_000
                    totals["output_cost_usd"] += usage.get("completion_tokens", 0) * play.RATES["output"] / 1_000_000
                    totals["latency_seconds"] += request.get("latency_seconds", 0)
                    totals["requests"] += 1
                record["total_cost_usd"] = self.cost_usd
                self.decision = record
                self.timeline.append(self.timeline_entry())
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
        elif urlparse(self.path).path == "/state":
            query = parse_qs(urlparse(self.path).query)
            selected = query.get("step", [None])[0]
            self.respond(200, json.dumps(game.snapshot(selected)).encode(), "application/json")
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
