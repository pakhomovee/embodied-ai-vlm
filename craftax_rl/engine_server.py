"""OpenAI-style streaming chat server around the Qwen3.5 rollout engine (one GPU per server).

    python -m craftax_rl.engine_server --model /data/models/Qwen3.5-0.8B --port 8100

Sessions: the request's "user" field names the game (the harness passes its episode directory). A new session
starts with [system, user]; each later request carries [assistant, user] and only the new user message is read (the
engine already holds the assistant's tokens). Extra request fields: max_thinking_tokens (default: max_tokens minus
max_reply_tokens), max_reply_tokens (default 20), turn (the turn's index in the game; a turn the session already
received is refused, so clients can resend after a lost connection). The final chunk reports "budget_forced".

Other endpoints: POST /v1/sessions/close {"user", "write"} (writes <user>/rollout.pt), POST /v1/weights {"path",
"version"} (safetensors file from the trainer), GET /v1/models, GET /v1/stats.
"""
import argparse
import json
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

from .engine import Engine, save_record

MODEL_NAME = "qwen3.5-0.8b-engine"


class Handler(BaseHTTPRequestHandler):
    protocol_version = "HTTP/1.1"

    def send_json(self, status, value):
        body = json.dumps(value).encode()
        self.send_response(status)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def do_GET(self):
        engine = self.server.engine
        if self.path == "/v1/models":
            return self.send_json(200, {"object": "list", "data": [{"id": self.server.model_name, "object": "model",
                                                                    "version": engine.version, "pickaxe_prefill": True, "scene_history": True}]})
        if self.path == "/v1/stats":
            st = dict(engine.stats)
            st.update(version=engine.version, sessions=len(engine.sessions), waiting=len(engine.waiting),
                      free_blocks=len(engine.free), num_blocks=engine.num_blocks,
                      swapped=sum(s.swapped is not None for s in list(engine.sessions.values())),
                      uptime=time.time() - st["started"])
            return self.send_json(200, st)
        self.send_json(404, {"error": "not found"})

    def do_POST(self):
        engine = self.server.engine
        body = json.loads(self.rfile.read(int(self.headers.get("Content-Length", 0))))
        if self.path == "/v1/sessions/scene":
            try:
                from .scene_history import warm_history
                session = Path(body["user"]).resolve()
                if session.parent.parent != self.server.scene_runs_root:
                    raise ValueError("scene session is outside the configured runs directory")
                meta = json.loads((session / "meta.json").read_text())
                scene = meta.get("scene") or {}
                if (meta["status"] != "running" or scene.get("source") != body["source"]
                        or scene.get("step") != int(body["step"]) or body["system"] != meta["system"]):
                    raise ValueError("scene request does not match the recorded branch")
                count = warm_history(engine, session, scene["source"], scene["step"], meta["system"])
            except (OSError, ValueError, RuntimeError) as exc:
                return self.send_json(400, {"error": str(exc)})
            return self.send_json(200, {"history_rounds": count})
        if self.path == "/v1/sessions/close":
            record = engine.close_session(body.get("user"), write=body.get("write", True))
            return self.send_json(200, {"closed": record is not None})
        if self.path == "/v1/sessions/record":
            # A block of a running game for the streaming trainer: rounds from_round.. so far, saved to body["path"]
            # with body["meta"] merged in.
            record = engine.block_record(body.get("user"), int(body.get("from_round", 0)))
            if record is None:
                return self.send_json(404, {"error": "no such session"})
            record.update(body.get("meta") or {})
            save_record(record, Path(body["path"]))
            return self.send_json(200, {"rounds": len(record["forced"]), "sampled": int(record["sampled"].sum())})
        if self.path == "/v1/weights":
            result = engine.load_weights(body["path"], int(body["version"]))
            return self.send_json(200 if result is True else 500, {"ok": result is True, "error": result})
        if self.path != "/v1/chat/completions":
            return self.send_json(404, {"error": "not found"})
        sid = body.get("user")
        if not sid:
            return self.send_json(400, {"error": "The 'user' field must name the episode session"})
        reply = int(body.get("max_reply_tokens", 20))
        think = int(body.get("max_thinking_tokens", int(body.get("max_tokens", 1024 + reply)) - reply))
        params = dict(max_think=think, max_reply=reply, temperature=float(body.get("temperature", 1.0)),
                      turn=body.get("turn"))
        events = engine.submit(sid, body["messages"], params)
        kind, value = events.get()
        if kind == "error":
            return self.send_json(400, {"error": value})
        self.send_response(200)
        self.send_header("Content-Type", "text/event-stream")
        self.send_header("Transfer-Encoding", "chunked")
        self.end_headers()

        def emit(obj):
            data = f"data: {json.dumps(obj) if not isinstance(obj, str) else obj}\n\n".encode()
            self.wfile.write(f"{len(data):x}\r\n".encode() + data + b"\r\n")
            self.wfile.flush()

        while True:
            if kind in ("reasoning", "content"):
                key = "reasoning_content" if kind == "reasoning" else "content"
                emit({"choices": [{"index": 0, "delta": {key: value}, "finish_reason": None}]})
            elif kind == "done":
                emit({"choices": [{"index": 0, "delta": {}, "finish_reason": value["finish_reason"]}],
                      "budget_forced": value["budget_forced"]})
                emit({"choices": [], "usage": value["usage"]})
                break
            elif kind == "error":
                emit({"error": value})
                break
            kind, value = events.get()
        emit("[DONE]")
        self.wfile.write(b"0\r\n\r\n")
        self.wfile.flush()

    def log_message(self, fmt, *args):
        pass


class Server(ThreadingHTTPServer):
    daemon_threads = True
    # The accept loop competes with the engine thread for the GIL; the default backlog of 5 overflowed under ~50
    # games and the dropped connections failed whole groups.
    request_queue_size = 1024


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--model", default="/data/models/Qwen3.5-0.8B")
    parser.add_argument("--port", type=int, default=8100)
    parser.add_argument("--max-games", type=int, default=64)
    parser.add_argument("--window-rounds", type=int, default=100)
    parser.add_argument("--weights", help="initial safetensors weights (default: the base checkpoint)")
    parser.add_argument("--scene-runs-root", type=Path, default=Path("runs"))
    parser.add_argument("--version", type=int, default=0)
    parser.add_argument("--no-cuda-graphs", action="store_true")
    parser.add_argument("--name", default=MODEL_NAME, help="model id reported by /v1/models")
    parser.add_argument("--max-round-tokens", type=int, default=1600, help="longest round (prompt + thinking + reply)")
    parser.add_argument("--window-tokens", type=int, help="also evict rounds to keep the window under this many tokens")
    args = parser.parse_args()
    engine = Engine(args.model, "cuda:0", max_games=args.max_games, window_rounds=args.window_rounds,
                    use_graphs=not args.no_cuda_graphs, max_round_tokens=args.max_round_tokens,
                    window_tokens=args.window_tokens)
    if args.weights:
        engine._load_weights(args.weights)
        engine.version = args.version
    engine.start()
    with Server(("127.0.0.1", args.port), Handler) as server:
        server.engine = engine
        server.model_name = args.name
        server.scene_runs_root = args.scene_runs_root.resolve()
        print(f"engine on http://127.0.0.1:{args.port} ({engine.num_blocks * 64:,} KV tokens, "
              f"{args.max_games} sessions, window {args.window_rounds} rounds)", flush=True)
        server.serve_forever()


if __name__ == "__main__":
    main()
