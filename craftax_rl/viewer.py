"""Replay saved (or still running) episodes in the browser.

python -m craftax_rl.viewer --runs runs --port 8770
"""
import argparse
import json
import re
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

from .curriculum import scene_failure_reward
from .performance import performance

PAGE = Path(__file__).with_name("viewer.html")
NAME = r"[A-Za-z0-9._-]+"
EPISODE_LIMIT = 400
EPISODE_FIELDS = ("seed", "rollout", "model", "status", "steps", "episode_return", "rl_return", "penalty_total",
                  "achievements", "end_reason", "group", "version", "scene")
PERFORMANCE_TTL = 60  # seconds; the fit reads every block file of the run
_performance = {}


def read_meta(path):
    try:
        return json.loads(path.read_text())
    except (OSError, ValueError):
        return None


def deepseek_scores(episode):
    """Match the scorer's one-based turns to the viewer's zero-based steps."""
    scores = {}
    path = episode.parent / "thinking" / episode.name / "scores.jsonl"
    if path.is_file():
        with path.open() as stream:
            for line in stream:
                try:
                    row = json.loads(line)
                except ValueError:
                    continue  # The scorer may still be writing this line.
                if row["ep"] == f"qwen/s-{episode.name}":
                    score = {k: row[k] for k in ("bonus", "penalty", "thinking")}
                    score["bonus_reason"] = row.get("bonus_reason")
                    score["claims"] = [
                        {k: claim.get(k) for k in ("quote", "verdict", "evidence", "new_for_bonus")}
                        for claim in row.get("claims", [])
                    ]
                    scores[row["turn"] - 1] = score
    return scores


class Handler(BaseHTTPRequestHandler):
    def send(self, body, mime="application/json", status=200):
        self.send_response(status)
        self.send_header("Content-Type", mime)
        self.send_header("Cache-Control", "no-store")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def do_GET(self):
        root = self.server.runs
        path = self.path.split("?", 1)[0]
        if path == "/":
            return self.send(PAGE.read_bytes(), "text/html; charset=utf-8")
        if path == "/api/runs":
            # Episodes only for the selected run (training runs hold thousands); newest first, capped.
            query = dict(p.split("=", 1) for p in self.path.partition("?")[2].split("&") if "=" in p)
            selected = query.get("run")
            runs = []
            for run in sorted((d for d in root.iterdir() if d.is_dir()), key=lambda d: d.stat().st_mtime, reverse=True):
                if selected is None:
                    selected = run.name
                episodes = []
                if run.name == selected:
                    dirs = sorted((d for d in run.iterdir() if d.is_dir()), key=lambda d: d.name, reverse=True)
                    for ep in dirs[:EPISODE_LIMIT]:
                        meta = read_meta(ep / "meta.json")
                        if meta:
                            episodes.append({k: meta.get(k) for k in EPISODE_FIELDS} | {"id": ep.name})
                    episodes.sort(key=lambda e: e["id"], reverse=True)  # newest (the live games) first
                runs.append({"run": run.name, "episodes": episodes, "metrics": (run / "metrics.jsonl").exists()})
            return self.send(json.dumps(runs).encode())
        if m := re.fullmatch(rf"/api/metrics/({NAME})", path):
            f = root / m[1] / "metrics.jsonl"
            rows = [json.loads(line) for line in f.read_text().splitlines() if line.strip()] if f.exists() else []
            return self.send(json.dumps(rows).encode())
        if m := re.fullmatch(rf"/api/performance/({NAME})", path):
            run_dir = root / m[1]
            if not (run_dir / "blocks").is_dir():
                return self.send(b"null")
            made, body = _performance.get(m[1], (0, None))
            if time.time() - made > PERFORMANCE_TTL:
                body = json.dumps(performance(run_dir)).encode()
                _performance[m[1]] = (time.time(), body)
            return self.send(body)
        if m := re.fullmatch(rf"/api/episode/({NAME})/({NAME})", path):
            ep = root / m[1] / m[2]
            meta = read_meta(ep / "meta.json")
            if meta is None:
                return self.send_error(404)
            scene = meta.get("scene")
            if scene and re.fullmatch(r"g[0-9]+", scene["source"]):
                archive = read_meta(ep.parent / "scene_archive" / (scene["source"] + ".json"))
                if archive and scene.get("witness_steps"):
                    witness = scene["step"] + scene["witness_steps"] - 1
                    target = scene["target"]
                    if [witness, target] in archive["unlocks"]:
                        scene["origin_kind"] = "Recorded unlock"
                    elif any(row[:2] == [witness, target] for row in archive.get("near", [])):
                        scene["origin_kind"] = "Missed opportunity"
            if (meta.get("scene_instruction") and meta.get("end_reason") in {"scene_limit_20", "died", "time_limit"}
                    and scene_failure_reward(ep.parent, ep.name)):
                meta["terminal_training_reward"] = None
                scores = sorted((ep.parent / "blocks/scored").glob(ep.name + "-b*.json"))
                terminal = read_meta(scores[-1]) if scores else None
                if terminal and terminal.get("last"):
                    meta["terminal_training_reward"] = terminal["rewards"][-1]
            steps_file = ep / "steps.jsonl"
            steps = [json.loads(line) for line in steps_file.read_text().splitlines() if line.strip()] if steps_file.exists() else []
            if (ep.parent / "thinking" / ep.name / "enrolled").is_file():
                meta["annotate"] = True
            if meta.get("annotate"):
                scores = deepseek_scores(ep)
                for step in steps:
                    step["deepseek"] = scores.get(step["step"])
            live = read_meta(ep / "live.json") if meta.get("status") == "running" else None
            if live and steps and live["step"] < len(steps):
                live = None
            return self.send(json.dumps({"meta": meta, "steps": steps, "live": live}).encode())
        if m := re.fullmatch(rf"/frames/({NAME})/({NAME})/(\d{{6}}\.png)", path):
            frame = root / m[1] / m[2] / "frames" / m[3]
            return self.send(frame.read_bytes(), "image/png") if frame.is_file() else self.send_error(404)
        self.send_error(404)

    def log_message(self, fmt, *args):
        pass


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--runs", type=Path, default=Path("runs"))
    parser.add_argument("--port", type=int, default=8770)
    args = parser.parse_args()
    args.runs.mkdir(parents=True, exist_ok=True)
    with ThreadingHTTPServer(("127.0.0.1", args.port), Handler) as server:
        server.runs = args.runs.resolve()
        print(f"Episode viewer: http://127.0.0.1:{args.port}", flush=True)
        server.serve_forever()
