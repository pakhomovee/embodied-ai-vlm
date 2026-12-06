"""Local, single-episode Craftax spectator server. Run as a module."""
import argparse
import base64
from collections import deque
from dataclasses import fields
import io
import json
import os
import re
import secrets
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

os.environ.setdefault("JAX_PLATFORMS", "cpu")
import jax
import numpy as np
import requests
from PIL import Image
from craftax.craftax_env import make_craftax_env_from_name
from craftax.craftax_classic.constants import Action, Achievement, BlockType, CLOSE_BLOCKS, DIRECTIONS, OBS_DIM, SOLID_BLOCKS

DEFAULT_TASK = "Collect wood and craft a wooden pickaxe."
RULES_PATH = Path(__file__).resolve().parents[1] / "context.md"
ARCHIVE = RULES_PATH.parent / "exports" / "trajectories"
PAGE = Path(__file__).with_name("watch.html")
INTERNVL = "OpenGVLab/InternVL3_5-8B-HF"
INTERNVL_URL = "http://127.0.0.1:18766/decision"
MAX_OUTPUT = {INTERNVL: 384}
ACTION_TOOL = {
    "type": "function",
    "function": {
        "name": "take_action",
        "description": "Take one action in the current Craftax world.",
        "strict": True,
        "parameters": {
            "type": "object",
            "properties": {
                "goal": {"type": "string", "description": "Current long-term objective in one short sentence."},
                "plan": {"type": "array", "items": {"type": "string"},
                         "description": "One to five short remaining milestones, next milestone first."},
                "rationale": {"type": "string", "description": "One sentence explaining why the current observation supports this action."},
                "action": {"type": "string", "enum": [a.name for a in Action]},
            },
            "required": ["goal", "plan", "action", "rationale"],
            "additionalProperties": False,
        },
    },
}
DEFAULT_MODEL = INTERNVL
HISTORY_SIZE = 10
TRANSCRIPT_BYTES = 512 * 1024
def frame_url(obs):
    img = Image.fromarray(np.uint8(np.rint(np.clip(np.asarray(obs), 0, 1) * 255)))
    buf = io.BytesIO()
    img.resize((img.width * 3, img.height * 3), Image.Resampling.NEAREST).save(buf, "PNG")
    return "data:image/png;base64," + base64.b64encode(buf.getvalue()).decode()


def terrain_view(world):
    height, width = OBS_DIM
    half_y, half_x = height // 2, width // 2
    y, x = map(int, world.player_position)
    grid = np.pad(np.asarray(world.map), ((half_y, half_y), (half_x, half_x)),
                  constant_values=BlockType.OUT_OF_BOUNDS.value)
    view = grid[y:y + height, x:x + width]
    names = [[BlockType(int(tile)).name.lower() for tile in row] for row in view]
    facing = Action(int(world.player_direction))
    dy, dx = map(int, DIRECTIONS[facing.value])
    ahead = names[half_y + dy][half_x + dx]
    neighbors = []
    for move in (Action.UP, Action.DOWN, Action.LEFT, Action.RIGHT):
        row, col = map(int, DIRECTIONS[move.value])
        neighbors.append(f"{move.name}={names[half_y + row][half_x + col]}")
    trees = [f"({col - half_x},{row - half_y})"
             for row, col in np.argwhere(view == BlockType.TREE.value)]
    names[half_y][half_x] += "[YOU]"
    rows = [f"y={row - half_y:+d}: " + " ".join(tiles) for row, tiles in enumerate(names)]
    summary = (f"You are at (0,0), facing {facing.name}. Tile targeted by DO: {ahead}.\n"
               + "Adjacent terrain: " + ", ".join(neighbors)
               + "\nVisible trees (x,y): " + (", ".join(trees) or "none"))
    return summary, rows


def local_observation(world):
    summary, rows = terrain_view(world)
    y, x = map(int, world.player_position)
    half_y, half_x = np.array(OBS_DIM) // 2
    entities = []
    for group, name in ((world.zombies, "zombie"), (world.cows, "cow"),
                        (world.skeletons, "skeleton"), (world.arrows, "arrow")):
        for mob_y, mob_x in np.asarray(group.position)[np.asarray(group.mask, dtype=bool)]:
            dx, dy = int(mob_x) - x, int(mob_y) - y
            if abs(dx) <= half_x and abs(dy) <= half_y:
                entities.append(f"{name} at ({dx},{dy})")
    inventory = {item.name: int(getattr(world.inventory, item.name)) for item in fields(world.inventory)}
    return (summary + "\nMap rows run top to bottom "
            f"(y=-{half_y} to +{half_y}), tiles left to right (x=-{half_x} to +{half_x}).\n"
            + "\n".join(rows) + "\nMobs and projectiles (x,y): " + (", ".join(entities) or "none")
            + "\nInventory: " + json.dumps(inventory)
            + f"\nHealth {int(world.player_health)}, food {int(world.player_food)}, "
              f"drink {int(world.player_drink)}, energy {int(world.player_energy)}, "
              f"sleeping {bool(world.is_sleeping)}, light {float(world.light_level):.2f}.")


def messages(task, world, history, model, frame, goal, plan, rules, tile_hints=True):
    recent = "\n".join(history) or "Start of episode."
    saved_plan = "\n".join(f"{i}. {item}" for i, item in enumerate(plan, 1))
    planning = (f"Your previous goal: {goal}\nRemaining plan from last turn:\n{saved_plan}"
                if goal else "Choose your first long-term goal and plan.")
    prompt = f"Task: {task or 'Open play. Choose your own objective.'}\n{planning}\nRecent action outcomes, oldest first:\n{recent}\nCall take_action once. Include a rationale field with one short sentence linking the observation to your action."
    if model == INTERNVL and tile_hints:
        summary, _ = terrain_view(world)
        prompt += "\nLocal tile labels (relative to the player):\n" + summary
        prompt += f"\nWood inventory: {int(world.inventory.wood)}. PLACE_TABLE costs 2 wood."
    if history and history[-1].startswith("PLACE_TABLE: failed"):
        prompt += "\nThe table was not placed. Address the reported blocker before trying PLACE_TABLE again."
    if model == INTERNVL:
        content = [{"type": "text", "text": prompt},
                   {"type": "image_url", "image_url": {"url": frame}}]
    else:
        content = f"{local_observation(world)}\n{prompt}"
    return [{"role": "system", "content": rules}, {"role": "user", "content": content}]


def missing_crafting_requirements(action, world):
    tier = action.name.split("_")[1]
    materials = {"WOOD": ("wood",), "STONE": ("wood", "stone"),
                 "IRON": ("wood", "stone", "iron", "coal")}[tier]
    missing = [f"need 1 {name} (have 0)" for name in materials
               if int(getattr(world.inventory, name)) < 1]
    positions = np.asarray(world.player_position) + np.asarray(CLOSE_BLOCKS)
    valid = ((positions >= 0) & (positions < world.map.shape)).all(axis=1)
    nearby = np.asarray(world.map)[tuple(positions[valid].T)]
    stations = [BlockType.CRAFTING_TABLE]
    if tier == "IRON":
        stations.append(BlockType.FURNACE)
    for station in stations:
        if station.value not in nearby:
            missing.append("need an adjacent " + station.name.lower().replace("_", " "))
    return missing


def action_outcome(action, before, after):
    changes = []
    for item in fields(before.inventory):
        delta = int(getattr(after.inventory, item.name)) - int(getattr(before.inventory, item.name))
        if delta:
            changes.append(f"{item.name} {delta:+d}")
    if bool(before.is_sleeping) and action != Action.NOOP:
        return f"{action.name}: not executed (asleep)"
    if action in (Action.LEFT, Action.RIGHT, Action.UP, Action.DOWN):
        dy, dx = np.asarray(after.player_position) - np.asarray(before.player_position)
        result = f"succeeded, moved (dx={dx},dy={dy})" if dx or dy else "movement blocked"
        return f"{action.name}: {result}, facing {Action(int(after.player_direction)).name}"
    if action == Action.NOOP:
        return "NOOP: succeeded, waited one turn"
    if action == Action.SLEEP:
        return "SLEEP: " + ("succeeded, sleeping" if after.is_sleeping else "did not enter sleep")
    if action == Action.PLACE_TABLE:
        wood = int(before.inventory.wood)
        if int(after.inventory.wood) == wood - 2:
            return f"PLACE_TABLE: succeeded, placed crafting table, wood {wood} -> {wood - 2}"
        target = np.asarray(before.player_position) + np.asarray(DIRECTIONS[int(before.player_direction)])
        blockers = []
        if wood < 2:
            blockers.append(f"need 2 wood, have {wood} (collect {2 - wood} more before placing)")
        if np.any(target < 0) or np.any(target >= before.map.shape):
            blockers.append("target is outside the map")
        else:
            pos = tuple(target)
            tile = BlockType(int(before.map[pos]))
            if tile.value in np.asarray(SOLID_BLOCKS):
                blockers.append(f"target tile is solid ({tile.name.lower()})")
            if bool(before.mob_map[pos]):
                blockers.append("target tile is occupied")
        return "PLACE_TABLE: failed, " + (", ".join(blockers) or "placement had no effect")
    if action.name.startswith("MAKE_") and not changes:
        missing = missing_crafting_requirements(action, before)
        if missing:
            return f"{action.name}: failed, " + "; ".join(missing)
    effects = []
    if action == Action.DO:
        target = np.asarray(before.player_position) + np.asarray(DIRECTIONS[int(before.player_direction)])
        if np.all(target >= 0) and np.all(target < before.map.shape):
            pos = tuple(target)
            tile = BlockType(int(before.map[pos]))
            for name in ("zombies", "cows", "skeletons"):
                group = getattr(before, name)
                if np.any(np.asarray(group.mask) & (np.asarray(group.position) == target).all(axis=1)):
                    effects.append("hit " + name[:-1])
                    break
            else:
                if tile in (BlockType.CRAFTING_TABLE, BlockType.FURNACE):
                    return f"DO: no effect on {tile.name.lower()}; use a MAKE action beside the station"
                if tile == BlockType.WATER:
                    effects.append("drank water")
                elif tile == BlockType.RIPE_PLANT:
                    effects.append("ate ripe plant")
                elif tile in (BlockType.TREE, BlockType.STONE, BlockType.COAL, BlockType.IRON, BlockType.DIAMOND) and int(after.map[pos]) != tile.value:
                    effects.append(f"{tile.name.lower()} became {BlockType(int(after.map[pos])).name.lower()}")
                elif not changes:
                    return f"DO: faced {tile.name.lower()}; no observed effect"
        else:
            return "DO: faced outside the map; no observed effect"
    effects.extend(changes)
    return f"{action.name}: " + ("succeeded, " + ", ".join(effects) if effects else "no observed effect")


def selected_decision(choice):
    message = choice.get("message") if isinstance(choice, dict) else None
    if not isinstance(message, dict):
        raise ValueError("Model returned no action message.")
    calls = message.get("tool_calls") or []
    if choice.get("finish_reason") != "tool_calls" or not isinstance(calls, list) or len(calls) != 1:
        raise ValueError("Model did not return one complete action.")
    function = calls[0].get("function") if isinstance(calls[0], dict) else None
    if not isinstance(function, dict) or function.get("name") != "take_action":
        raise ValueError("Model returned an unexpected tool.")
    try:
        arguments = json.loads(function.get("arguments"))
    except (TypeError, ValueError) as exc:
        raise ValueError("Model returned malformed JSON for its decision.") from exc
    if not isinstance(arguments, dict) or not isinstance(arguments.get("action"), str) or arguments["action"] not in Action.__members__:
        raise ValueError("Model returned an invalid Craftax action.")
    goal, plan = arguments.get("goal"), arguments.get("plan")
    if not isinstance(goal, str) or not goal.strip():
        raise ValueError("Model returned an empty goal.")
    if not isinstance(plan, list) or not plan or not all(isinstance(item, str) and item.strip() for item in plan):
        raise ValueError("Model returned an empty or invalid plan.")
    return arguments["action"], goal.strip(), [item.strip() for item in plan]


class Viewer:
    def __init__(self):
        self.lock = threading.RLock()
        self.changed = threading.Condition(self.lock)
        self.env = make_craftax_env_from_name("Craftax-Classic-Pixels-v1", auto_reset=False)
        self.params = self.env.default_params.replace(
            spawn_cow_chance=0.0, spawn_skeleton_chance=0.0,
            spawn_zombie_base_chance=0.0, spawn_zombie_night_chance=0.0,
        )
        self.worker = None
        self.selected_model = DEFAULT_MODEL
        self.reset()

    def reset(self):
        with self.lock:
            if self.worker:
                raise ValueError("Stop the run and wait for its pending call before restarting.")
            seed = secrets.randbits(32)
            self.key, key = jax.random.split(jax.random.key(seed))
            obs, self.world = self.env.reset(key, self.params)
            self.data = dict(status="Ready", episode=None, manual=False, seed=seed, step=0, calls=0, replies=0,
                             cost=0, api_ms=0, context_turns=0, reasoning_tokens=0, model=None, actions=[], achievements=[],
                             frame=frame_url(obs), task=DEFAULT_TASK, detail="",
                             limit=int(self.params.max_timesteps), wall_s=0, selected_model=self.selected_model, tile_hints=True, goal="", plan=[], last_input="", last_image=None)
            self.history = deque(maxlen=HISTORY_SIZE)
            self.turns = deque()
            self.turn_bytes = 0
            self.started = None

    def remember_turn(self, observation, choice, result):
        call = choice["message"]["tool_calls"][0]
        # Keep the original argument string, with a matching ID on the tool result.
        call_id = call.get("id") or f"craftax_{self.data['step'] + 1}"
        message = choice["message"]
        assistant = {"role": "assistant", "content": message.get("content"), "tool_calls": [
            {"type": "function", "id": call_id, "function": call["function"]}]}
        if "reasoning_content" in message:
            assistant["reasoning_content"] = message["reasoning_content"]
        turn = [observation, assistant, {"role": "tool", "tool_call_id": call_id, "content": result}]
        size = len(json.dumps(turn).encode())
        self.turns.append((size, turn))
        self.turn_bytes += size
        while self.turn_bytes > TRANSCRIPT_BYTES:
            removed, _ = self.turns.popleft()
            self.turn_bytes -= removed

    def snapshot(self):
        with self.lock:
            data = self.data.copy()
            if self.started is not None:
                data["wall_s"] = round(time.monotonic() - self.started, 1)
            return data

    def start(self, task, limit, model=DEFAULT_MODEL, tile_hints=True, manual=False, compress=True):
        with self.lock:
            if self.data["status"] != "Ready":
                raise ValueError("Restart the environment before starting another run.")
            if not isinstance(task, str) or len(task.strip()) > 2000:
                raise ValueError("Use a task of up to 2000 characters.")
            if type(limit) is not int or not 1 <= limit <= self.params.max_timesteps:
                raise ValueError("Choose a call limit within the episode horizon.")
            if not isinstance(model, str) or model not in MAX_OUTPUT:
                raise ValueError("Choose a supported model.")
            if type(compress) is not bool:
                raise ValueError("Invalid visual compression setting.")
            if type(manual) is not bool:
                raise ValueError("Invalid playback mode.")
            if type(tile_hints) is not bool:
                raise ValueError("Tile hints must be enabled or disabled.")
            rules = RULES_PATH.read_text(encoding="utf-8")
            if not rules.strip():
                raise ValueError(f"Rules file is empty: {RULES_PATH}")
            episode = time.strftime("%Y%m%d-%H%M%S", time.gmtime()) + "-" + secrets.token_hex(4)
            directory = ARCHIVE / episode
            directory.mkdir(parents=True)
            (directory / "episode.json").write_text(json.dumps(dict(seed=self.data["seed"], task=task.strip(), model=model,
                **({"visual_stride": 0.25 if compress else 1} if model == INTERNVL else {}))))
            self.selected_model = model
            self.worker = threading.Thread(target=self.play, args=(rules,), daemon=True)
            self.data.update(task=task.strip(), limit=limit, selected_model=model, tile_hints=tile_hints, episode=episode, manual=manual, compress=compress, status="Paused" if manual else "Running")
            self.started = time.monotonic()
            self.worker.start()

    def advance(self):
        with self.changed:
            if self.data["status"] != "Paused":
                raise ValueError("Wait until the episode is paused.")
            self.data["status"] = "Running"
            self.changed.notify_all()

    def stop(self):
        with self.lock:
            if self.worker and self.data["status"] != "Stopping":
                self.data["status"] = "Stopping"
                self.changed.notify_all()

    def play(self, rules):
        outcome, detail = "Stopped", ""
        session = requests.Session()
        model = self.selected_model
        correction = ""
        try:
            while True:
                with self.lock:
                    d = self.data
                    self.changed.wait_for(lambda: d["status"] != "Paused")
                    if d["status"] == "Stopping":
                        break
                    if d["calls"] >= d["limit"]:
                        outcome, detail = "Call limit reached", correction
                        break
                    payload = {"messages": messages(d["task"], self.world, self.history, model, d["frame"], d["goal"], d["plan"], rules, d["tile_hints"])}
                    content = payload["messages"][-1]["content"]
                    if correction:
                        instruction = "\nYour last decision could not be read. Return one take_action call with valid JSON: a short goal, a plan of short strings, and one legal action."
                        if isinstance(content, list):
                            content[0]["text"] += instruction
                        else:
                            content += instruction
                            payload["messages"][-1]["content"] = content
                    if isinstance(content, list):
                        d["last_input"] = content[0]["text"]
                        d["last_image"] = content[1]["image_url"]["url"]
                    else:
                        d["last_input"] = content
                    observation = payload["messages"][-1]
                    # Keep the 8B model's visual conversation within the single GPU's memory.
                    turns = list(self.turns)[-HISTORY_SIZE:] if model == INTERNVL else self.turns
                    payload["messages"][1:1] = [message for _, turn in turns for message in turn]
                    d["context_turns"] = len(turns)
                    d["calls"] += 1
                start = time.monotonic()
                response = session.post(INTERNVL_URL, json={"messages": payload["messages"],
                                        "visual_stride": 0.25 if d["compress"] else 1},
                                        timeout=(10, 180), allow_redirects=False)
                elapsed_ms = (time.monotonic() - start) * 1000
                if response.status_code != 200:
                    raise RuntimeError(f"{model} returned HTTP {response.status_code}.")
                reply = response.json()
                with self.lock:
                    d["replies"] += 1
                    d["model"] = reply["model"]
                    d["api_ms"] += elapsed_ms
                    details = reply["usage"].get("completion_tokens_details") or {}
                    d["reasoning_tokens"] += details.get("reasoning_tokens", 0) or 0
                    if d["status"] == "Stopping":
                        break
                    choices = reply.get("choices")
                    try:
                        choice = choices[0] if isinstance(choices, list) and choices else None
                        answer, goal, plan = selected_decision(choice)
                    except ValueError as exc:
                        if correction:
                            outcome, detail = "Run ended", f"Two unreadable decisions for this turn. {exc}"
                            break
                        correction = str(exc)
                        d["detail"] = correction + " Requesting a corrected decision."
                        continue
                    correction = d["detail"] = ""
                    previous = self.world
                    self.key, key = jax.random.split(self.key)
                    obs, self.world, _, done, _ = self.env.step(
                        key, self.world, Action[answer].value, self.params)
                    result = action_outcome(Action[answer], previous, self.world)
                    self.history.append(result)
                    self.remember_turn(observation, choice, result)
                    before_frame = d["frame"]
                    d["frame"] = frame_url(obs)
                    d.update(goal=goal, plan=plan)
                    d["step"] += 1
                    d["actions"] = (d["actions"] + [answer])[-HISTORY_SIZE:]
                    d["achievements"] = [a.name for a in Achievement
                                         if np.asarray(self.world.achievements)[a.value]]
                    args = json.loads(choice["message"]["tool_calls"][0]["function"]["arguments"])
                    record = dict(step=d["step"], model=d["model"], before=before_frame, after=d["frame"],
                                  observation=d["last_input"], goal=goal, plan=plan, action=answer,
                                  rationale=args.get("rationale") or "", outcome=result, context_turns=d["context_turns"])
                    if model == INTERNVL:
                        record["visual_context"] = reply["visual_context"]
                    directory = ARCHIVE / d["episode"]
                    pending = directory / "pending.tmp"
                    pending.write_text(json.dumps(record))
                    pending.replace(directory / f"{d['step']}.json")
                    if d["manual"]:
                        d["status"] = "Paused"
                    if bool(done):
                        outcome = "Episode finished"
                        break
                    if d["calls"] >= d["limit"]:
                        outcome = "Call limit reached"
                        break
        except Exception as exc:
            with self.lock:
                if self.data["status"] != "Stopping" or self.data["calls"] > self.data["replies"]:
                    outcome, detail = "Run ended", str(exc)
        finally:
            session.close()
            with self.lock:
                self.data.update(status=outcome, detail=detail,
                                 wall_s=round(time.monotonic() - self.started, 1))
                self.started = self.worker = None


class Handler(BaseHTTPRequestHandler):
    def reply(self, body, mime="application/json", status=200):
        self.send_response(status)
        self.send_header("Content-Type", mime)
        self.send_header("Cache-Control", "no-store")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def do_GET(self):
        if self.path == "/":
            self.reply(PAGE.read_bytes(), "text/html; charset=utf-8")
        elif self.path == "/episodes":
            entries = []
            for meta in sorted(ARCHIVE.glob("*/episode.json"), reverse=True):
                count = sum(1 for _ in meta.parent.glob("[0-9]*.json"))
                if count:
                    entries.append(dict(id=meta.parent.name, steps=count, **json.loads(meta.read_text())))
            self.reply(json.dumps(entries).encode())
        elif match := re.fullmatch(r"/episodes/([0-9]{8}-[0-9]{6}-[a-f0-9]{8})/([1-9][0-9]{0,8})", self.path):
            path = ARCHIVE / match[1] / (match[2] + ".json")
            if path.is_file():
                self.reply(path.read_bytes())
            else:
                self.send_error(404)
        elif self.path == "/state":
            self.reply(json.dumps(self.server.viewer.snapshot()).encode())
        else:
            self.send_error(404)

    def do_POST(self):
        # Only the local page can issue controls. Cross-origin JSON requires preflight.
        if self.headers.get("Content-Type") != "application/json" or self.headers.get("Sec-Fetch-Site") == "cross-site":
            return self.send_error(403)
        try:
            size = int(self.headers.get("Content-Length", 0))
            if not 0 < size <= 16384:
                raise ValueError("Invalid request length.")
            data = json.loads(self.rfile.read(size))
            if not isinstance(data, dict):
                raise ValueError("Expected a JSON object.")
            viewer = self.server.viewer
            if self.path == "/start":
                viewer.start(data.get("task"), data.get("limit"), data.get("model", DEFAULT_MODEL), data.get("tile_hints", True), data.get("manual", False), data.get("compress", True))
            elif self.path == "/advance":
                viewer.advance()
            elif self.path == "/stop":
                viewer.stop()
            elif self.path == "/reset":
                viewer.reset()
            else:
                return self.send_error(404)
            self.reply(b"{}")
        except (ValueError, OSError) as exc:
            self.reply(json.dumps({"error": str(exc)}).encode(), status=400)

    def log_message(self, fmt, *args):
        if self.path != "/state":
            super().log_message(fmt, *args)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--port", type=int, default=8765)
    args = parser.parse_args()
    with ThreadingHTTPServer(("127.0.0.1", args.port), Handler) as server:
        server.viewer = Viewer()
        print(f"Craftax viewer: http://127.0.0.1:{server.server_port}", flush=True)
        try:
            server.serve_forever()
        except KeyboardInterrupt:
            pass
        finally:
            server.viewer.stop()
            worker = server.viewer.worker
            if worker:
                worker.join()


if __name__ == "__main__":
    main()
