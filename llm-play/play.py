"""Run a local LLM on Craftax Classic. Edit the constants below to configure."""
import dataclasses
import json
import re
import time
from collections import deque
from pathlib import Path
from urllib.error import URLError
from urllib.request import Request, urlopen

import jax
import numpy as np
from craftax.craftax_classic.constants import Action, Achievement, BlockType, DIRECTIONS
from craftax.craftax_env import make_craftax_env_from_name

ROOT = Path(__file__).resolve().parent
MODEL = "qwen3:8b"
OLLAMA_URL = "http://127.0.0.1:11434/api/chat"
SEED = 10000
MAX_STEPS = 2048
HISTORY_TURNS = 3
PLAN_EVERY = 10
PLAN_REQUEST = "\n\nPLANNING TURN: begin your reply with the PLAN: line."
CONTEXT = 8192
LOG = ROOT / "runs" / f"seed-{SEED}.jsonl"

SYMBOLS = {"INVALID": "X", "OUT_OF_BOUNDS": "X", "GRASS": "G", "WATER": "W", "STONE": "S", "TREE": "T", "WOOD": "?", "PATH": "P", "COAL": "C", "IRON": "I", "DIAMOND": "D", "CRAFTING_TABLE": "B", "FURNACE": "F", "SAND": "A", "LAVA": "L", "PLANT": "p", "RIPE_PLANT": "r"}
NAMES = {v: k.lower().replace("_", " ") for k, v in SYMBOLS.items()}
NAMES.update({"O": "cow", "Z": "zombie", "K": "skeleton", "*": "arrow", "X": "unknown"})
DIRECTION_SYMBOL = {Action.LEFT.value: "<", Action.RIGHT.value: ">", Action.UP.value: "^", Action.DOWN.value: "v"}


def observation(state):
    terrain = np.asarray(state.map)
    row, col = map(int, state.player_position)
    grid = []
    for dr in range(-3, 4):
        line = []
        for dc in range(-4, 5):
            y, x = row + dr, col + dc
            line.append(SYMBOLS.get(BlockType(int(terrain[y, x])).name, "?") if 0 <= y < terrain.shape[0] and 0 <= x < terrain.shape[1] else "X")
        grid.append(line)
    for attr, symbol in (("cows", "O"), ("zombies", "Z"), ("skeletons", "K"), ("arrows", "*")):
        mobs = getattr(state, attr)
        for pos, active in zip(np.asarray(mobs.position), np.asarray(mobs.mask)):
            y, x = int(pos[0]) - row + 3, int(pos[1]) - col + 4
            if active and 0 <= y < 7 and 0 <= x < 9:
                grid[y][x] = symbol
    direction = int(state.player_direction)
    dy, dx = map(int, np.asarray(DIRECTIONS[direction]))
    facing = NAMES.get(grid[3 + dy][4 + dx], "unknown")
    nearest = {}
    for y, line in enumerate(grid):
        for x, symbol in enumerate(line):
            if (y, x) == (3, 4) or symbol in ("G", "P", "A", "X", "?"):
                continue
            dr, dc = y - 3, x - 4
            distance = abs(dr) + abs(dc)
            if symbol not in nearest or distance < nearest[symbol][0]:
                parts = ([f"{abs(dr)} {'down' if dr > 0 else 'up'}"] if dr else []) + ([f"{abs(dc)} {'right' if dc > 0 else 'left'}"] if dc else [])
                nearest[symbol] = (distance, f"{NAMES[symbol]} {' '.join(parts)}")
    grid[3][4] = DIRECTION_SYMBOL[direction]
    inv = ", ".join(f"{field.name} {int(getattr(state.inventory, field.name))}" for field in dataclasses.fields(state.inventory) if int(getattr(state.inventory, field.name))) or "empty"
    stats = ", ".join(f"{name} {int(getattr(state, 'player_' + name))}" for name in ("health", "food", "drink", "energy"))
    return ("GRID (you = " + DIRECTION_SYMBOL[direction] + ", facing " + Action(direction).name.lower() + ")\n" + "\n".join(" ".join(line) for line in grid) + "\n\nNEAR: " + (" | ".join(v[1] for v in sorted(nearest.values())) or "none") + f"\nFACING: {facing}\nSTATS: {stats} | INV: {inv}")


def is_planning_turn(step):
    return step % PLAN_EVERY == 0


def build_messages(prompt, plan, history, view, planning):
    # The system prompt is identical every turn, so Ollama can reuse its cached KV prefix.
    messages = [{"role": "system", "content": prompt}]
    if plan:
        messages.append({"role": "system", "content": "Your current long-term plan: " + plan})
    for past_view, past_answer in history:
        messages.append({"role": "user", "content": past_view})
        messages.append({"role": "assistant", "content": past_answer})
    messages.append({"role": "user", "content": view + (PLAN_REQUEST if planning else "")})
    return messages


def choose_action(prompt, plan, history, view, planning):
    messages = build_messages(prompt, plan, history, view, planning)
    payload = {"model": MODEL, "stream": False, "think": False, "messages": messages, "options": {"temperature": 0, "num_ctx": CONTEXT, "num_predict": 128}}
    request = Request(OLLAMA_URL, data=json.dumps(payload).encode(), headers={"Content-Type": "application/json"})
    try:
        with urlopen(request, timeout=300) as response:
            reply = json.load(response)
    except (URLError, TimeoutError) as exc:
        raise RuntimeError(f"Ollama request failed: {exc}. Start Ollama and pull {MODEL}.") from exc
    answer = reply["message"]["content"]
    matches = re.findall(r"(?im)^\s*ACTION:\s*([A-Z_]+)\s*$", answer)
    if len(matches) != 1 or matches[0] not in Action.__members__:
        raise ValueError(f"Invalid model response, stopping episode: {answer!r}")
    new_plan = None
    if planning:
        plans = re.findall(r"(?im)^\s*PLAN:\s*(.+?)\s*$", answer)
        if len(plans) != 1:
            raise ValueError(f"Missing PLAN on planning turn, stopping episode: {answer!r}")
        new_plan = plans[0]
    return Action[matches[0]], answer, new_plan, reply.get("prompt_eval_count")


def main():
    prompt = (ROOT / "prompt.md").read_text()
    env = make_craftax_env_from_name("Craftax-Classic-Symbolic-v1", auto_reset=False)
    params = env.default_params
    key = jax.random.PRNGKey(SEED)
    key, reset_key = jax.random.split(key)
    _, state = env.reset(reset_key, params)
    step = env.step
    history = deque(maxlen=HISTORY_TURNS)
    plan = None
    LOG.parent.mkdir(parents=True, exist_ok=True)
    start = time.monotonic()
    with LOG.open("w") as log:
        for index in range(MAX_STEPS):
            view = observation(state)
            planning = is_planning_turn(index)
            action, answer, new_plan, prompt_tokens = choose_action(prompt, plan, history, view, planning)
            if new_plan is not None:
                plan = new_plan
            history.append((view, answer))
            key, step_key = jax.random.split(key)
            _, next_state, reward, done, _ = step(step_key, state, action.value, params)
            record = {"step": index, "observation": view, "response": answer, "action": action.name, "reward": float(reward), "done": bool(done), "prompt_tokens": prompt_tokens, "plan": new_plan}
            log.write(json.dumps(record) + "\n")
            log.flush()
            state = next_state
            print(f"{index + 1}: {action.name} (health {int(state.player_health)}, prompt tokens {prompt_tokens})", flush=True)
            if done:
                break
        unlocked = [a.name.lower() for a in Achievement if bool(state.achievements[a.value])]
        summary = {"summary": True, "model": MODEL, "seed": SEED, "steps": index + 1, "done": bool(done), "achievements": unlocked, "seconds": round(time.monotonic() - start, 2)}
        log.write(json.dumps(summary) + "\n")
        print(json.dumps(summary), flush=True)


if __name__ == "__main__":
    main()
