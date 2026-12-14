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
MODEL = "nanbeige/Nanbeige4.3-3B:q4_k_m"
OLLAMA_URL = "http://127.0.0.1:11434/api/chat"
SEED = 10000
MAX_STEPS = 2048
HISTORY_TURNS = 10
PLAN_EVERY = 10
PROMPTS = ROOT / "prompts"
PLAN_REQUEST = "\n\n" + (PROMPTS / "plan.txt").read_text().strip()
FIRST_PLAN_REQUEST = "\n\n" + (PROMPTS / "first-plan.txt").read_text().strip()
ACTION_REQUEST = "\n\n" + (PROMPTS / "action.txt").read_text().strip()
CURRENT_PLAN = (PROMPTS / "current-plan.txt").read_text().strip()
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
    return ("NEAR: " + (" | ".join(v[1] for v in sorted(nearest.values())) or "none")
            + f"\nDIRECTION: {Action(direction).name.lower()}\nFACING: {facing}\nSTATS: {stats} | INV: {inv}")


def action_feedback(before, after, action):
    """Describe observable effects without claiming uncertain interactions failed."""
    if bool(before.is_sleeping):
        return f"{action.name}: you were asleep, so your action was ignored."
    if action in (Action.LEFT, Action.RIGHT, Action.UP, Action.DOWN):
        if np.array_equal(before.player_position, after.player_position):
            return f"{action.name}: did not move; the destination was blocked (you may have turned)."
        return f"{action.name}: moved to a new cell."
    if action == Action.NOOP:
        return "NOOP: waited."
    changes = []
    for field in dataclasses.fields(before.inventory):
        old, new = int(getattr(before.inventory, field.name)), int(getattr(after.inventory, field.name))
        if old != new:
            changes.append(f"{field.name} {old} -> {new}")
    target = np.asarray(before.player_position) + np.asarray(DIRECTIONS[int(before.player_direction)])
    y, x = map(int, target)
    if 0 <= y < before.map.shape[0] and 0 <= x < before.map.shape[1]:
        old, new = int(before.map[y, x]), int(after.map[y, x])
        if old != new:
            changes.append(f"faced block {BlockType(old).name.lower()} -> {BlockType(new).name.lower()}")
    for name in ("cows", "zombies", "skeletons"):
        old_mobs, new_mobs = getattr(before, name), getattr(after, name)
        for i, (position, active) in enumerate(zip(np.asarray(old_mobs.position), np.asarray(old_mobs.mask))):
            if active and np.array_equal(position, target) and int(new_mobs.health[i]) < int(old_mobs.health[i]):
                changes.append(f"hit {name[:-1]}")
    if action == Action.SLEEP and bool(after.is_sleeping):
        changes.append("started sleeping")
    if action == Action.DO:
        for stat in ("food", "drink"):
            old, new = int(getattr(before, "player_" + stat)), int(getattr(after, "player_" + stat))
            if new > old:
                changes.append(f"{stat} {old} -> {new}")
    return f"{action.name}: " + ("; ".join(changes) + "." if changes else "no visible effect; check the target and requirements (some actions can be random or already at the cap).")


def is_planning_turn(step):
    return step % PLAN_EVERY == 0


def build_messages(prompt, plan, history, view, planning):
    # Keep one system message; the user message groups history and current state.
    previous = []
    for number, (past_view, past_answer) in enumerate(history, 1):
        previous.append(f"### Previous turn {number}: game state before action\n{past_view}\n\n### Previous turn {number}: decision and action\n{past_answer}")
    history_text = "\n\n".join(previous) if previous else "No previous actions."
    plan_text = CURRENT_PLAN.replace("{plan}", plan) if plan else "No current plan yet."
    task = (FIRST_PLAN_REQUEST if planning and plan is None else PLAN_REQUEST if planning else ACTION_REQUEST).strip()
    content = (f"## CURRENT PLAN\n{plan_text}"
               f"\n\n## ACTIONS SINCE THE CURRENT PLAN (oldest first)\n{history_text}"
               f"\n\n## CURRENT GAME STATE (before your next action)\n{view}"
               f"\n\n## YOUR TASK\n{task}")
    return [{"role": "system", "content": "# SYSTEM\n" + prompt},
            {"role": "user", "content": content}]


def model_reply(messages, requests, kind):
    payload = {"model": MODEL, "stream": False, "think": False, "messages": messages, "options": {"temperature": 0, "num_ctx": CONTEXT, "num_predict": 512 if kind == "plan" else 256}}
    entry = {"kind": kind, "payload": payload}
    requests.append(entry)
    request = Request(OLLAMA_URL, data=json.dumps(payload).encode(), headers={"Content-Type": "application/json"})
    try:
        with urlopen(request, timeout=300) as response:
            reply = json.load(response)
    except (URLError, TimeoutError) as exc:
        raise RuntimeError(f"Ollama request failed: {exc}. Start Ollama and pull {MODEL}.") from exc
    entry["response"] = reply["message"]["content"]
    return entry["response"], reply.get("prompt_eval_count")


def choose_action(prompt, plan, history, view, planning, requests):
    new_plan = None
    if planning:
        plan_reply, _ = model_reply(build_messages(prompt, plan, history, view, True), requests, "plan")
        match = re.search(r"(?im)^[ \t]*(?:#{1,6}[ \t]*)?(?:\*\*)?PLAN(?:[ \t]*\([^\n)]*\))?:?(?:\*\*)?:?[ \t]*(.*(?:\n[\s\S]*)?)", plan_reply)
        if not match:
            raise ValueError(f"Invalid plan response, stopping episode: {plan_reply!r}")
        new_plan = match.group(1).strip()
        if not new_plan:
            raise ValueError(f"Empty plan response, stopping episode: {plan_reply!r}")
        plan = new_plan
        history = []
    answer, prompt_tokens = model_reply(build_messages(prompt, plan, history, view, False), requests, "action")
    matches = re.findall(r"(?im)^\s*ACTION:[ \t]*([A-Z_]+)[ \t]*$", answer)
    if len(matches) != 1 or matches[0].upper() not in Action.__members__:
        raise ValueError(f"Invalid action response, stopping episode: {answer!r}")
    return Action[matches[0].upper()], answer, new_plan, prompt_tokens


def main():
    prompt = (PROMPTS / "system.txt").read_text()
    env = make_craftax_env_from_name("Craftax-Classic-Symbolic-v1", auto_reset=False)
    params = env.default_params
    key = jax.random.PRNGKey(SEED)
    key, reset_key = jax.random.split(key)
    _, state = env.reset(reset_key, params)
    step = env.step
    history = deque(maxlen=HISTORY_TURNS)
    plan = None
    feedback = "No previous action."
    LOG.parent.mkdir(parents=True, exist_ok=True)
    start = time.monotonic()
    with LOG.open("w") as log:
        for index in range(MAX_STEPS):
            raw_view = observation(state)
            view = raw_view + "\nLAST ACTION FEEDBACK: " + feedback
            planning = is_planning_turn(index)
            requests = []
            try:
                action, answer, new_plan, prompt_tokens = choose_action(prompt, plan, history, view, planning, requests)
            except Exception as exc:
                log.write(json.dumps({"error": str(exc), "step": index, "observation": raw_view, "previous_feedback": feedback, "requests": requests}) + "\n")
                log.flush()
                raise
            if new_plan is not None:
                plan = new_plan
                history.clear()
            history.append((view, answer))
            key, step_key = jax.random.split(key)
            _, next_state, reward, done, _ = step(step_key, state, action.value, params)
            result = action_feedback(state, next_state, action)
            record = {"step": index, "observation": raw_view, "previous_feedback": feedback, "feedback": result, "response": answer, "action": action.name, "reward": float(reward), "done": bool(done), "prompt_tokens": prompt_tokens, "plan": new_plan, "requests": requests}
            log.write(json.dumps(record) + "\n")
            log.flush()
            state = next_state
            feedback = result
            print(f"{index + 1}: {action.name} (health {int(state.player_health)}, prompt tokens {prompt_tokens})", flush=True)
            if done:
                break
        unlocked = [a.name.lower() for a in Achievement if bool(state.achievements[a.value])]
        summary = {"summary": True, "model": MODEL, "seed": SEED, "steps": index + 1, "done": bool(done), "achievements": unlocked, "seconds": round(time.monotonic() - start, 2)}
        log.write(json.dumps(summary) + "\n")
        print(json.dumps(summary), flush=True)


if __name__ == "__main__":
    main()
