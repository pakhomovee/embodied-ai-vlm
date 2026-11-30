"""First Craftax Classic pilot. See README.md for the protocol."""
import argparse
import base64
import csv
import io
import json
import os
import random
import time
from collections import deque
from pathlib import Path

os.environ.setdefault("JAX_PLATFORMS", "cpu")
import jax
import numpy as np
import requests
from PIL import Image
from craftax.craftax_env import make_craftax_env_from_name
from craftax.craftax_classic.constants import Achievement, Action, BlockType, DIRECTIONS
from replay import replay

ACTIONS = [Action.NOOP, Action.LEFT, Action.RIGHT, Action.UP, Action.DOWN, Action.DO]
MOVES = [(Action.LEFT, 0, -1), (Action.RIGHT, 0, 1), (Action.UP, -1, 0), (Action.DOWN, 1, 0)]
PASSABLE = {item.value for item in (BlockType.GRASS, BlockType.PATH, BlockType.SAND, BlockType.WOOD)}
GOAL = "Collect wood first, then drink water. Move toward a tree or water tile to face it, then use DO."
API = {
    "openai": ("https://api.openai.com/v1/chat/completions", "OPENAI_API_KEY", "gpt-4.1-mini"),
    "deepseek": ("https://api.deepseek.com/chat/completions", "DEEPSEEK_API_KEY", "deepseek-flash"),
}

def teacher(state, has_wood):
    grid = np.asarray(state.map)
    start = tuple(map(int, state.player_position))
    facing = int(state.player_direction)
    target = BlockType.WATER.value if has_wood else BlockType.TREE.value
    occupied = np.asarray(state.mob_map)
    queue = deque([(start, None)])
    seen = {start}
    while queue:
        (y, x), first = queue.popleft()
        for move, dy, dx in MOVES:
            pos = y + dy, x + dx
            if not (0 <= pos[0] < grid.shape[0] and 0 <= pos[1] < grid.shape[1]):
                continue
            if grid[pos] == target:
                if first is not None:
                    return first
                return Action.DO if facing == move.value else move
            if pos not in seen and grid[pos] in PASSABLE and not occupied[pos]:
                seen.add(pos)
                queue.append((pos, first or move))
    return Action.NOOP

def image_of(obs):
    return Image.fromarray(np.uint8(np.rint(np.clip(np.asarray(obs), 0, 1) * 255)))

def features(img, prev):
    rgb = np.asarray(img.resize((18, 18), Image.Resampling.BOX)).astype(np.float32).ravel() / 255
    return np.r_[rgb, np.eye(len(ACTIONS), dtype=np.float32)[prev.value], np.float32(1)]

def provider_session(provider, purpose, calls):
    if provider == "deepseek":
        from deepseek_relay import DeepSeekRun

        return DeepSeekRun(purpose, calls)
    return requests.Session()

def api_move(session, provider, model, img, previous, *, goal=GOAL, actions=ACTIONS):
    endpoint, key, _ = API[provider]
    buf = io.BytesIO()
    img.resize((img.width * 3, img.height * 3), Image.Resampling.NEAREST).save(buf, format="PNG")
    url = "data:image/png;base64," + base64.b64encode(buf.getvalue()).decode()
    vocabulary = " ".join(a.name for a in actions)
    prompt = f"Craftax Classic. Goal: {goal} Previous action: {previous.name}. Return exactly one of {vocabulary}. No explanation."
    content = [{"type":"text", "text":prompt}, {"type":"image_url", "image_url":{"url":url}}]
    payload = {"model":model, "messages":[{"role":"user","content":content}]}
    if provider == "deepseek":
        payload.update(max_tokens=16, thinking={"type":"disabled"})
    else:
        payload["max_completion_tokens"] = 16
    response_ms = None
    begin = time.perf_counter()
    try:
        if provider == "deepseek":
            if model != "deepseek-flash":
                raise ValueError("The relay supports deepseek-flash")
            data = session.complete(payload["messages"], max_tokens=16)
            response_ms = data["relay_api_ms"]
        else:
            response = session.post(endpoint, headers={"Authorization": "Bearer " + os.environ[key]},
                                    json=payload, timeout=(10, 45), allow_redirects=False)
            response_ms = elapsed(begin)
            response.raise_for_status()
            data = response.json()
        answer = (data["choices"][0]["message"]["content"] or "").strip().upper()
        action = next((a for a in actions if a.name == answer), None)
        return action, ("ok" if action else "invalid_action"), response_ms, data.get("model"), data.get("usage")
    except RuntimeError as exc:
        return None, f"relay: {exc}", elapsed(begin), None, None
    except (OSError, requests.RequestException, KeyError, IndexError, ValueError, TypeError, AttributeError) as exc:
        code = getattr(getattr(exc, "response", None), "status_code", None)
        return None, f"{type(exc).__name__}:{code or ''}", response_ms if response_ms is not None else elapsed(begin), None, None

def elapsed(start):
    return round((time.perf_counter() - start) * 1000, 4)

def run(args):
    remote = args.policy in API
    train = args.policy == "train"
    if args.policy == "openai" and not os.environ.get(API[args.policy][1]):
        raise SystemExit(f"Set {API[args.policy][1]} on the machine running the pilot.")
    if remote and (args.seed != 1000 or args.episodes != 1 or args.steps > min(12, args.max_requests)):
        raise SystemExit("Live checkpoint requires one episode on seed 1000, at most 12 steps and within --max-requests.")
    args.out.mkdir(parents=True, exist_ok=False)
    mdl = args.model or (API[args.policy][2] if remote else None)
    weights = np.load(args.weights, allow_pickle=False) if args.policy in ("rgb","rgb-subgoal") else None
    env = make_craftax_env_from_name("Craftax-Classic-Pixels-v1", auto_reset=False)
    params = env.default_params
    _, state = env.reset(jax.random.key(999999), params)
    jax.block_until_ready(env.step(jax.random.key(999999), state, 0, params))
    train_x, train_y, episodes, timings, api_times = [], [], [], [], []
    examples, phases, demo_seeds, demo_ticks = [], [], [], []
    with provider_session(args.policy, "Craftax live wood and water episode", args.steps) as http, (args.out / "turns.jsonl").open("w") as log:
        for seed in range(args.seed, args.seed + args.episodes):
            key = jax.random.key(seed)
            key, reset_key = jax.random.split(key)
            obs, state = jax.block_until_ready(env.reset(reset_key, params))
            prev = Action.NOOP
            has_wood = False
            outcome = "timeout"
            rng = random.Random(seed + 9123)
            for tick in range(1, args.steps + 1):
                begin = time.perf_counter()
                img = image_of(obs)
                status, api_ms, served_model, usage = "ok", None, None, None
                if args.policy in ("teacher","train"):
                    action = teacher(state, has_wood)
                    if train:
                        train_x.append(features(img, prev))
                        train_y.append(action.value)
                        phases.append(has_wood)
                        examples.append(np.asarray(img))
                        demo_seeds.append(seed)
                        demo_ticks.append(tick)
                elif args.policy == "random":
                    action = rng.choice(ACTIONS)
                elif args.policy in ("rgb","rgb-subgoal"):
                    head = weights[int(has_wood)] if args.policy == "rgb-subgoal" else weights
                    action = ACTIONS[np.argmax(features(img, prev) @ head)]
                else:
                    action, status, api_ms, served_model, usage = api_move(http, args.policy, mdl, img, prev)
                decision_ms = elapsed(begin)
                key, step_key = jax.random.split(key)
                pre_state = state
                step_ms = None
                if action is not None:
                    start_step = time.perf_counter()
                    obs, state, _, done, _ = jax.block_until_ready(env.step(step_key, state, action.value, params))
                    step_ms = elapsed(start_step)
                total_ms = elapsed(begin)
                row = dict(seed=seed,turn=tick,action=action.name if action else None,
                           decision_ms=decision_ms,api_ms=api_ms,step_ms=step_ms,turn_ms=total_ms,
                           status=status,model=served_model,usage=usage)
                if args.frames and seed == args.seed and not remote:
                    # Offline replay annotation, collected after the policy decision.
                    pos = np.asarray(pre_state.player_position)
                    direction = int(pre_state.player_direction)
                    tile = tuple(pos + np.asarray(DIRECTIONS[direction]))
                    row.update(position=pos.tolist(), facing=Action(direction).name,
                               facing_tile=BlockType(int(pre_state.map[tile])).name)
                log.write(json.dumps(row) + "\n")
                if remote:
                    log.flush()
                if args.frames and seed == args.seed:
                    img.save(args.out / f"turn_{tick:03d}.png")
                if action is None:
                    outcome = status
                    break
                timings.append(total_ms)
                if api_ms is not None:
                    api_times.append(api_ms)
                got_water = bool(state.achievements[Achievement.COLLECT_DRINK.value])
                if got_water:
                    outcome = "success" if has_wood else "water_first"
                    break
                has_wood = bool(state.achievements[Achievement.COLLECT_WOOD.value])
                if bool(done):
                    outcome = "terminal"
                    break
                prev = action
            if args.frames and seed == args.seed:
                image_of(obs).save(args.out / "final.png")
            episodes.append(dict(seed=seed, outcome=outcome, turns=tick, wood_first=int(has_wood)))
            if remote and outcome not in {"success","water_first","terminal","timeout","invalid_action"}:
                break
    if args.frames:
        replay(args.out)
    if train:
        x = np.asarray(train_x, dtype=np.float64)
        y = np.eye(len(ACTIONS))[train_y]
        def fit(inputs, targets):
            return np.linalg.solve(inputs.T @ inputs + np.eye(inputs.shape[1]) * 0.1, inputs.T @ targets).astype(np.float32)
        np.save(args.out / "rgb_weights.npy", fit(x, y))
        phase = np.array(phases)
        if np.any(phase) and np.any(~phase):
            np.save(args.out / "subgoal_weights.npy", np.stack([fit(x[phase == p], y[phase == p]) for p in (False, True)]))
        np.savez_compressed(args.out / "demos.npz", rgb=examples, action=train_y, has_wood=phases,
                            seed=demo_seeds, turn=demo_ticks)
    with (args.out / "episodes.csv").open("w") as file:
        writer = csv.DictWriter(file,fieldnames=episodes[0].keys())
        writer.writeheader()
        writer.writerows(episodes)
    def percentiles(values):
        return dict(zip(["p50","p95"], np.percentile(values,[50,95]).round(3))) if values else {}
    summary = dict(policy=args.policy, requested_model=mdl, seed_start=args.seed,
                   episodes=len(episodes), limit=args.steps, successes=sum(e["outcome"]=="success" for e in episodes),
                   wood_first=sum(e["wood_first"] for e in episodes), valid_turns=len(timings),
                   valid_turn_ms=percentiles(timings), valid_api_ms=percentiles(api_times))
    if remote:
        attempts = [json.loads(line) for line in (args.out / "turns.jsonl").read_text().splitlines()]
        summary.update(api_calls=len(attempts),
                       invalid_replies=sum(row["status"] == "invalid_action" for row in attempts),
                       actions=[row["action"] for row in attempts if row["step_ms"] is not None],
                       outcome=episodes[0]["outcome"])
    (args.out / "summary.json").write_text(json.dumps(summary, indent=2))
    print(json.dumps(summary), flush=True)

if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("policy", choices=["train","teacher","random","rgb","rgb-subgoal",*API])
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--episodes", type=int, default=1)
    p.add_argument("--steps", type=int, default=32)
    p.add_argument("--seed", type=int, default=1000)
    p.add_argument("--weights", type=Path)
    p.add_argument("--frames", action="store_true")
    p.add_argument("--model")
    p.add_argument("--max-requests", type=int, default=32)
    args = p.parse_args()
    if args.episodes < 1 or args.steps < 1 or (args.policy in ("rgb","rgb-subgoal") and not args.weights):
        p.error("Use positive --episodes and --steps; rgb needs --weights.")
    run(args)
