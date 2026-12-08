"""One Craftax episode played by a chat model, saved step by step for the viewer."""
import asyncio
import base64
import json
import re
import time
from pathlib import Path

import httpx

from . import env as game
from . import reward_rules, curriculum
from .pickaxe_prefill import IDEA
from .prompts import RULES, THINKING_STYLE, feedback, first_turn

JSON_OBJECT = re.compile(r"\{[^{}]*\}")
# Per-turn growth of the prompt besides the kept answer: feedback text plus one 256-token image, with margin.
TURN_TOKENS = 450


def split_reply(content, reasoning=None):
    """Return (thinking, answer, finished_thinking)."""
    if reasoning is not None:
        return reasoning, content or "", True
    content = content or ""
    if "</think>" in content:
        thinking, answer = content.rsplit("</think>", 1)
        return thinking.replace("<think>", "", 1).strip(), answer.strip(), True
    if "<think>" in content:
        return content.replace("<think>", "", 1).strip(), "", False
    return "", content.strip(), True


def parse_action(answer):
    for candidate in reversed(JSON_OBJECT.findall(answer)):
        try:
            value = json.loads(candidate).get("action")
        except (ValueError, AttributeError):
            continue
        if isinstance(value, str) and value.strip().upper() in game.ACTIONS:
            return value.strip().upper()
    return None


def image_part(png):
    return {"type": "image_url", "image_url": {"url": "data:image/png;base64," + base64.b64encode(png).decode()}}


def user_turn(text, png):
    return {"role": "user", "content": [{"type": "text", "text": text}, image_part(png)]}


class Recorder:
    def __init__(self, directory, meta):
        self.dir = Path(directory)
        (self.dir / "frames").mkdir(parents=True, exist_ok=True)
        self.meta = meta
        self.save_meta()

    def save_meta(self):
        tmp = self.dir / "meta.json.tmp"
        tmp.write_text(json.dumps(self.meta, indent=2))
        tmp.replace(self.dir / "meta.json")

    def frame(self, step, png):
        name = f"{step:06d}.png"
        (self.dir / "frames" / name).write_bytes(png)
        return name

    def step(self, row):
        with (self.dir / "steps.jsonl").open("a") as out:
            out.write(json.dumps(row) + "\n")

    def live(self, state):
        """The turn in progress; the viewer polls it. `None` removes it."""
        path = self.dir / "live.json"
        if state is None:
            path.unlink(missing_ok=True)
            return
        tmp = self.dir / "live.json.tmp"
        tmp.write_text(json.dumps(state))
        tmp.replace(path)


class ModelClient:
    RETRIES = 5

    def __init__(self, endpoint, model, profile, timeout=900):
        self.url = endpoint.rstrip("/") + "/chat/completions"
        self.model = model
        self.profile = profile
        # One client serves every game on an endpoint; the default 20 kept-alive connections made the others reconnect
        # on every turn.
        self.http = httpx.AsyncClient(timeout=timeout, limits=httpx.Limits(max_connections=None,
                                                                           max_keepalive_connections=256))

    async def chat(self, messages, max_tokens, on_delta=None, session=None, turn=None):
        """Stream one completion; `on_delta(content, reasoning, tokens)` sees the reply as it grows.

        The reply after the thinking is cut at `profile.reply_tokens` (one streamed chunk = one token);
        closing the stream makes the server abort the request. A connection that fails before anything came back is
        retried; session servers refuse a `turn` they already received, so a retry cannot add the turn twice.
        """
        p = self.profile
        body = {"model": self.model, "messages": messages, "max_tokens": max_tokens + p.reply_tokens,
                "temperature": p.temperature, "top_p": p.top_p, "stream": True,
                "stream_options": {"include_usage": True}, **p.extra_body}
        if p.sessions:
            body["user"] = session
            body["max_reply_tokens"] = p.reply_tokens
            body["max_thinking_tokens"] = max_tokens
            body["turn"] = turn
        for attempt in range(self.RETRIES + 1):
            progress = {"lines": 0}
            try:
                return await self._stream(body, on_delta, progress)
            except httpx.TransportError:
                if progress["lines"] or attempt == self.RETRIES:
                    raise
                await asyncio.sleep(0.5 * 2 ** attempt)

    async def _stream(self, body, on_delta, progress):
        p = self.profile
        content, reasoning, finish, usage, tokens, forced = [], [], None, {}, 0, False
        in_reply, reply_count = None, 0  # None until we know whether the reply starts with thinking
        async with self.http.stream("POST", self.url, json=body) as response:
            if response.status_code != 200:
                text = (await response.aread()).decode(errors="replace")
                if response.status_code == 400 and "context" in text.lower():
                    raise ContextFull(text[:300])
                raise RuntimeError(f"HTTP {response.status_code}: {text[:300]}")
            async for line in response.aiter_lines():
                progress["lines"] += 1
                if not line.startswith("data: ") or line == "data: [DONE]":
                    continue
                chunk = json.loads(line[6:])
                if "error" in chunk:
                    raise RuntimeError(f"server error: {chunk['error']}")
                usage = chunk.get("usage") or usage
                forced = chunk.get("budget_forced", forced)
                capped = False
                for choice in chunk.get("choices", []):
                    delta = choice.get("delta", {})
                    piece = delta.get("content") or ""
                    thought = delta.get("reasoning_content") or delta.get("reasoning") or ""
                    if in_reply:
                        reply_count += 1
                    content.append(piece)
                    reasoning.append(thought)
                    finish = choice.get("finish_reason") or finish
                    tokens += 1
                    text = "".join(content)
                    if in_reply is None and (thought or text.lstrip()):
                        in_reply = not thought and not text.lstrip().startswith("<think>")
                        reply_count = int(in_reply)
                    if not in_reply and ((piece and "".join(reasoning)) or "</think>" in text):
                        in_reply = True
                        reply_count = int(bool(piece.split("</think>")[-1].strip()))
                    # Session servers cap the reply themselves (and stream several tokens per chunk).
                    capped = in_reply and reply_count >= p.reply_tokens and not p.sessions
                if on_delta:
                    on_delta("".join(content), "".join(reasoning), tokens)
                if capped and finish is None:
                    finish = "reply_cap"
                    break
        reasoning = "".join(reasoning)
        message = {"content": "".join(content), "reasoning_content": reasoning or None}
        if finish == "reply_cap" and not usage:
            usage = {"prompt_tokens": None, "completion_tokens": tokens}
        return {"choices": [{"message": message, "finish_reason": finish}], "usage": usage, "budget_forced": forced}

    async def end_session(self, session):
        """Close the server session (which writes the episode's rollout.pt); closing twice is harmless."""
        if not self.profile.sessions:
            return
        for attempt in range(self.RETRIES + 1):
            try:
                await self.http.post(self.url.rsplit("/chat/completions", 1)[0] + "/sessions/close", json={"user": session})
                return
            except httpx.HTTPError:
                if attempt < self.RETRIES:
                    await asyncio.sleep(0.5 * 2 ** attempt)

    async def close(self):
        await self.http.aclose()


class ContextFull(Exception):
    pass


async def play_episode(client, craftax, seed, directory, *, rollout=0, max_steps=None, compact=None, meta=None,
                       on_round=None, assist_pickaxe=False, curriculum_config=None):
    """Play until death, the step cap, or a full context that `compact` cannot shrink.

    `meta` adds fields to meta.json (the RL loop records the group and the weight version here). `on_round(row, last)`
    is awaited after every round, while the server session is still open (the streaming rollout hands blocks of
    rounds to the trainer from it); `last` is True for the final round of a game that ended by death or time limit.
    """
    p = client.profile
    if assist_pickaxe and not (p.sessions and p.incremental):
        raise ValueError("pickaxe prefill requires the incremental Craftax engine")
    supplied = False
    pilot = assist_pickaxe
    # Streaming games have a stable ID. A run can opt in as new games start.
    if meta and not meta.get("scene") and "slot" in meta and "game" in meta and p.sessions and p.incremental:
        if (Path(directory).parent / "pickaxe-reasoning.enabled").is_file():
            response = await client.http.get(client.url.rsplit("/chat/completions", 1)[0] + "/models")
            response.raise_for_status()
            pilot = bool(response.json()["data"][0].get("pickaxe_prefill"))
            gid = int(meta["game"].removeprefix("g"))
            # Balance the pilot within each every-fourth-game annotation stratum.
            assist_pickaxe = pilot and ((gid // 4 + gid % 4) % 2 == 0)
            meta = dict(meta, pickaxe_pilot=pilot, pickaxe_assisted_game=assist_pickaxe)
    system = (p.system_prefix + "\n\n" + RULES).strip()
    if p.state_think_cap:
        system += f"\nEach round you may not think more than {p.max_tokens} tokens."
    if p.player_thinking:
        system += "\n" + THINKING_STYLE
    scene = (meta or {}).get("scene")
    prefix = []
    history_rounds = 0
    source_rows = []
    previous_opportunities = set()
    if scene:
        source_dir = Path(directory).parent / scene["source"]
        source_rows = curriculum.read_rows(source_dir)
        prefix = [r["action"] for r in source_rows[:scene["step"]]]
        origin = json.loads((source_dir / "meta.json").read_text())
        if origin["seed"] != seed or origin.get("scene") or len(prefix) != scene["step"]:
            raise ValueError("invalid scene origin")
        system = origin["system"]
        meta = dict(meta, prefix_actions=prefix, scene_reward_mode="target_only")
    key, state = curriculum.restore(craftax, seed, prefix)
    initial_achievements = set(game.unlocked(state)) if scene else set()
    if scene:
        meta["initial_achievements"] = sorted(initial_achievements)
    progress = curriculum.Progress(state, curriculum_config["region_size"]) if curriculum_config and not scene else None
    rec = Recorder(directory, dict(seed=seed, rollout=rollout, model=client.model, profile=vars(p) | {"extra_body": p.extra_body},
                                   system=system, status="running", started=time.time(), steps=0, episode_return=0.0,
                                   penalty_total=0.0, rl_return=0.0, achievements=[], end_reason=None, **(meta or {})))
    session = str(Path(directory).resolve())
    png = craftax.png(state)
    user_text = source_rows[len(prefix)]["user_text"] if scene else first_turn(p.image_stream)
    if scene:
        observed = source_rows[len(prefix)]
        if (game.inventory(state) != observed["inventory"] or game.stats(state) != observed["stats"]
                or png != (source_dir / "frames" / observed["frame"]).read_bytes()
                or scene["target"] in game.unlocked(state)):
            raise ValueError("scene state differs from the archived start")
    total, penalties, shaping_total, step, prompt_estimate, end = 0.0, 0.0, 0.0, 0, 0, None
    invalid_total = no_effect_total = rl_total = 0.0
    try:
        if scene:
            url = client.url.rsplit("/chat/completions", 1)[0] + "/sessions/scene"
            response = await client.http.post(url, json=dict(user=session, source=scene["source"], step=len(prefix), system=system))
            response.raise_for_status()
            history_rounds = response.json()["history_rounds"]
            rec.meta["history_rounds"] = history_rounds
            instruction = f"In this scene, try to {curriculum.GOAL_PHRASES[scene['target']]}."
            user_text += "\n\n" + instruction
            rec.meta["scene_instruction"] = instruction
        messages = [{"role": "system", "content": system}, user_turn(user_text, png)]
        while True:
            if max_steps is not None and step >= max_steps:
                end = "max_steps"
                break
            if prompt_estimate + p.max_tokens + p.reply_tokens > p.context_limit:
                messages = await compact(messages) if compact else None
                if messages is None:
                    end = "context_full"
                    break
                prompt_estimate = 0
            eligible = game.can_make_first_wood_pickaxe(state) if pilot else False
            prefill = IDEA if assist_pickaxe and eligible and not supplied else ""
            if prefill:
                messages[-1]["pickaxe_prefill"] = True
                supplied = True
            frame = rec.frame(step, png)
            started = time.monotonic()
            live = dict(step=step, frame=frame, user_text=user_text, content="", reasoning="", tokens=0, started=time.time(),
                        stats=game.stats(state), inventory=game.inventory(state))
            if prefill:
                live["reasoning_prefill"] = prefill
            rec.live(live)
            last_write = [0.0]

            def on_delta(content, reasoning, tokens):
                now = time.monotonic()
                if now - last_write[0] >= 0.5:
                    last_write[0] = now
                    rec.live(live | dict(content=content, reasoning=reasoning, tokens=tokens))

            try:
                sent = messages[-2:] if p.incremental else messages
                reply = await client.chat(sent, p.max_tokens, on_delta, session, turn=history_rounds+step)
            except ContextFull:
                end = "context_full"
                break
            latency = time.monotonic() - started
            choice = reply["choices"][0]
            message = choice["message"]
            thinking, answer, finished = split_reply(message.get("content"), message.get("reasoning_content"))
            action = parse_action(answer)
            valid = action is not None
            action = action or "NOOP"
            usage = dict(reply.get("usage") or {})
            if usage.get("prompt_tokens") is None:
                usage["prompt_tokens"] = prompt_estimate  # stream closed at the reply cap, before the usage chunk
            if not p.keep_history_thinking:
                kept = answer
            elif message.get("reasoning_content") is not None:
                # The server split the thinking off (reasoning parser); put it back in the model's own format.
                kept = f"<think>\n{prefill}{thinking}\n</think>\n\n{answer}"
            else:
                kept = message.get("content") or ""
            messages.append({"role": "assistant", "content": kept})

            before_achievements = set(game.unlocked(state))
            before = state
            before_key = key
            key, state, reward, done = craftax.step(key, state, action)
            total += reward
            forced = bool(reply.get("budget_forced"))
            idle = valid and game.no_effect(action, before, state)
            new = [a for a in game.unlocked(state) if a not in before_achievements]
            result = game.outcome(action, before, state)
            # Everything the RL loss sees for this round, by part. The run's reward_rules.py, if any, may change them.
            if scene:
                round_parts = reward_rules.scene_parts(scene["target"], new)
                rules_version, labels = None, {"scene_goal": "scene goal"}
            else:
                round_parts = reward_rules.builtin_parts(p, reward, before, state, forced, valid, idle)
                round_parts, rules_version, labels = reward_rules.apply(
                    Path(directory).parent, round_parts, step=step, action=action, valid=valid, result=result,
                    reward=reward, new_achievements=new, forced=forced, thinking=thinking, answer=answer,
                    completion_tokens=usage.get("completion_tokens"), stats_before=game.stats(before),
                    stats_after=game.stats(state), inventory_before=game.inventory(before),
                    inventory_after=game.inventory(state), achievements=game.unlocked(state), before=before,
                    after=state, game=game, scene_target=scene["target"] if scene else None)
            penalty, shaped = round_parts.get("penalty", 0.0), round_parts.get("shaping", 0.0)
            invalid_pen, idle_pen = round_parts.get("invalid_penalty", 0.0), round_parts.get("no_effect_penalty", 0.0)
            penalties += penalty
            shaping_total += shaped
            invalid_total += invalid_pen
            no_effect_total += idle_pen
            rl_reward = sum(round_parts.values())
            rl_total += rl_reward
            row = dict(step=step, frame=frame, user_text=user_text, thinking=thinking, answer=answer,
                       thinking_finished=finished, finish_reason=choice.get("finish_reason"), context_reply=kept,
                       action=action, valid=valid,
                       result=result, reward=reward, episode_return=total, new_achievements=new,
                       budget_forced=forced, penalty=penalty, shaping=shaped, invalid_penalty=invalid_pen,
                       no_effect=idle, no_effect_penalty=idle_pen, rl_reward=rl_reward, parts=round_parts,
                       reward_rules=rules_version,
                       stats=game.stats(before), inventory=game.inventory(before), timestep=int(before.timestep),
                       prompt_tokens=usage.get("prompt_tokens"), completion_tokens=usage.get("completion_tokens"),
                       latency_s=round(latency, 3))
            if pilot:
                row["pickaxe_eligible"] = eligible
                row["reasoning_prefill"] = prefill
            if curriculum_config and not scene:
                row["pickaxe_eligible"] = game.can_make_first_wood_pickaxe(before)
                row["near_achievements"] = curriculum.discover(craftax, before_key, before, previous_opportunities, action, new)
            if scene:
                row["history_rounds"] = history_rounds
            rec.step(row)
            step += 1
            png = craftax.png(state)
            rec.meta.update(steps=step, episode_return=total, penalty_total=penalties, shaping_total=shaping_total,
                            invalid_total=invalid_total, no_effect_total=no_effect_total, rl_return=rl_total,
                            achievements=[a for a in game.unlocked(state) if a not in initial_achievements])
            if done:
                end = "died" if int(state.player_health) <= 0 else "time_limit"
            elif scene and scene["target"] in new:
                end = "scene_success"
            elif scene and step >= 20:
                end = "scene_limit_20"
            elif progress and progress.advance(state, new):
                end = "no_progress_40"
            elif max_steps is not None and step >= max_steps:
                end = "max_steps"
            rec.save_meta()
            if on_round is not None:
                # The next frame now (the next turn would write the same file), so a block handed over below already
                # has its closing frame even if the game then pauses.
                rec.frame(step, png)
                await on_round(row, end is not None)
            if end is not None:
                break
            parts = None
            if scene or p.shaping or p.invalid_penalty or p.no_effect_penalty or rules_version:
                parts = round_parts  # show the RL reward the model is trained on
            user_text = feedback(len(prefix)+step, action, valid, result, reward, new, len(game.unlocked(state)), p.image_stream,
                                 parts=parts, think_cap=p.max_tokens, labels=labels)
            messages.append(user_turn(user_text, png))
            if p.incremental:
                messages = messages[-2:]  # the server holds the history; old frames need not stay in memory
            kept_tokens = (usage.get("completion_tokens") or 0) if p.keep_history_thinking else p.reply_tokens
            prompt_estimate = (usage.get("prompt_tokens") or 0) + kept_tokens + TURN_TOKENS
    except Exception as exc:
        end = f"error: {type(exc).__name__}: {str(exc)[:300]}"
        raise
    finally:
        await client.end_session(session)
        rec.live(None)
        last = rec.frame(step, png)
        rec.meta.update(status="finished", end_reason=end, finished=time.time(), final_frame=last,
                        final_stats=game.stats(state), final_inventory=game.inventory(state))
        rec.save_meta()
    return rec.meta
