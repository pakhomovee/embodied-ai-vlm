"""One Craftax episode played by a chat model, saved step by step for the viewer."""
import base64
import json
import re
import time
from pathlib import Path

import httpx

from . import env as game
from .credit import InvalidReplyLoop
from .prompts import RULES, feedback, first_turn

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
    def __init__(self, endpoint, model, profile, timeout=900):
        self.url = endpoint.rstrip("/") + "/chat/completions"
        self.model = model
        self.profile = profile
        self.http = httpx.AsyncClient(timeout=timeout)

    async def chat(self, messages, max_tokens, on_delta=None, session=None):
        """Stream one completion; `on_delta(content, reasoning, tokens)` sees the reply as it grows.

        The reply after the thinking is cut at `profile.reply_tokens` (one streamed chunk = one token);
        closing the stream makes the server abort the request.
        """
        p = self.profile
        body = {"model": self.model, "messages": messages, "max_tokens": max_tokens + p.reply_tokens,
                "temperature": p.temperature, "top_p": p.top_p, "stream": True,
                "stream_options": {"include_usage": True}, **p.extra_body}
        if p.sessions:
            body["user"] = session
            body["max_reply_tokens"] = p.reply_tokens
            body["max_thinking_tokens"] = max_tokens
        content, reasoning, finish, usage, tokens, forced = [], [], None, {}, 0, False
        in_reply, reply_count = None, 0  # None until we know whether the reply starts with thinking
        async with self.http.stream("POST", self.url, json=body) as response:
            if response.status_code != 200:
                text = (await response.aread()).decode(errors="replace")
                if response.status_code == 400 and "context" in text.lower():
                    raise ContextFull(text[:300])
                raise RuntimeError(f"HTTP {response.status_code}: {text[:300]}")
            async for line in response.aiter_lines():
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
        if self.profile.sessions:
            try:
                await self.http.post(self.url.rsplit("/chat/completions", 1)[0] + "/sessions/close", json={"user": session})
            except httpx.HTTPError:
                pass

    async def close(self):
        await self.http.aclose()


class ContextFull(Exception):
    pass


async def play_episode(client, craftax, seed, directory, *, rollout=0, max_steps=None, compact=None, meta=None, invalid_loop_limit=0):
    """Play until death, the step cap, or a full context that `compact` cannot shrink.

    `meta` adds fields to meta.json (the RL loop records the group and the weight version here).
    """
    loop_guard = InvalidReplyLoop(invalid_loop_limit)
    p = client.profile
    system = (p.system_prefix + "\n\n" + RULES).strip()
    key, state = craftax.reset(seed)
    rec = Recorder(directory, dict(seed=seed, rollout=rollout, model=client.model, profile=vars(p) | {"extra_body": p.extra_body},
                                   system=system, status="running", started=time.time(), steps=0, episode_return=0.0,
                                   penalty_total=0.0, rl_return=0.0, invalid_actions=0, forced_turns=0,
                                   invalid_loop_limit=invalid_loop_limit, achievements=[], end_reason=None, **(meta or {})))
    session = str(Path(directory).resolve())
    png = craftax.png(state)
    user_text = first_turn(p.image_stream)
    messages = [{"role": "system", "content": system}, user_turn(user_text, png)]
    total, penalties, step, prompt_estimate, end = 0.0, 0.0, 0, 0, None
    try:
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
            frame = rec.frame(step, png)
            started = time.monotonic()
            live = dict(step=step, frame=frame, user_text=user_text, content="", reasoning="", tokens=0, started=time.time(),
                        stats=game.stats(state), inventory=game.inventory(state))
            rec.live(live)
            last_write = [0.0]

            def on_delta(content, reasoning, tokens):
                now = time.monotonic()
                if now - last_write[0] >= 0.5:
                    last_write[0] = now
                    rec.live(live | dict(content=content, reasoning=reasoning, tokens=tokens))

            try:
                sent = messages[-2:] if p.incremental else messages
                reply = await client.chat(sent, p.max_tokens, on_delta, session)
            except ContextFull:
                end = "context_full"
                break
            latency = time.monotonic() - started
            choice = reply["choices"][0]
            message = choice["message"]
            thinking, answer, finished = split_reply(message.get("content"), message.get("reasoning_content"))
            action = parse_action(answer)
            valid = action is not None
            invalid_loop = loop_guard.update(answer, valid)
            action = action or "NOOP"
            usage = dict(reply.get("usage") or {})
            if usage.get("prompt_tokens") is None:
                usage["prompt_tokens"] = prompt_estimate  # stream closed at the reply cap, before the usage chunk
            if not p.keep_history_thinking:
                kept = answer
            elif message.get("reasoning_content") is not None:
                # The server split the thinking off (reasoning parser); put it back in the model's own format.
                kept = f"<think>\n{thinking}\n</think>\n\n{answer}"
            else:
                kept = message.get("content") or ""
            messages.append({"role": "assistant", "content": kept})

            before_achievements = set(game.unlocked(state))
            before = state
            key, state, reward, done = craftax.step(key, state, action)
            total += reward
            forced = bool(reply.get("budget_forced"))
            penalty = p.budget_penalty if forced else 0.0
            penalties += penalty
            new = [a for a in game.unlocked(state) if a not in before_achievements]
            result = game.outcome(action, before, state)
            rec.step(dict(step=step, frame=frame, user_text=user_text, thinking=thinking, answer=answer,
                          thinking_finished=finished, finish_reason=choice.get("finish_reason"), context_reply=kept,
                          action=action, valid=valid, invalid_loop=invalid_loop,
                          result=result, reward=reward, episode_return=total, new_achievements=new,
                          budget_forced=forced, penalty=penalty,
                          stats=game.stats(before), inventory=game.inventory(before), timestep=int(before.timestep),
                          prompt_tokens=usage.get("prompt_tokens"), completion_tokens=usage.get("completion_tokens"),
                          latency_s=round(latency, 3)))
            step += 1
            png = craftax.png(state)
            rec.meta.update(steps=step, episode_return=total, penalty_total=penalties, rl_return=total + penalties,
                            achievements=game.unlocked(state))
            rec.meta["invalid_actions"] += int(not valid)
            rec.meta["forced_turns"] += int(forced)
            rec.save_meta()
            if done:
                end = "died" if int(state.player_health) <= 0 else "time_limit"
                break
            if invalid_loop:
                end = "invalid_reply_loop"
                break
            user_text = feedback(step, action, valid, result, reward, new, len(game.unlocked(state)), p.image_stream)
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
