"""Serve the two-frame DINOv3/Qwen3 Flamingo model behind a streaming chat-completions API.

Each episode is a session (the request's "user" field). Text accumulates in that
session's Qwen KV cache; images never become tokens. Every request's newest image
is pushed into the session's two-slot stream [previous, current], so tokens added
from then on cross-attend to the new pair while earlier tokens keep the pair they
were computed with.

python -m craftax_rl.flamingo_server --flamingo-root /data/flamingo \
    --checkpoint /data/flamingo/checkpoints/vision-epoch-2-step14063-delta.pt
"""
import argparse
import base64
import io
import itertools
import json
import sys
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

import numpy as np
import torch
from PIL import Image

MODEL_NAME = "flamingo-pair"
MEAN = torch.tensor((0.485, 0.456, 0.406))[:, None, None]
STD = torch.tensor((0.229, 0.224, 0.225))[:, None, None]
BUCKET = 1024
# Number of static-cache slots attention reads in the current forward; a constant inside each CUDA graph.
KEY_LIMIT = [None]


def bucket_limit(tokens, size):
    return min(size, -(-tokens // BUCKET) * BUCKET)


def flamingo_attention(module, query, key, value, attention_mask, scaling=None, dropout=0.0, **kwargs):
    """Self-attention over only the used part of the static cache.

    One query token: grouped-query attention as two matmuls, without copying key/value heads.
    Several query tokens (a turn's prompt): PyTorch SDPA on the same truncated cache.
    """
    from transformers.integrations.sdpa_attention import sdpa_attention_forward
    limit = KEY_LIMIT[0]
    if limit is None:
        return sdpa_attention_forward(module, query, key, value, attention_mask, scaling=scaling, dropout=dropout, **kwargs)
    key, value = key[:, :, :limit], value[:, :, :limit]
    attention_mask = attention_mask[:, :, :, :limit]
    batch, q_heads, q_len, dim = query.shape
    if q_len > 1:
        return sdpa_attention_forward(module, query, key, value, attention_mask, scaling=scaling, dropout=dropout, **kwargs)
    kv_heads = key.shape[1]
    q = query.view(batch, kv_heads, q_heads // kv_heads, dim)
    scores = torch.matmul(q, key.transpose(-1, -2)).float() * scaling
    scores = scores.masked_fill(~attention_mask.view(batch, 1, 1, limit), float("-inf"))
    out = torch.matmul(torch.softmax(scores, dim=-1).to(value.dtype), value)
    return out.reshape(batch, q_heads, 1, dim).transpose(1, 2).contiguous(), None


class ContextFull(Exception):
    pass


def pixels_from_data_url(url, size=144):
    prefix = "data:image/png;base64,"
    if not url.startswith(prefix):
        raise ValueError("Expected an inline PNG image")
    image = Image.open(io.BytesIO(base64.b64decode(url[len(prefix):]))).convert("RGB")
    if image.size != (size, size):
        # Same rule as craftax_flamingo.dino_backbone.preprocess_dino.
        image = image.resize((size, size), Image.Resampling.BICUBIC)
    array = torch.from_numpy(np.asarray(image, dtype=np.float32).copy() / 255.0).permute(2, 0, 1)
    return (array - MEAN) / STD


def split_content(content):
    if isinstance(content, str):
        return content, None
    text = "".join(part.get("text", "") for part in content if part.get("type") == "text")
    images = [part["image_url"]["url"] for part in content if part.get("type") == "image_url"]
    return text, images[-1] if images else None


class Session:
    """One episode: a static KV cache, the image stream, and a CUDA graph of one decode step."""

    def __init__(self, engine):
        from transformers import StaticCache
        size = engine.session_len
        self.cache = StaticCache(config=engine.model.language_model.config, max_cache_len=size)
        self.length = 0            # tokens in the cache
        self.messages = 0          # request messages consumed so far
        self.close_turn = False    # the last reply's end token is not in the cache yet
        self.previous = None       # DINO features of the previous frame [81, 384]
        self.current = None
        self.used = time.time()
        # Fixed-address inputs for the captured decode step.
        self.ids = torch.zeros(1, 1, dtype=torch.long, device="cuda")
        self.position = torch.zeros(1, 1, dtype=torch.long, device="cuda")
        self.cache_position = torch.zeros(1, dtype=torch.long, device="cuda")
        self.attention = torch.zeros(1, 1, 1, size, dtype=torch.bool, device="cuda")
        self.media = None          # [1, 2, 81, media_dim], refreshed in place each turn
        self.visual_mask = torch.zeros(1, 1, 1, 162, dtype=torch.bool, device="cuda")
        self.graphs = {}           # key limit -> (CUDA graph, its logits output)
        self.warm_limit = None     # bucket that has had its eager warm-up step


class FlamingoEngine:
    def __init__(self, args):
        sys.path.insert(0, str(Path(args.flamingo_root).resolve()))
        from craftax_flamingo.pair_model import PairConfig, load_pair_model
        saved = torch.load(args.checkpoint, map_location="cpu", weights_only=False)
        if saved["format"] != "dino144-qwen3-ordered-pair-v1":
            raise ValueError("Not an ordered-pair checkpoint")
        train = saved["run"]["arguments"]
        root = Path(args.flamingo_root)
        self.model, self.tokenizer, identities = load_pair_model(
            root / "models/dinov3-vits16", root / "models/qwen3-0.6b", PairConfig(**saved["config"]),
            "cuda", train["vision_last_n"], train["llm_last_n"])
        if identities != saved["run"]["snapshots"]:
            raise ValueError("Pretrained snapshot differs from the one this checkpoint was trained on")
        self.model.load_delta(saved["delta"], require_exact=True)
        self.model.eval()
        self.step = saved["step"]
        self.max_len = args.max_model_len
        self.session_len = args.max_model_len
        self.use_graphs = not getattr(args, "no_cuda_graphs", False)
        self.pool = torch.cuda.graph_pool_handle()
        self.frame_ids = torch.tensor([[0, 1]], device="cuda")
        self.one_frame_id = torch.ones(1, 1, dtype=torch.long, device="cuda")
        from craftax_flamingo.adapter import VisualContext
        from transformers import AttentionInterface
        from transformers.masking_utils import AttentionMaskInterface, sdpa_mask
        self.VisualContext = VisualContext
        AttentionInterface.register("flamingo_decode", flamingo_attention)
        AttentionMaskInterface.register("flamingo_decode", sdpa_mask)
        self.model.language_model.config._attn_implementation = "flamingo_decode"
        self.eos = {self.tokenizer.convert_tokens_to_ids("<|im_end|>"), self.tokenizer.eos_token_id}
        self.im_end = self.tokenizer.convert_tokens_to_ids("<|im_end|>")
        self.think_start = self.tokenizer.convert_tokens_to_ids("<think>")
        self.think_end = self.tokenizer.convert_tokens_to_ids("</think>")
        self.sessions = {}
        self.lock = threading.Lock()   # one GPU forward at a time; sessions interleave per token

    @torch.no_grad()
    def encode(self, url):
        pixels = pixels_from_data_url(url).unsqueeze(0).cuda()
        with torch.autocast("cuda", dtype=torch.bfloat16):
            return self.model.encoder(pixels.to(next(self.model.encoder.parameters()).dtype))[0]

    def prepare(self, key, messages):
        """Return the new prompt token ids for this request and update the image stream."""
        session = self.sessions.get(key)
        if session is None:
            if len(messages) != 2 or messages[0]["role"] != "system" or messages[1]["role"] != "user":
                raise ValueError("A new session starts with exactly [system, user]")
            session = self.sessions[key] = Session(self)
            text, image = split_content(messages[1]["content"])
            system, _ = split_content(messages[0]["content"])
            prompt = self.tokenizer.apply_chat_template(
                [{"role": "system", "content": system}, {"role": "user", "content": text}],
                tokenize=False, add_generation_prompt=True, enable_thinking=True)
            ids = self.tokenizer.encode(prompt, add_special_tokens=False)
        else:
            if len(messages) != session.messages + 2 or messages[-2]["role"] != "assistant" or messages[-1]["role"] != "user":
                raise ValueError("Each later request must append exactly [assistant, user] to the session")
            text, image = split_content(messages[-1]["content"])
            ids = ([self.im_end] if session.close_turn else []) + self.tokenizer.encode(
                f"\n<|im_start|>user\n{text}<|im_end|>\n<|im_start|>assistant\n", add_special_tokens=False)
        if image is None:
            raise ValueError("Every user message must carry the new frame")
        with self.lock:
            features = self.encode(image)
            session.previous = session.current
            session.current = features
            self.refresh_stream(session)
        session.messages = len(messages)
        session.used = time.time()
        return session, ids

    @torch.no_grad()
    def refresh_stream(self, session):
        """Per-turn visual inputs, computed exactly as DinoQwenPair.forward and FlamingoAdapter.forward do."""
        m = self.model
        valid = session.previous is not None
        frames = torch.stack([session.previous if valid else session.current, session.current]).unsqueeze(0)
        with torch.autocast("cuda", dtype=torch.bfloat16, cache_enabled=False):
            frames = frames + m.spatial_positions.to(frames.dtype)
            offsets, frame_valid = m.temporal_inputs(torch.tensor([valid], device="cuda"),
                                                     torch.tensor([1 if valid else 0], device="cuda"), 1, frames.device)
            media = m.adapter.vision_projection(frames.to(m.adapter.vision_projection[0].weight.dtype))
            media = media + offsets.to(media.dtype)
        if session.media is None:
            session.media = media.clone()
        else:
            session.media.copy_(media)
        session.visual_mask.copy_(frame_valid[:, None, None, :].repeat_interleave(81, dim=-1))

    def run_lm(self, session, ids, position, cache_position, attention, visual_mask, limit):
        self.model.adapter._context = self.VisualContext(session.media, self.frame_ids,
                                                         self.one_frame_id.expand(1, ids.shape[1]), visual_mask)
        KEY_LIMIT[0] = limit
        try:
            out = self.model.language_model(input_ids=ids, position_ids=position, cache_position=cache_position,
                                            attention_mask=attention, past_key_values=session.cache,
                                            use_cache=True, logits_to_keep=1)
        finally:
            self.model.adapter._context = None
            KEY_LIMIT[0] = None
        return out.logits[0, -1]

    @torch.no_grad()
    def prefill(self, session, ids):
        n, start = len(ids), session.length
        if start + n > self.session_len:
            raise ContextFull(f"context length {start + n} exceeds {self.session_len}")
        positions = torch.arange(start, start + n, device="cuda")
        columns = torch.arange(self.session_len, device="cuda")
        attention = (columns[None, :] <= positions[:, None])[None, None]
        with self.lock, torch.autocast("cuda", dtype=torch.bfloat16, cache_enabled=False):
            logits = self.run_lm(session, torch.tensor([ids], device="cuda"), positions[None], positions, attention,
                                 session.visual_mask.expand(1, 1, n, -1), bucket_limit(start + n, self.session_len))
        session.length += n
        session.attention[..., :session.length] = True
        return logits.float()

    @torch.no_grad()
    def decode(self, session, token):
        if session.length + 1 > self.session_len:
            raise ContextFull(f"context length exceeds {self.session_len}")
        with self.lock:
            session.ids.fill_(token)
            session.position.fill_(session.length)
            session.cache_position.fill_(session.length)
            session.attention[..., session.length] = True
            limit = bucket_limit(session.length + 1, self.session_len)
            args = (session, session.ids, session.position, session.cache_position, session.attention,
                    session.visual_mask, limit)
            if limit in session.graphs:
                graph, logits = session.graphs[limit]
                graph.replay()
            elif not self.use_graphs or session.warm_limit != limit:
                # One eager warm-up step per bucket on a side stream, as CUDA graph capture requires.
                side = torch.cuda.Stream()
                side.wait_stream(torch.cuda.current_stream())
                with torch.cuda.stream(side), torch.autocast("cuda", dtype=torch.bfloat16, cache_enabled=False):
                    logits = self.run_lm(*args)
                torch.cuda.current_stream().wait_stream(side)
                session.warm_limit = limit
            else:
                try:
                    graph = torch.cuda.CUDAGraph()
                    with torch.cuda.graph(graph, pool=self.pool), \
                            torch.autocast("cuda", dtype=torch.bfloat16, cache_enabled=False):
                        logits = self.run_lm(*args)
                    session.graphs[limit] = (graph, logits)
                    graph.replay()
                except RuntimeError as exc:
                    print(f"CUDA graph capture failed, decoding eagerly from now on: {exc}", flush=True)
                    self.use_graphs = False
                    with torch.autocast("cuda", dtype=torch.bfloat16, cache_enabled=False):
                        logits = self.run_lm(*args)
            session.length += 1
            return logits.float()

    def generate(self, key, messages, max_tokens, temperature, top_p, top_k, max_reply=None):
        """Yield (piece, finish_reason, usage); the final item has the finish reason and usage.

        `max_reply` caps the tokens after </think> (or all tokens if the reply does not start with <think>).
        """
        session, ids = self.prepare(key, messages)
        prompt_tokens = session.length + len(ids)
        if prompt_tokens + 1 > self.max_len:
            self.close(key)
            raise ContextFull(f"context length {prompt_tokens} exceeds {self.max_len}")
        max_tokens = min(max_tokens, self.max_len - prompt_tokens)
        logits = self.prefill(session, ids)
        generated, finish = [], "length"
        prefix, read = 0, 0  # incremental detokenization window, as in vLLM
        in_reply, reply = None, 0
        while len(generated) < max_tokens:
            token = sample(logits, temperature, top_p, top_k)
            if token in self.eos:
                finish = "stop"
                break
            generated.append(token)
            if in_reply is None:
                in_reply = token != self.think_start
                reply = int(in_reply)
            elif not in_reply and token == self.think_end:
                in_reply = True
            elif in_reply:
                reply += 1
            before = self.tokenizer.decode(generated[prefix:read], skip_special_tokens=False)
            after = self.tokenizer.decode(generated[prefix:], skip_special_tokens=False)
            if len(after) > len(before) and not after.endswith("\ufffd"):
                yield after[len(before):], None, None
                prefix, read = read, len(generated)
            if max_reply and in_reply and reply >= max_reply:
                finish = "reply_cap"
                break
            if len(generated) < max_tokens:
                logits = self.decode(session, token)
        if finish in ("length", "reply_cap") and generated:
            # The final sampled token was never fed; add it so the cache matches the reply text.
            self.decode(session, generated[-1])
        session.close_turn = True
        yield "", finish, {"prompt_tokens": prompt_tokens, "completion_tokens": len(generated) + (finish == "stop"),
                           "total_tokens": session.length}

    def close(self, key):
        with self.lock:
            self.sessions.pop(key, None)
            torch.cuda.empty_cache()


def sample(logits, temperature, top_p, top_k):
    if temperature <= 0:
        return int(logits.argmax())
    logits = logits / temperature
    if top_k and top_k > 0:
        threshold = torch.topk(logits, min(top_k, logits.numel())).values[-1]
        logits = logits.masked_fill(logits < threshold, float("-inf"))
    probs = torch.softmax(logits, dim=-1)
    if top_p < 1.0:
        ordered, order = probs.sort(descending=True)
        drop = ordered.cumsum(0) - ordered > top_p
        ordered[drop] = 0
        probs = torch.zeros_like(probs).scatter_(0, order, ordered)
    return int(torch.multinomial(probs / probs.sum(), 1))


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
        if self.path == "/v1/models":
            return self.send_json(200, {"object": "list", "data": [{"id": MODEL_NAME, "object": "model",
                                                                    "max_model_len": self.server.engine.max_len,
                                                                    "checkpoint_step": self.server.engine.step}]})
        self.send_json(404, {"error": "not found"})

    def do_POST(self):
        engine = self.server.engine
        body = json.loads(self.rfile.read(int(self.headers.get("Content-Length", 0))))
        if self.path == "/v1/sessions/close":
            engine.close(body.get("user"))
            return self.send_json(200, {"closed": body.get("user")})
        if self.path != "/v1/chat/completions":
            return self.send_json(404, {"error": "not found"})
        key = body.get("user")
        if not key:
            return self.send_json(400, {"error": "The 'user' field must name the episode session"})
        try:
            stream = engine.generate(key, body["messages"], int(body.get("max_tokens", 8192)),
                                     float(body.get("temperature", 0.6)), float(body.get("top_p", 0.95)),
                                     int(body.get("top_k", 20)), body.get("max_reply_tokens"))
            first = next(stream)
        except ContextFull as exc:
            return self.send_json(400, {"error": f"maximum context length reached: {exc}"})
        except (ValueError, KeyError) as exc:
            return self.send_json(400, {"error": str(exc)})
        self.send_response(200)
        self.send_header("Content-Type", "text/event-stream")
        self.send_header("Transfer-Encoding", "chunked")
        self.end_headers()

        def emit(value):
            data = f"data: {json.dumps(value) if not isinstance(value, str) else value}\n\n".encode()
            self.wfile.write(f"{len(data):x}\r\n".encode() + data + b"\r\n")
            self.wfile.flush()

        for piece, finish, usage in itertools.chain([first], stream):
            emit({"choices": [{"index": 0, "delta": {"content": piece}, "finish_reason": finish}]})
            if usage:
                emit({"choices": [], "usage": usage})
        emit("[DONE]")
        self.wfile.write(b"0\r\n\r\n")
        self.wfile.flush()

    def log_message(self, fmt, *args):
        pass


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--flamingo-root", required=True)
    parser.add_argument("--checkpoint", required=True)
    parser.add_argument("--max-model-len", type=int, default=40960)
    parser.add_argument("--port", type=int, default=8001)
    parser.add_argument("--no-cuda-graphs", action="store_true")
    args = parser.parse_args()
    engine = FlamingoEngine(args)
    with ThreadingHTTPServer(("127.0.0.1", args.port), Handler) as server:
        server.engine = engine
        print(f"Flamingo server (checkpoint step {engine.step}) on http://127.0.0.1:{args.port}", flush=True)
        server.serve_forever()
