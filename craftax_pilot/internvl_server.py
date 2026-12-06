"""Loopback-only InternVL inference for the Craftax viewer on a GPU VM."""
import argparse
import base64
import fcntl
import io
import json
from multiprocessing import get_context
from http.server import BaseHTTPRequestHandler, HTTPServer
from pathlib import Path

import torch
from PIL import Image
from transformers import AutoModelForImageTextToText, AutoProcessor

MODEL = "OpenGVLab/InternVL3_5-8B-HF"


def generate(processor, model, payload, scene_probe=False):
    conversation = []
    images = []
    for msg in payload["messages"]:
        role, content = msg["role"], msg.get("content")
        if role == "assistant":
            content = msg["tool_calls"][0]["function"]["arguments"]
        elif role == "tool":
            role, content = "user", "Game outcome: " + content
        elif isinstance(content, list):
            parts = []
            for part in content:
                if part["type"] == "image_url":
                    data = part["image_url"]["url"]
                    prefix = "data:image/png;base64,"
                    if not data.startswith(prefix):
                        raise ValueError("Expected an inline PNG screenshot")
                    image = Image.open(io.BytesIO(base64.b64decode(data[len(prefix):], validate=True)))
                    images.append(image.convert("RGB"))
                    parts.append({"type": "image"})
                else:
                    parts.append({"type": "text", "text": part["text"]})
            content = parts
        conversation.append({"role": role, "content": content})
    if not scene_probe:
        conversation[-1]["content"].append({"type": "text", "text": (
            "\nEncode take_action as a single JSON object with fields goal (short string), "
            "plan (array of short strings), rationale (one short sentence explaining the action using the current frame), "
            "and action (one exact uppercase Craftax action name). "
            "Return only the JSON object.")})
    prompt = processor.apply_chat_template(conversation, tokenize=False, add_generation_prompt=True)
    inputs = processor(text=prompt, images=images or None, return_tensors="pt").to(model.device, dtype=torch.bfloat16)
    n_input = inputs["input_ids"].shape[1]
    stride = payload.get("visual_stride", 1)
    if type(stride) not in (int, float) or stride not in (0.25, 1):
        raise ValueError("Unsupported visual position increment")
    image_mask = inputs["input_ids"][0] == model.config.image_token_id
    visual_tokens = int(image_mask.sum())
    hook = None
    if stride != 1:
        # Keep cache indices and the causal mask on the physical token sequence.
        # Only the language model's rotary embedding sees fractional coordinates.
        increments = torch.where(image_mask, stride, 1.0).float()
        positions = torch.cat((increments, increments.new_ones(384))).cumsum(0) - 1
        def compress_positions(module, args):
            hidden, physical_ids = args
            return hidden, positions[physical_ids]
        hook = model.model.language_model.rotary_emb.register_forward_pre_hook(compress_positions)
    try:
        with torch.inference_mode():
            output = model.generate(**inputs, max_new_tokens=384, do_sample=False)
    finally:
        if hook is not None:
            hook.remove()
    tokens = output[0, n_input:]
    answer = processor.decode(tokens, skip_special_tokens=True).strip()
    if answer.startswith("```") and answer.endswith("```"):
        answer = answer.partition("\n")[2][:-3].strip()
    if scene_probe:
        return {"model": MODEL, "answer": answer, "prompt_tokens": n_input,
                "completion_tokens": len(tokens), "visual_tokens": visual_tokens}
    # The CPU viewer validates the JSON and legal action, and accounts for malformed replies.
    fn = {"name": "take_action", "arguments": answer}
    return {"model": MODEL, "visual_context": {"frames": len(images), "visual_tokens": visual_tokens,
            "visual_stride": stride, "visual_position_span": visual_tokens * stride}, "usage": {"prompt_tokens": n_input, "completion_tokens": len(tokens)},
            "choices": [{"finish_reason": "tool_calls", "message": {"tool_calls": [
                {"type": "function", "function": fn}]}}]}


class DeviceBusy(Exception):
    pass


def serve_model(pipe, model_dir, queue):
    # This process owns both the GPU lock and the CUDA context. Exiting releases both.
    with pipe, (queue / "gpu.lock").open("a") as device:
        try:
            fcntl.flock(device, fcntl.LOCK_EX | fcntl.LOCK_NB)
            if (queue / "exclusive.pending").exists():
                raise BlockingIOError
        except BlockingIOError:
            pipe.send(("busy", "An exclusive GPU job is waiting or running"))
            return
        try:
            processor = AutoProcessor.from_pretrained(model_dir, local_files_only=True)
            model = AutoModelForImageTextToText.from_pretrained(
                model_dir, local_files_only=True, dtype=torch.bfloat16,
                device_map={"": "cuda:0"}, attn_implementation="sdpa").eval()
        except Exception as exc:
            pipe.send(("error", str(exc)[:300]))
            return
        pipe.send(("ready", None))
        while True:
            try:
                request = pipe.recv()
            except EOFError:
                return
            if request is None:
                return
            try:
                pipe.send(("ok", generate(processor, model, *request)))
            except Exception as exc:
                pipe.send(("error", str(exc)[:300]))


class InferenceServer(HTTPServer):
    process = None

    def release(self):
        if self.process is not None:
            try:
                if self.process.is_alive():
                    self.pipe.send(None)
            except (BrokenPipeError, OSError):
                pass
            finally:
                self.pipe.close()
                self.process.join()
                self.process.close()
                self.process = None

    def service_actions(self):
        if (self.queue / "exclusive.pending").exists():
            self.release()

    def infer(self, payload, scene_probe):
        if (self.queue / "exclusive.pending").exists():
            self.release()
            raise DeviceBusy("An exclusive GPU job is waiting")
        if self.process is None or not self.process.is_alive():
            self.release()
            ctx = get_context("spawn")
            self.pipe, child = ctx.Pipe()
            self.process = ctx.Process(target=serve_model, args=(child, self.model_dir, self.queue), daemon=True)
            self.process.start()
            child.close()
            state, message = self.pipe.recv()
            if state != "ready":
                self.release()
                if state == "busy":
                    raise DeviceBusy(message)
                raise RuntimeError(message)
        self.pipe.send((payload, scene_probe))
        state, response = self.pipe.recv()
        if state != "ok":
            raise RuntimeError(response)
        return response


class Handler(BaseHTTPRequestHandler):
    def send_json(self, status, value):
        data = json.dumps(value).encode()
        self.send_response(status)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(data)))
        self.end_headers()
        self.wfile.write(data)

    def do_GET(self):
        if self.path == "/health":
            self.send_json(200, {"model": MODEL, "device": "cuda:0", "resident": self.server.process is not None and self.server.process.is_alive()})
        else:
            self.send_error(404)

    def do_POST(self):
        if self.path not in ("/decision", "/scene-probe"):
            return self.send_error(404)
        try:
            size = int(self.headers.get("Content-Length", 0))
            if not 0 < size <= 2 * 1024 * 1024:
                raise ValueError("Unexpected request size")
            payload = json.loads(self.rfile.read(size))
            reply = self.server.infer(payload, self.path == "/scene-probe")
        except DeviceBusy as exc:
            return self.send_json(503, {"error": str(exc)})
        except Exception as exc:
            self.log_error("%s: %s", type(exc).__name__, exc)
            self.send_json(500, {"error": str(exc)[:300]})
            return
        self.send_json(200, reply)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model-dir", type=Path, required=True)
    parser.add_argument("--queue-dir", type=Path, default=Path.home() / ".cache" / "craftax-internvl" / "queue")
    args = parser.parse_args()
    with InferenceServer(("127.0.0.1", 18766), Handler) as server:
        server.model_dir = args.model_dir
        server.queue = args.queue_dir
        server.queue.mkdir(mode=0o700, parents=True, exist_ok=True)
        print("InternVL listener ready", flush=True)
        try:
            server.serve_forever()
        finally:
            server.release()
