#!/usr/bin/env bash
# Serve Qwen3-VL-8B-Thinking for the harness (profiles qwen3_vl, qwen3_vl_8k): past turns keep their thinking, and a
# request's thinking_token_budget ends the thinking with "\n</think>\n\n" (the engine's budget forcing).
# Usage: [PORT=8010] [MAX_LEN=122880] scripts/serve_qwen3_vl.sh [extra vllm args...]
# On a 32 GB RTX 5090 with an fp8 KV cache at 0.95 utilization, 8.78 GiB is left for the KV cache: 131,072 tokens
# (9.0 GiB) does not fit, 122,880 (8.44 GiB) does.
set -euo pipefail
cd "$(dirname "$0")/.."
export MAX_LEN=${MAX_LEN:-122880} MAX_IMAGES=${MAX_IMAGES:-1024}
exec scripts/serve_vllm.sh /data/models/Qwen3-VL-8B-Thinking qwen3-vl-8b-thinking \
  --reasoning-parser qwen3 --reasoning-config '{"reasoning_end_str": "\n</think>\n\n"}' \
  --chat-template templates/qwen3_vl_keep_thinking.jinja "$@"
