#!/bin/sh
# Ollama keeps completed download chunks while its server stays running.
# Retry interruptions until the model is downloaded; stop with Ctrl-C.
while ! ollama pull qwen3:8b; do
    echo "Download failed; retrying in 30 seconds..." >&2
    sleep 30
done
