# Nanbeige plays Craftax Classic

A separate copy of `llm-play` using [Nanbeige4.3-3B Q4_K_M](https://ollama.com/nanbeige/Nanbeige4.3-3B). It uses the same observations, planning, prompts and viewer for comparison.

Install a current Ollama release, start the server, then run from the repository root:

```sh
ollama pull nanbeige/Nanbeige4.3-3B:q4_k_m
(cd llm-play-nanbeige && uv sync --frozen)
(cd llm-play-nanbeige && uv run viewer.py)
```

Open http://127.0.0.1:8765. For a terminal run use `(cd llm-play-nanbeige && uv run play.py)`. Logs are written to `llm-play-nanbeige/runs/`. Settings are in `play.py`.

## Results

No runs yet. The model and Ollama compatibility have not been tested. The older Ollama image used by `llm-play` on the HPC may not support this model; validate a current CUDA-compatible image before running there.

For questions about a fixed example board, start Ollama and run:

```sh
(cd llm-play-nanbeige && uv run board_viewer.py)
```

Open http://127.0.0.1:8766. The board text is editable; the displayed illustration stays fixed. Two-letter codes are not guaranteed to be single tokens.
