# Local LLM plays Craftax Classic

A local Ollama model selects one action per turn from the text observation in [format.md](format.md), using [prompt.md](prompt.md). The grid and nearby entities come directly from the 9×7 game state; unlike pixel observations, they remain exact at night. The model sees the current view and three recent actions, including inventory changes. It does not receive prior conversation or hidden map cells.

## Run

Install [Ollama](https://ollama.com/download), start it, and download the default model:

```sh
ollama pull qwen3:8b
uv sync
uv run play.py
```

Edit the constants at the top of `play.py` to change the model, seed, step limit or output path. The run writes observations, responses, actions and rewards to `runs/seed-10000.jsonl`, followed by a summary of achievements and duration. Existing logs for that seed are overwritten. An invalid response or unavailable Ollama server stops the run rather than silently substituting an action.

[Qwen3 8B](https://ollama.com/library/qwen3:8b) defaults to Q4_K_M and a 5.2 GB download; it should fit a 16 GB M1 Pro alongside the game, though available memory and speed depend on other applications. Set `MODEL` to `qwen3:4b` for a smaller alternative. Thinking is disabled to keep turns short. The model may still make invalid moves or fail to follow the output format.

## Results

No model gameplay run has been measured yet.
