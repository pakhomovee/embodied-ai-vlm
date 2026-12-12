# Local LLM plays Craftax Classic

A local Ollama model selects one action per turn from the text observation in [format.md](format.md), using [prompt.md](prompt.md). The grid and nearby entities come directly from the 9×7 game state; unlike pixel observations, they remain exact at night. The model sees the current view plus its last 3 turns as chat messages: each past observation and the reply it gave, including its reasoning and action. Every 10th turn is a planning turn: the model also writes a `PLAN:` line, and that latest plan is kept as a message right after the system prompt. The system prompt is identical every turn so Ollama can reuse its cached prefix. It does not receive hidden map cells.

## Run

Install [Ollama](https://ollama.com/download), start it, and download the default model:

```sh
ollama pull qwen3:8b
uv sync
uv run viewer.py
```

The viewer opens at http://127.0.0.1:8765. Use Play, Pause, Step once and New game to control it. It shows the rendered game, the current text observation, and the exact observation and response for the previous action. Stop the server with Ctrl-C. Each game saves a separate JSONL log in `runs/`.

For a terminal-only run, use `uv run play.py`. Edit the constants at the top of `play.py` to change the model, seed, step limit or output path. The run writes observations, responses, actions and rewards to `runs/seed-10000.jsonl`, followed by a summary of achievements and duration. Existing logs for that seed are overwritten. An invalid response or unavailable Ollama server stops the run rather than silently substituting an action.

[Qwen3 8B](https://ollama.com/library/qwen3:8b) defaults to Q4_K_M and a 5.2 GB download; it should fit a 16 GB M1 Pro alongside the game, though available memory and speed depend on other applications. Set `MODEL` to `qwen3:4b` for a smaller alternative. Thinking is disabled to keep turns short. The model may still make invalid moves or fail to follow the output format.

## Run on the HPC cluster

[run_on_hpc.sh](run_on_hpc.sh) is a Slurm job for the University of Potsdam cluster. It runs Ollama inside an Apptainer image on one V100 and then runs `play.py`. Submit it from a clone in `/work` with `sbatch run_on_hpc.sh`. Output goes to `runs/`.

The cluster driver is 535, which is too old for the current Ollama image (its CUDA 13 build requires driver 550 and silently falls back to CPU). The job therefore uses Ollama 0.11.11, whose CUDA 12 build works with driver 535. The image and the model store live in `/work/ullmann4/ollama/`; the model was pulled once with `ollama pull qwen3:8b` and is shared by all jobs.

## Results

A live smoke test loaded Qwen3 8B, produced `ACTION: UP` and advanced the real game.

One HPC run (seed 10000, V100, Ollama 0.11.11) ended after 191 steps with the player dead (health 0), unlocking `collect_wood` and `collect_sapling`. It took 200 s, about 1 s per step. Gameplay performance has not been benchmarked beyond this single seed.
