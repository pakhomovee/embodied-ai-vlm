# Craftax Classic first pilot

The fixed instruction is **collect wood first, then drink water**. A run ends on the first drink, terminal state, or 48 actions for the baseline comparison. Each method has the same six choices: LEFT, RIGHT, UP, DOWN, DO and NOOP. Seeds 0–99 generated the demonstrations. Seeds 1000–1019 are the development evaluation maps; keep other seeds for the final report. Each policy gets the same environmental random keys at the same turn on each seed. Their actions can take them to different states.

## What actually ran

| Policy | Wood first | Completed both | How to read it |
|---|---:|---:|---|
| Scripted teacher | 20/20 | 20/20 | Uses the full simulator map, player direction and achievement flags to find a path. Privileged reference. |
| Uniform random | 11/20 | 1/20 | Uniform over the six allowed commands. |
| Pixel imitation | 6/20 | 1/20 | Linear action classifier on a resized 18×18 RGB frame and previous action. The task instruction is constant. |
| Pixel imitation + correct subgoal | 5/20 | 0/20 | Same features, one separately fitted classifier per phase. A scoring flag chooses the correct wood or water phase. |

These are preliminary single fits. The two learned policies use the same 1,100 teacher decisions over 100 maps. Fitting uses ridge regression against one-hot action labels. The extra subgoal input uses the simulator as a diagnostic and changes parameter count and per-head sample size. On evaluation map 1000 the pixel player issued DO 37 times in succession. This makes improving basic visual control a sensible next experiment before evaluating thought schedules.

The local CPU step times in the JSON files exclude environment compilation and file logging. They include frame conversion and synchronous simulation for one step. They are illustrative measurements on this host, not exclusive-hardware benchmarks. The game waits for the agent; this harness benchmarks sequential turns. It does not simulate continuous wall-clock movement during API inference.

## Set up and rerun on Linux CPU

From this directory with Python 3.12, use a fresh environment. The exact package versions used are in requirements.txt. The first environment run compiles JAX code and builds the texture cache.

```bash
python3.12 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
export OPENBLAS_NUM_THREADS=1
python pilot.py train --seed 0 --episodes 100 --steps 48 --out runs/train
python pilot.py teacher --seed 1000 --episodes 20 --steps 48 --frames --out runs/teacher
python pilot.py random --seed 1000 --episodes 20 --steps 48 --out runs/random
python pilot.py rgb --weights runs/train/rgb_weights.npy --seed 1000 --episodes 20 --steps 48 --out runs/rgb
python pilot.py rgb-subgoal --weights runs/train/subgoal_weights.npy --seed 1000 --episodes 20 --steps 48 --out runs/subgoal
```

Each run writes into a new directory. The training archive contains native 63×63 RGB frames, action labels, phase labels, seeds, and turn indices in demos.npz. The first action of each episode uses NOOP for the previous action. The results directory includes the trained weights, per-turn logs, per-episode scores, and a short example replay GIF.

## Time an API agent

Set OPENAI_API_KEY or DEEPSEEK_API_KEY on the machine running the scripts. Use the environment or your VM secret manager. The scripts send only the game screenshot, fixed task, and previous action. Both providers receive the same nearest-neighbor upscaled image and the same one-action instruction. Defaults are gpt-4.1-mini or deepseek-flash with thinking disabled. Both scripts accept --model. Record the requested and returned model and benchmark location when quoting results.

**For a fair latency comparison**, use the exact same saved observations on the same VM. The following commands select identical 10 frames using a fixed sampling seed. These are real demonstration frames; they measure response latency, not game success. Each command makes at most 10 paid calls, sequentially. Output contains one line per attempt, including model ID, duration, parse status and chosen action. Use the first sample as a separately labelled cold connection if reporting warm-session times.

```bash
python time_frames.py openai --frames 10 --seed 42 --out openai_times.csv
python time_frames.py deepseek --frames 10 --seed 42 --out deepseek_times.csv
```

**To see whether an API agent can play**, run it in the actual game. Start with a short capped trial. The model's action changes the next screenshot. Use equal episode limits and identical map seeds for behavioral comparisons. A 12-turn trial is a wiring check; use 48 turns for direct comparison with the included baselines.

```bash
python pilot.py openai --seed 1000 --episodes 1 --steps 12 --max-requests 12 --out runs/openai12
python pilot.py deepseek --seed 1000 --episodes 1 --steps 12 --max-requests 12 --out runs/deepseek12
```

The program reuses an HTTP session, caps response length and sends a single request per turn without automatic retries. A malformed action ends the episode, and an HTTP failure stops the run. Per-turn JSON records request-to-full-response time (api_ms), screenshot-to-parsed-action time (decision_ms, includes api_ms), synchronized game step (step_ms), and time to the next observation (turn_ms). The API measurement includes network transfer and provider processing. Report median, valid count, malformed outputs and HTTP errors. Collect more trials across sessions before quoting a tail percentile. No provider key was present when this package was created. Both adapters were exercised with simulated success, invalid action and timeout responses. No hosted latency or API policy score is included.

## References

- Craftax environment and upstream documentation: https://github.com/MichaelTMatthews/Craftax
- OpenAI image inputs: https://developers.openai.com/api/docs/guides/images-vision
- DeepSeek image inputs: https://api-docs.deepseek.com/guides/vision/
