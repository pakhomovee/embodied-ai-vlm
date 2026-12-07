# Craftax Classic CPU checkpoint

Collect wood first, then drink water. [VM results and replays](results.md) · [Supplied pilot and its measurements](craftax_pilot/README.md)

## First run

From the repository root on Linux, run the following in Bash. Setup prefers Python 3.12 (the pilot version) and otherwise uses python3. This VM used 3.14.4 with every original package pin. The first reset and step compile on CPU and build the texture cache. The RTX 5090 is unnecessary.

```bash
bash setup.sh
source .venv/bin/activate
export TMPDIR="$PWD/.runtime/tmp" JAX_COMPILATION_CACHE_DIR="$PWD/.cache/jax"
export JAX_PLATFORMS=cpu OPENBLAS_NUM_THREADS=1
cd craftax_pilot
python smoke.py --out runs/smoke
bash baselines.sh runs/local
```

The smoke test saves the reset screen and two subsequent observations and checks the wood and drink flags on seed 1000. The baseline script regenerates demonstrations on seeds 0–99, fits both pilot classifiers and evaluates all four policies on seeds 1000–1019. Each command creates fresh output directories. Choose a new output path for a second run. The original archive and its extracted logs are available under `Craftax_First_Pilot.zip` and `craftax_pilot/results/`. Measurements from this checkout are under `craftax_pilot/vm_results/`.

All policies play Craftax-Classic-Pixels-v1 with LEFT, RIGHT, UP, DOWN, DO and NOOP. A drink ends the episode, with success only if wood was acquired on an earlier turn. Game termination and the 48th action also end a baseline episode. Each policy gets the same reset and turn-indexed environment keys per seed. The random policy has its own seeded uniform action generator.

The scripted teacher reads the map, orientation and achievements to pathfind. Ordinary imitation has only the local 63×63 RGB screen (resized to 18×18) and the previous action, initially NOOP. The fixed task is the same throughout. Ridge regression fits the teacher’s action labels. The diagnostic imitation player fits one set of weights per subgoal and uses a simulator flag to select it. The scorer reads achievements after each step. Replay annotations on the first local evaluation map come from the simulator after the action has been chosen.

## Hosted benchmarks

Run from `craftax_pilot/` in the activated environment above. Supply `OPENAI_API_KEY` or `DEEPSEEK_API_KEY` through your shell environment or secret manager. Run one command at a time on the same VM. Each command below works independently using the checked-in demonstrations or the live game.

**A. Matched screenshots.** Both providers receive the same ten training frames sampled without replacement with seed 42, upscaled to 189×189 with nearest-neighbor interpolation. The adapter sends the fixed task, previous action and one-action request on every call. Compare the median time to receive a complete reply, first-call time and valid replies out of ten. Any teacher agreement measures single decisions.

```bash
python time_frames.py openai --data vm_results/train/demos.npz --out runs/openai_frames.csv
python time_frames.py deepseek --data vm_results/train/demos.npz --out runs/deepseek_frames.csv
```

**B. One live episode.** Each valid action advances the game by one step. A malformed action ends the episode before a step. The script saves per-attempt JSONL, the episode score and an annotated GIF.

```bash
python pilot.py openai --seed 1000 --episodes 1 --steps 12 --max-requests 12 --frames --out runs/openai_live
python pilot.py deepseek --seed 1000 --episodes 1 --steps 12 --max-requests 12 --frames --out runs/deepseek_live
```

The requested models are `gpt-4.1-mini` and `deepseek-flash` (thinking disabled). See the requested model in the summary and the returned model on each reply. Both experiments use sequential requests with no automatic retries. Run each experiment once per available provider, up to 10 + 12 requests. Stop that provider after a rejection or timeout. Check model access and documented image support before scheduling any further trial. Record any explicitly chosen replacement via `--model`. [OpenAI model details](https://platform.openai.com/docs/models/gpt-4.1-mini) · [DeepSeek documentation](https://api-docs.deepseek.com/)

Live `api_ms` measures request to full response. On an error the timer records time to failure. `decision_ms` covers screenshot conversion, encoding, API wait and action parsing. `step_ms` covers only the synchronized Craftax step to the next observation. These clocks are monotonic. Count applied actions from rows with a step time, and invalid replies from the status field. A single 12-action trial checks integration. Comparing behavior with the local table requires multiple matched maps and a 48-action cap in a subsequent experiment.

## Two-week crafting experiments

The wooden- and stone-pickaxe experiments use all 17 native actions and separate training, development and final map splits. See the [current checkpoint report](checkpoint/CONTINUATION.md), [initial CPU results](checkpoint/REPORT.md), [task and observation protocol](checkpoint/PROTOCOL.md), and [CPU and Colab commands](checkpoint/RUN.md). The first T4 entry point is `t4_smoke.py`.

## PPO crafting baseline suite

The [PPO baseline guide](ppo_baseline/README.md) and
[Colab notebook](notebooks/ppo_baseline_colab.ipynb) train four independent pixel
policies: wooden pickaxe, stone pickaxe, wooden sword, and stone sword. The suite
supports plain PPO, an explicitly labeled assisted variant, periodic resumable
checkpoints, per-task development selection, and reserved final-map evaluation.
The existing crafting demonstrations are already under `checkpoint/data/train/`;
plain PPO requires no offline dataset. Winning performance must be established by
held-out native-achievement results, not by completion of a training run.
