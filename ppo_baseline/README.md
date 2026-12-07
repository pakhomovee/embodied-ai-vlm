# Pixel PPO baseline

This entry point trains four independent CNN actor/critic policies from ordinary
Craftax Classic resets. The first two tasks match the repository; two sword tasks
extend the baseline. This is not completion of all Craftax achievements.

| `--task` | Native target achievement | Action cap | BC demonstrations |
|---|---|---:|---|
| `wood_pickaxe` (default) | MAKE_WOOD_PICKAXE | 32 | Task A |
| `stone_pickaxe` | MAKE_STONE_PICKAXE | 72 | Task B |
| `wood_sword` | MAKE_WOOD_SWORD | 32 | None; live PPO |
| `stone_sword` | MAKE_STONE_SWORD | 72 | None; live PPO |

Each task has its own network, checkpoint, and evaluation denominator. The actor receives only
63×63 RGB pixels and outputs one of all 17 native actions. Native achievement
flags are used only for rewards, termination, and scoring.

The repository already has `checkpoint/ppo.py`, a throughput smoke learner, and
`checkpoint/t4_ppo.py`, a short training experiment. This package reuses its
`ActorCritic` and extends the workflow with finite train-map splits, periodic
checkpoints, configurable budgets, optional demonstration initialization,
development checkpoint selection, and explicit final evaluation. Existing
experiments and checkpoint formats remain unchanged.

## Data found in this repository

- `checkpoint/data/train/000.npz` through `003.npz`: crafting demonstrations.
- `checkpoint/data/dev/000.npz`: held-out development demonstrations.
- `checkpoint/metrics/train.json` and `dev.json`: SHA-256 manifests.
- `craftax_pilot/vm_results/train/demos.npz`: older wood-then-water pilot, a
  different task/action interface; not used by this learner.

Run `python -m ppo_baseline.audit_data` to verify the crafting shard checksums and
count the transitions. The verified training set contains 7,603 transitions in
400 episodes: 2,321 Task A and 5,282 Task B transitions. The development shard
contains 719 transitions in 60 episodes, including supplied-wood diagnostic
pairs; PPO evaluation uses only the 20 ordinary development resets per task.
No external dataset is needed. PPO trains on fresh
on-policy game interactions. Optional BC initialization uses only the selected pickaxe task’s actions
and pixels from the four **training** shards; no oracle labels enter the actor.

Train maps are seeds 2000–2199, development maps 3000–3019, and final maps
4000–4039. Both reset and step keys use the project's split-key convention. New
training episodes sample only training seeds. A cap ends the finite-horizon task,
so GAE never bootstraps across success, death, or the cap. Changing `--horizon`
changes the benchmark and is recorded in the run configuration.

## Run all four tasks

```bash
python -m ppo_baseline.suite --require-gpu --out /content/drive/MyDrive/craftax/plain \
  --steps 2000000
python -m ppo_baseline.suite --out /content/drive/MyDrive/craftax/plain --evaluate dev
# After development selection only:
python -m ppo_baseline.suite --out /content/drive/MyDrive/craftax/plain --evaluate final
```

The budget is **per task** (8 million total for this example), and jobs run
sequentially on one GPU. Add `--resume` to continue a partially completed suite;
finished tasks are skipped by their cumulative target and unstarted tasks begin
fresh. `--tasks wood_pickaxe stone_pickaxe` restricts the suite. Add `--assisted`
for a separately reported suite with stage rewards for all tasks and 20 BC
epochs for the two pickaxe tasks only. Sword tasks have no matching demonstrations
and reject nonzero `--bc-epochs`. `summary-dev.json` and `summary-final.json`
contain per-task success counts. Use `--task` with the individual training entry
point to select one task; its action cap defaults to the table above.

## Colab (recommended for sustained training)

Open `notebooks/ppo_baseline_colab.ipynb`, choose a GPU runtime, and run the cells.
The notebook checks GPU visibility, verifies the data, runs a short smoke, mounts
Drive for durable checkpoints, trains, and evaluates. Any Colab GPU supported by
its installed JAX CUDA stack can be used; no T4-only check is imposed. Setup
constrains the existing JAX, jaxlib, and CUDA plugins instead of replacing them.
A dependency conflict fails visibly rather than silently disabling the GPU.

Plain PPO (the default, sparse goal reward):

```bash
python -m ppo_baseline.train --require-gpu --out /content/drive/MyDrive/craftax/ppo \
  --steps 2000000 --envs 8
```

A separate assisted experiment, if sparse exploration stalls:

```bash
python -m ppo_baseline.train --require-gpu --out /content/drive/MyDrive/craftax/bc-ppo \
  --steps 2000000 --envs 8 --bc-epochs 20 --reward stages
```

Report this second run as **BC-initialized, shaped-reward PPO**, separately from
plain PPO. Shaping adds 0.1 for first collecting wood and 0.25 for first placing a
table; stone tasks also get 0.25 each for a wooden pickaxe and first stone.
The target achievement gives 1. No reward repeats within an episode.
Success is always the native pickaxe achievement, never the shaped return.
Behavior cloning alone does not guarantee closed-loop success.

Two million transitions are an initial budget, not a claim that the game is
solved. Inspect development results and extend the budget if needed. At the
measured steady-state `steps_per_second`, estimate remaining time as remaining
transitions divided by that rate; the initial updates include compilation. Use a
fresh directory and `--envs 4` if a GPU runs out of memory. Resume requires the
same batch shape, seed, reward, horizon and initialization configuration.

```bash
# --steps is the cumulative target, not an additional budget.
python -m ppo_baseline.train --require-gpu --out /content/drive/MyDrive/craftax/ppo \
  --steps 4000000 --envs 8 --resume
python -m ppo_baseline.train --out /content/drive/MyDrive/craftax/ppo --evaluate dev
# Run final ONCE after selecting the method/budget using dev only.
python -m ppo_baseline.train --out /content/drive/MyDrive/craftax/ppo --evaluate final
```

For the assisted run, repeat `--bc-epochs 20 --reward stages` on resume. BC is not
repeated. The full optimizer, RNG, environment state, observations and episode
counters are restored. Learning uses clipped policy and value objectives, GAE
(gamma .99, lambda .8), three epochs, entropy .01, value coefficient .5, gradient
clipping 1, and Adam 2e-4. Rollouts are stored as uint8.

## Local validation

The inspected device is an Apple M1 MacBook Pro with 16 GB RAM and no NVIDIA
CUDA GPU. CPU smoke tests are feasible; a long pixel-PPO run should use Colab.
JAX's platform support is described in its
[installation guide](https://docs.jax.dev/en/latest/installation.html).
Use Python 3.11 or newer in an isolated environment:

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install 'jax[cpu]==0.10.2' -r ppo_baseline/requirements.txt pytest
JAX_PLATFORMS=cpu python -m pytest -q tests/test_ppo_baseline.py tests/test_ppo_suite.py
JAX_PLATFORMS=cpu PPO_INTEGRATION=1 python -m pytest -q tests/test_ppo_baseline.py tests/test_ppo_suite.py
JAX_PLATFORMS=cpu python -m ppo_baseline.train --out runs/ppo-smoke \
  --envs 1 --rollout 2 --minibatch 2 --epochs 1 --horizon 2 --steps 2
```

The integration test runs real Craftax updates and verifies that restored state
produces exactly the same subsequent update. The smoke command also exercises
checkpoint selection and evaluation; its two-action horizon is **only a test**.

## Outputs and interpreting results

- `config.json`, `provenance.json`: settings, package versions, source revision,
  backend, and algorithm label.
- `latest.msgpack`: atomic, complete resume snapshot, every 25 updates by default.
- `best.msgpack`: best greedy native-success rate on development maps, first wins
  ties. It includes the associated update number.
- `metrics.jsonl`: per-update losses, entropy, approximate KL, throughput,
  episode counts and training achievements. After an interrupted run, old log
  rows beyond the last saved update can repeat; the snapshot is authoritative.
- `dev-*.json`: per-map development outcomes every 100 updates and at the end.
- `eval-{dev,final}-{best,latest}.json`: explicit evaluation, success rate,
  per-seed outcomes and a descriptive Wilson interval.

The requested step budget rounds up to a complete rollout batch. There are no
hidden warmup training updates. Final maps never select checkpoints. Development
scores are descriptive because they select the model. Report final successes
out of 40, the horizon, training seed, reward mode and whether BC was used.
Repeat independent training seeds for a stronger baseline; a single seed is not
a robust performance estimate. No trained winning checkpoint is bundled by this
implementation: that claim requires the saved held-out evaluation results.

To inspect behavior, save a development episode as a 4× enlarged GIF and an
accompanying action log (the JSON records native success even when the replay
fails):

```bash
python -m ppo_baseline.replay --out runs/ppo --seed 3000
```

See [implementation validation](VALIDATION.md) for executed tests, data counts,
CPU timing, and the limits of the current results.

After explicit final evaluation, package measured results and selected models:

```bash
python -m ppo_baseline.report --run runs/plain-suite --out runs/plain-results \
  --split final --include-models
```

The exporter writes Markdown, CSV, JSON, per-task evidence, model SHA-256 hashes,
and a ZIP archive. Missing tasks are shown as pending; incomplete or duplicated
final-map cohorts cause an error instead of being presented as complete results.

For figures, install `matplotlib` and run `python -m ppo_baseline.plots --run
runs/plain-suite --out runs/plain-results` before packaging. The figures show
recorded development curves and held-out final success with Wilson intervals;
missing task results remain explicitly pending.

`python -m ppo_baseline.finish --root /content/drive/MyDrive/craftax` is the
fixed-budget completion workflow for the current day’s experiment. Stop other
training processes before running it. It trains/resumes the assisted suite first,
then completes the plain suite, evaluates both, saves development replays, and
packages both methods. Both budgets are fixed before final evaluation; final maps
must not be used for subsequent tuning. Existing saved runs resume automatically.
