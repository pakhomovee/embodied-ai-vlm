# SO-101 multitask checkpoint handoff

The [round 20 release](https://huggingface.co/StanleyYang/so101-multitask-dagger-mt01/tree/round-20) is pinned to Hugging Face commit `637df573fbc2cc32be5ed7321e1a52da1ad86579`. The [round 15 release](https://huggingface.co/StanleyYang/so101-multitask-dagger-mt01/tree/round-15) and [round 10 release](https://huggingface.co/StanleyYang/so101-multitask-dagger-mt01/tree/round-10) remain available. All checkpoints were trained in simulation. Real-world performance is unknown.

## Quick test without a simulator

Use Python 3.12. This loads the published architecture and weights on CPU and checks finite predictions and shapes for all three tasks. No camera, robot or training dataset is required.

```bash
python -m venv .venv
source .venv/bin/activate
python -m pip install huggingface_hub
hf download StanleyYang/so101-multitask-dagger-mt01 --revision round-20 --local-dir runs/hf-r20
python -m pip install -r runs/hf-r20/requirements.txt
(cd runs/hf-r20 && sha256sum -c SHA256SUMS && python example.py)
```

The inference file is `model.safetensors`. The full checkpoint `latest.pt` includes 145 AdamW parameter states, the actor and the CPU and CUDA RNG states. Its SHA-256 is `2fb3ef34cbcf0e399c2485b00bb96b3ec19f205a71e77c8f57f28779f2999f8b`.

## Closed-loop simulation

Use revision `1efb6b6` on the `dagger` branch with a Vulkan-capable SAPIEN renderer to reproduce the evaluation and training settings below. Current code uses [wider randomization ranges](../policy/multitask.md#domain-randomization-profiles) and a revised front-camera model. Evaluate checkpoints on the same revision for a matched comparison. Start at the project root with the downloaded files under `runs/hf-r20/`. The project evaluator reads the full checkpoint directly. The optional SafeTensors path requires the `safetensors` package. The example below uses the full checkpoint, so the standalone loader is optional.

```bash
uv sync --locked --extra training
export PATH="$PWD/.venv/bin:$PATH"
export PYTHONPATH="$PWD:$PWD/src"
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
python scripts/evaluate_multitask.py runs/hf-r20/latest.pt \
  --device cpu --streams 2 --per-task 1 --output runs/r20-smoke.json
python scripts/evaluate_multitask.py runs/hf-r20/latest.pt \
  --device cuda --streams 8 --profile sim2real --per-task 100 \
  --seed-start 13000000 --output runs/r20-sim2real.json
```

The [evaluation script](../../scripts/evaluate_multitask.py) uses one policy request at a time with separate observation histories, native 640 × 480 rendering and area downsampling to 192 × 144. Each output includes the checkpoint hash, per-task success rates and per-episode outcomes, initial placements and domain parameters. Use a new output file for each run. For the fixed validation seeds, use `--profile legacy --seed-start 9000000`. Training-time validation groups requests dynamically, which can change individual BF16 predictions. Compare checkpoints with the same device and batching strategy.

## Validation and checkpoint choice

All rates below use 100 simulations per task with 45-second deadlines and the updated placement rules. Lift requires a three-second hold. Stack requires a grasp and a stable, released red-on-green placement. Sort requires both cubes released, supported and stable inside their assigned zones. Stack and Sort each require 0.5 seconds of stability. Earlier records used different scoring and deadlines. See the [complete history](../../experiments/multitask/validation.csv).

| Profile | Round | Lift | Stack | Sort | Overall |
|---|---:|---:|---:|---:|---:|
| Legacy | 10 | 100% | 95% | 98% | 293/300 |
| Legacy | 11 | 100% | 87% | 80% | 267/300 |
| Legacy | 12 | 100% | 99% | 92% | 291/300 |
| Legacy | 13 | 100% | 90% | 90% | 280/300 |
| Legacy | 14 | 100% | 90% | 95% | 285/300 |
| Legacy | 15 | 100% | 93% | 97% | 290/300 |
| Legacy | 16 | 99% | 95% | 96% | 290/300 |
| Legacy | 17 | 99% | 92% | 94% | 285/300 |
| Legacy | 18 | 97% | 98% | 90% | 285/300 |
| Legacy | 19 | 99% | 93% | 94% | 286/300 |
| Legacy | 20 | 99% | 96% | 95% | 290/300 |
| Sim2real | 10 | 97% | 81% | 84% | 262/300 |
| Sim2real | 15 | 99% | 82% | 96% | 277/300 |
| Sim2real | 20 | 99% | 91% | 96% | 286/300 |

The [paired comparison](../../experiments/multitask/paired-10-15-20.csv) used 300 fresh scenes with identical settled object poses and randomization parameters for all three checkpoints. Round 20 improved from 277 to 286 successes over round 15. The entire net gain was on Stack (82 to 91). The expanded profile changes many factors together. It does not isolate the effect of one change. Round 10 led fixed validation through round 20. The latest release carries the round 20 optimizer state. The local `best.pt` contains inference weights and scores only.

## How the policy was trained

| Stage | Samples and updates |
|---|---|
| Round 1 | Three BC epochs on 1,000 successful demonstrations per task, 23,610 AdamW steps. The original run added a third epoch after the second-epoch check. |
| Rounds 2–10 | Nine rounds with 600 student trajectories and 750 updates each. The optimizer reached step 30,360. |
| Rounds 11–15 | Retained the actor and AdamW state. Started a new correction buffer at round 11 after the expert and scoring changes. Collected 3,000 trajectories and 59,999 labeled windows, ending at step 34,110. |
| Rounds 16–20 | Continued with the same buffer and optimizer for 3,000 more trajectories, 60,000 windows and 3,750 updates. Reached optimizer step 37,860 in about 46 minutes. |

The [policy design](../policy/multitask.md) describes the architecture, binary gripper and losses. The [round 11–20 audit](../../experiments/multitask/audit-11-20.json) records per-task episode counts, recovery windows and randomization counts. The [round 16–20 configuration](../../experiments/multitask/rounds-16-20.json) uses portable paths. The inherited `bc_epochs` value is unused when the trainer loads an existing checkpoint.

- Each round freezes the previous actor for collection. Six simulators and twelve replay workers share a 4090 Laptop GPU and host CPU. Each of five blocks contains 40 full trajectories per task and triggers 150 optimizer updates. Collection and optimization overlap.
- Each 64-example update in rounds 16–20 draws 32 current corrections, 16 from earlier rounds starting at 11, and 16 BC examples. Task assignment balances over three updates. Sampler V3 shortlists up to 28 decisions, keeps up to 20 and increases the sampling weight for failures and recovery events. See [sampling details](streamed-sampling.md).
- The head learning rate is fixed at 1e-5 and the backbone rate at 1e-6. AdamW uses weight decay 1e-4 and gradient clipping at norm 1. Training uses BF16 autocast. The four loss weights are 1, 0.05, 0.1 and 0.05 for arm targets, gripper intent, localization and grasp.
- Student collection uses the expanded `sim2real` profile with independent 25% nominal assignments for joint calibration, visuals and physics. Perturbed joint gains span ±4% and offsets span ±4°. Replay restores the command delay queue. The current experts are Lift V6, Stack V7 and Sort V7.
- The audited BC set retains the original recordings except for Stack indices 233, 377 and 437, regenerated with V7. Stored episodes retain their original calibration up to ±2% and ±2°. The loader applies seeded image effects to the 750 visually randomized examples per task. Regenerating an entire dataset with the current defaults produces a different experiment.

## Reproduce the continuation from round 15

The following recipe documents rounds 16–20. For that starting checkpoint, download the earlier release separately.

```bash
hf download StanleyYang/so101-multitask-dagger-mt01 latest.pt --revision round-15 --local-dir runs/hf-r15
```

The full replay buffer and BC recordings are separate training data. They are unnecessary for inference. For a matching continuation, transfer the following local files from the training machine. Dereference symlinks when copying between machines. The `bc/` cache can be rebuilt from the source archives.

| Destination in the project | Files |
|---|---|
| `runs/mt-02/demonstrations/` | Audited `recipe.json`, `manifest.json` and all three task directories of BC archives |
| `runs/mt-04/latest.pt` | Full round 15 training checkpoint, available as `runs/hf-r15/latest.pt` after download |
| `runs/mt-04/best.pt` | Round 10 actor and updated validation scores from the training run |
| `runs/mt-04/checkpoints/round-10.pt` | Original round 10 full checkpoint, also available as `latest.pt` at the Hugging Face `round-10` revision |
| `runs/mt-04/round-11/` through `round-15/` | Each task’s 200 sets of `.npy`, `.npz` and `.rgb` corrections per round |

Use a fresh destination when extending a completed run. The trainer checks `config.json` against the launch options, including the ending round and absolute paths. Preserve the previous run and allow the trainer to write a new config in the prepared destination. Check the BC recipe and manifest hashes against the published configuration before starting.

```bash
python scripts/train_multitask.py --data runs/mt-02/demonstrations \
  --output runs/mt-04 --rounds 20 --replay-start 11 --head-lr 1e-5 \
  --bc-per-task 1000 --student-per-task 200 --block 40 --updates 750 \
  --streams 6 --workers 12 --validation 100 --budget 28 --seed 42 \
  --profile sim2real --validation-profile legacy
```

Follow `metrics.jsonl` and the per-round validation files. The trainer checkpoints at round boundaries. Rerun the same command after an interruption to reuse finished corrections and repeat the interrupted round’s optimizer updates. Exact bitwise reproducibility across machines is not guaranteed.

For a subsequent continuation from round 20, use its full checkpoint as `latest.pt`, include all correction directories from rounds 11–20, retain `--replay-start 11` and select an ending round above 20 in a new run directory.
