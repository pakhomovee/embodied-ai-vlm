# Multitask DAgger on one GPU

Run the [trainer](../../scripts/train_multitask.py) from the repository root after the [expert generator](multitask-bc.md) publishes `dataset/sim/multitask-bc-01/manifest.json`. Use the training environment, Vulkan rendering and a BF16-capable CUDA GPU. The first run loads ImageNet ResNet-18 weights.

## Continuation from round 10

The [round 11–15 configuration](../policy/multitask.md#round-1115-continuation) uses `--rounds 15 --replay-start 11 --head-lr 1e-5 --profile sim2real --validation-profile legacy`. Resume from the round-10 actor and optimizer in `latest.pt` with its original parent pinned at `checkpoints/round-10.pt`. The run selects checkpoints against the updated round-10 baseline. The first continuation round uses the same 32/32 mix as round 2. The trainer applies deterministic camera effects to the visually randomized subset of cached version-1 demonstrations and records their seeds in `bc-camera-seeds.json`.

## Full-length rollout schedule

```bash
python scripts/train_multitask.py --output runs/mt-01
```

| Stage | Episodes per task | Optimization |
|---|---:|---|
| Round 1, behavior cloning | 1,000 expert demonstrations | Two balanced passes by sample count |
| Rounds 2–10, DAgger | 200 student episodes each round | 750 optimizer steps each round |
| Validation after every round | 100 fixed held-out episodes | Select by mean success across tasks |

The nine student rounds collect 5,400 episodes in total and retain up to 108,000 correction windows. Use `--bc-per-task` for demonstrations and `--student-per-task` for rollouts. The older `--per-task` flag sets only the student count. Use `--validation` to change the number of held-out episodes per task.

Student rollouts continue until success, a fall or the task deadline. Lift, Stack and Sort each allow 1,350 commands (45 seconds at 30 Hz). A missed grasp or dropped cube that remains on the table can lead to a retry. The sampler considers these recoveries across the entire trajectory. The `--budget` option controls how many decision points receive teacher queries. Each teacher continuation supplies up to 30 labels, with masking after termination or timeout. Validation uses native rendering and the original task scorers.

## Training and collection

- The [actor](../../src/so101/policy/multitask.py) implements the [four-frame design](../policy/multitask.md). Single-arm and dual-arm samples use separate forward passes with one optimizer update per 64 examples. Each source rotates the extra examples among tasks. The default loss multipliers for arm, gripper, localization and grasp are 1, 0.05, 0.1 and 0.05. Override them with `--coefficients`.
- AdamW uses weight decay 0.0001 and gradient clipping at 1. BC warms up for up to 500 steps, then decays from 0.0003 to 0.00005. DAgger uses one cosine decay across all nine rounds to 0.00001. The backbone uses one tenth of those rates.
- Six simulator workers share RGB slots with one GPU inference coordinator. Inference caches three previous frame embeddings per stream and uses CUDA graphs. Twelve CPU workers independently replay shortlisted boundaries with the same calibration and physics. Replay checks physical state, scorer state, first teacher command and phase. The [sampler](streamed-sampling.md) keeps up to 20 windows from 28 candidates. Change pool sizes with `--streams` and `--workers`.
- DAgger renders directly at 192 × 144 with scaled intrinsics. Pixel filtering can differ from BC and validation. Use `--native` to render at 640 × 480 and resize before student inference and storage. Calibration and visual settings have independent shuffled assignments with 50 nominal episodes each per 200 student resets.
- Each round collects with a frozen copy of the previous actor. After 40 episodes per task are ready, the learner starts 150 updates on that block while collection continues. Round 2 uses 32 fresh and 32 BC samples per batch. Later rounds use 32 fresh, 16 from earlier DAgger rounds and 16 BC. Host reads and CUDA transfers run ahead of training.

## Failure and recovery sampling

Sampler V3 gives the first eight selections to recovery events when available, split four per arm for Sort. The 28-candidate and 20-window limits stay the same. Phase and temporal coverage can add further recovery windows.

Within each task, the multitask trainer shuffles a list of window indices. Each DAgger window appears once, plus once if the student episode timed out or fell, plus once if either arm has a recovery tag. A recovery in a failed episode therefore has three entries. These weights change how often a correction is drawn. They leave the task and source quotas, loss weights and BC sampling unchanged. A block can end partway through a shuffle. The first priority is to select more useful corrections, and these weights have yet to be evaluated in training.

Use a fresh run directory for V3. Earlier archives have a different shortlist and sampler version.

## Storage and resuming training

Use a local SSD. The trainer stores interleaved RGB once per distinct frame for fast random reads. Allow about 100 GB for the BC cache at observed demonstration lengths and up to 84 GB for student RGB at 20 windows with four distinct frames each. Allow extra space for indices, metadata, temporary files and checkpoints. Keep the original BC archives. Each correction has a `.npy` window index, a `.rgb` frame file and an `.npz` with phase traces, recovery tags, seed, domain parameters and acknowledged commands. With one-step latency, the first motor target holds the initial pose and subsequent motor targets use the previous acknowledged command.

Follow `metrics.jsonl` for losses, throughput, saved windows, timeouts and validation scores. The highest mean task success rate selects `best.pt`. Rerun the same command to load `latest.pt` from the last completed round. Complete corrections from an interrupted round are reused and its optimizer updates repeat from that checkpoint. Use a fresh output directory when switching from the earlier schedule with adaptive cutoffs.

For a three-round wiring check, use `--smoke` with a separate output directory. This test alone uses 17-command deadlines and cannot measure policy quality.
