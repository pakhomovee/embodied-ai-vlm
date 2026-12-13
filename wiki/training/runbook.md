# Train Lift and Stack on the GPU VM

Use the [curated LeRobot v3 release](../data/README.md#curated-simulation-demonstrations) and the [chunk policy](../policy/README.md). Run each task independently. After BC evaluation, use the selected checkpoint for [residual PPO](#5-train-residual-ppo-on-lift).

## 1. Prepare the GPU server

Use a checkout containing the current changes or the source bundle from this handoff. From the workstation, replace `user@gpu-server` with the VM login.

```sh
scp runs/so101-chunk-bc-v1.tar.gz user@gpu-server:~/
```

On the VM, start in the existing project directory with the working Python 3.12 CUDA environment. Extract the bundle in a fresh sibling directory so the previous checkout and runs stay intact.

```sh
export PYTHON_BIN="$PWD/.venv/bin/python"
mkdir ../so101-chunk-bc-v1 && cd ../so101-chunk-bc-v1
tar -xzf ~/so101-chunk-bc-v1.tar.gz
export PYTHONPATH="$PWD/src"
nvidia-smi
"$PYTHON_BIN" - <<'PY'
import cv2, duckdb, sapien, torch, torchrl, torchvision, so101
print(so101.__file__, torch.__version__, torch.version.cuda)
assert torch.cuda.is_available()
x = torch.rand((64,64), device="cuda", requires_grad=True)
(x @ x).mean().backward()
torch.cuda.synchronize()
print(torch.cuda.get_device_name())
PY
"$PYTHON_BIN" -m unittest -v tests.test_simulation tests.test_chunk_bc tests.test_lerobot_export
```

Check that the printed module path belongs to the new source tree. The shell variables must be present in the training shell, including inside tmux. The launcher accepts `BC_DATA` for a different local copy of the same pinned release. For a different release, use `train_bc.py --data` directly. If using a current checkout directly, skip extraction and set `PYTHON_BIN` and `PYTHONPATH` there. For a fresh server with a compatible driver, `uv sync --locked --extra training --extra data` provisions a new environment. Preserve the working CUDA build when reusing an existing server. SAPIEN also needs NVIDIA Vulkan graphics support for rollouts. Torchvision downloads the ResNet-18 ImageNet weights once unless already cached.

## 2. Stage and verify the simulation subset

Use the VM's existing Yandex S3 credentials. Append `--profile yc` if that is the configured profile. The downloader accepts standard AWS environment credentials. Keep keys out of code, logs and shell history.

```sh
"$PYTHON_BIN" scripts/download_sim_demos.py
```

If the training interpreter lacks boto3, use a temporary downloader environment with `PYTHONPATH` still set to the current source tree.

```sh
uv run --no-project --python 3.12 --with boto3 --with hydra-core python scripts/download_sim_demos.py
```

Expect **283 verified files** including `manifest.json`, plus `SHA256SUMS`, about 100 MiB. The [download configuration](../../configs/download_dataset.yaml) pins the SHA-256 of that list. Each selected file is verified and reused on retry. The full list includes optional files omitted by this command. No manual extraction or conversion is needed. The default shortcut selects the curated release. Use `--prefix lerobot-v3` only for a comparison against the original data.

### Verify commands and observations

The training directories are `dataset/lerobot-v3-bc-v1/sim/lift` and `dataset/lerobot-v3-bc-v1/sim/stack`. The loader checks Parquet row indices, video ranges, state dimensions and action labels. BC checks that every command round-trips exactly through the configured adapter from the previous command. Images and measured state were regenerated for the accepted trajectories at build time. Prepared runs read the MP4s directly. A mismatch in slew limits stops training. See [recovery details](../data/README.md#how-the-replays-were-produced).

| Seed 42 | Successful train / validation episodes | Train / validation steps | Coverage |
|---|---:|---:|---|
| Lift | 31 / 9 | 9,367 / 2,679 | 14 / 8 meet the hold requirement |
| Stack | 40 / 10 | 11,507 / 2,681 | All finish by 390, including 8 / 3 controller-assisted cases |

Inspect `dataset.json` for `alignment=prepared`, `criterion`, `used_steps`, the release checksum and any exclusions. Both tasks retain 50 parent entries. Lift has two recordings from one reset seed. Splitting before exclusions keeps all versions of that seed on one side.

### Lift hold coverage

The 22 hold demonstrations contain a full three-second dwell. The remaining 18 end at the first qualifying 5 cm crossing. Ten of the 40 retained examples cross after action 300. Only 14 training demonstrations cover holding, so check the closed-loop hold rate and duration alongside height success. Add varied holds with active corrections if stable grasping remains rare.

## 3. Train Lift then Stack

```sh
bash scripts/run_chunk_bc.sh
```

Pass `lift` or `stack` to run a single task. The [launcher](../../scripts/run_chunk_bc.sh) checks the selected local files against the pinned checksum list before opening a run, checks CUDA, trains seed 42 for 20 epochs per task with batch size 32 and two workers, then evaluates the selected checkpoint on 100 development seeds. A new attempt requires a fresh run name. For example, use `RUN_TAG=chunk-bc-v1-small-s42 BC_BATCH_SIZE=16 BC_WORKERS=0 bash scripts/run_chunk_bc.sh stack` for lower memory use.

Each epoch logs training and validation L1 and the previous-command copy baseline. Epochs 1, 5, 10, 15 and 20 run the same 20 closed-loop seeds from 600000 with a 390-action horizon. Select by full success, then pickup by 300, grasp, contact and finally lower validation L1. The launcher writes `best.pt`, `best.json`, `latest.pt`, `training.pt`, the resolved settings, split, metrics and validation reports to `runs/<task>-chunk-bc-v1-s42/`. The standalone `development.json` starts at 610000. The evaluator excludes demonstration seeds.

### Controlled comparisons

Start with both default runs. Compare the earlier single-command learner on the same curated data, then disable phase balancing on the chunk actor to measure the effect of sampling. The single-command learner uses a different loss and optimizer, so that comparison measures the combined training change. Use the same evaluation seeds and 390-action deadlines.

```sh
for task in lift stack; do
  "$PYTHON_BIN" scripts/train_bc.py --task "$task" --device cuda --seed 42 \
    --output "runs/$task-single-s42" bc.architecture=single \
    bc.batch_size=32 bc.workers=2 bc.evaluation_interval=5 \
    bc.evaluation_episodes=20 bc.evaluation_seed_start=600000 || break
  "$PYTHON_BIN" scripts/evaluate_policy.py --device cuda --checkpoint "runs/$task-single-s42/best.pt" \
    --episodes 100 --seed-start 610000 --output "runs/$task-single-s42/development.json" || break
done
```

For Stack, measure sensitivity to generated tails with the following separate run. This also removes the three controller-assisted validation episodes, so compare on the shared closed-loop seeds.

```sh
"$PYTHON_BIN" scripts/train_bc.py --task stack --device cuda --seed 42 \
  --output runs/stack-operator-s42 bc.include_corrections=false \
  bc.batch_size=32 bc.workers=2 bc.evaluation_interval=5 \
  bc.evaluation_episodes=20 bc.evaluation_seed_start=600000
"$PYTHON_BIN" scripts/evaluate_policy.py --device cuda --checkpoint runs/stack-operator-s42/best.pt \
  --episodes 100 --seed-start 610000 --output runs/stack-operator-s42/development.json
```

For the unrestricted comparison, run `"$PYTHON_BIN" scripts/download_sim_demos.py --task stack_unrestricted` and supply `--task stack --data dataset/lerobot-v3-bc-v1/sim/stack_unrestricted` to `train_bc.py`. Keep evaluation at 390. Never concatenate the variants. If grasping fails, try `bc.pickup_only=true` as a separate Stack diagnostic. Compare `bc.phase_balance=false`, `chunk.previous_command=true` or `chunk.execute=1` one at a time. Repeat promising configurations with independent training seeds before freezing the choice.

## 4. Review the run

```sh
"$PYTHON_BIN" scripts/plot_training.py runs/lift-chunk-bc-v1-s42 runs/stack-chunk-bc-v1-s42 --serve 8765
```

Forward the dashboard with `ssh -N -L 8765:127.0.0.1:8765 user@gpu-server` and open [the local viewer](http://127.0.0.1:8765). Inspect `development.json` separately. Low L1 can reward copying. Prioritize task successes, contact, grasp and pickup by actions 225 and 300. Inspect height versus hold for Lift and supported release, offset and dwell for Stack. Save representative failures with `--record-seed` and `--video-dir`. [Dashboard](progress.md) · [Evaluation](../evaluation/README.md)

After model and hyperparameter decisions, evaluate once on the reserved 100 seeds beginning at 700000. Set `run` to each frozen model directory in turn.

```sh
run=runs/stack-chunk-bc-v1-s42
"$PYTHON_BIN" scripts/evaluate_policy.py --device cuda --checkpoint "$run/best.pt" \
  --episodes 100 --seed-start 700000 --output "$run/test.json"
```

Check `seed_exclusions.verified`, matching settings and seed IDs, and report counts with Wilson 95% intervals. Keep the source bundle alongside the runs if using an unpacked snapshot, where `run.json` can lack a Git revision.

## 5. Train residual PPO on Lift

Place the selected v2 `best.pt` and its matching `dataset.json` in `runs/lift-chunk-bc-v1-s42/`. For the epoch 20 paired evaluation, compare `sha256sum` of the checkpoint with `checkpoint_sha256` in the report. A different manifest can change seed exclusions. Run from the project root with a fresh output directory.

```sh
export PYTHONPATH=src
.venv/bin/python -u scripts/train_ppo.py --task lift --device cuda --seed 42 \
  --bc-checkpoint runs/lift-chunk-bc-v1-s42/best.pt \
  --output runs/lift-chunk-ppo-v1-s42
```

The checkpoint selects [chunk_ppo.yaml](../../configs/chunk_ppo.yaml) automatically. The pilot collects 78 decisions per worker across 16 simulators. Each decision runs up to five commands, so one update covers at most 6,240 controls. Append `ppo.environments=12 ppo.batch_size=117` for a lighter desktop load. For a short check use a separate run directory and append `ppo.updates=2 ppo.critic_warmup_updates=1 ppo.environments=2 ppo.rollout_steps=8 ppo.batch_size=8 ppo.evaluation_episodes=2`. Leave the Lift settings unchanged when comparing policies.

Validation runs the deterministic policy before training and every 20 updates on 64 seeds starting at 600000, excluding demo seeds. It ranks checkpoints by success, one-second hold rate, height crossing by 300, pickup by 300 and grasp. Ties retain the earlier checkpoint. Use `best.pt` for the development comparison. Both `best.pt` and `latest.pt` include the base and residual head. The latter refreshes at validation intervals and the last update. The compact `training.pt` saves the head, critic, optimizer, RNG states and BC fingerprint every update. To resume, repeat the same command and overrides with `--resume` before the overrides. The simulator starts fresh episodes.

### Inspect training episodes

```sh
tail -f runs/lift-chunk-ppo-v1-s42/episodes.jsonl
PYTHONPATH=src .venv/bin/python scripts/plot_training.py runs/lift-chunk-ppo-v1-s42 --serve 8765
```

Each row records the finishing update, worker, seed, steps, termination reason, furthest stage, independent milestone flags and first event times. A pickup requires a continuous half-second grasp at 2 cm clearance. A 5 cm crossing can occur before pickup qualifies. Inspect both flags, peak clearance, longest uninterrupted hold and interruption reasons. The stage priority is success, one-second hold, height crossing, pickup, grasp, contact and no contact. Episodes cut short when the simulator pool closes for validation or the final update have `completed=false` and `reason=interrupted`.

The dashboard and `metrics.jsonl` count completed episodes only. The `stages` counts are exclusive. The `milestones` counts include every stage actually reached. Training samples include exploration. The validation reports use deterministic corrections.

## 6. Train success-only GRPO on Lift

Start with the original v2 chunk BC checkpoint and its demonstration manifest. The [GRPO preset](../../configs/grpo.yaml) uses 16 simulator processes and collects 16 distinct reset seeds per update. Four independent trajectories per seed give 64 episodes per update, or 1,600 episodes over 25 updates.

```sh
export PYTHONPATH=src
.venv/bin/python -u scripts/train_grpo.py --task lift --device cuda --seed 42 \
  --bc-checkpoint runs/lift-chunk-bc-v1-s42/best.pt \
  --output runs/lift-chunk-grpo-v1-s42
```

The default sampler draws random seeds. Validation runs before training, every five updates and at the end. It uses the same 64 deterministic seeds beginning at 600000 as the residual PPO pilot, with the same demonstration exclusions. Checkpoint selection uses the same tie-breaks. Validation milestones have no effect on policy gradients.

The [learner](../../src/so101/trainer/grpo.py) freezes BC and samples one six-axis residual per decision with standard deviation 0.03 in joint slew units. A full success earns 1. Every other outcome earns 0. There is no critic, reward shaping, fall penalty or discount. The learner standardizes rewards within each seed group using the population standard deviation. Each trajectory contributes its mean clipped loss over the decisions actually taken. Only groups with both outcomes supply gradients. When every group ties, the trainer skips Adam entirely and still records the batch. Two full-batch epochs use an actor learning rate of 0.000003 and clip of 0.1. The exact Gaussian KL over the collected batch stops further epochs at 0.01.

`episodes.jsonl` includes all the PPO milestones plus group and member indices within each update, the binary reward, group success count, normalized advantage and curriculum flag. `metrics.jsonl` reports success fraction as reward, counts of mixed and uniform groups, actor steps and the number of decisions used for optimization. Check `mixed_groups` alongside validation success. More sampled episodes alone cannot produce a gradient in a batch of uniform groups.

For a separate curriculum experiment, use a fresh output directory and append the following overrides to the command. These choose four of the 16 groups from completed prior training episodes with at least one second of continuous hold. The other 12 groups remain random.

```sh
grpo.curriculum_groups=4 \
grpo.curriculum_episodes=runs/lift-chunk-ppo-v1-s42/episodes.jsonl
```

Only the reset seeds are reused. The eligible list is saved to `curriculum.json` after excluding demonstration and validation seeds. Supply a training log and keep held-out episodes separate. Compare deterministic validation results across samplers since their training success rates have different denominators and reset distributions.

The compact `training.pt` stores the residual head, optimizer, RNG states and BC fingerprint after every update. Repeat the command with `--resume` before any overrides, preserving the original settings. You can increase `grpo.updates`. The evaluator accepts the standalone `best.pt` and `latest.pt` files. Use a separate port for a live comparison with a running PPO viewer.

```sh
PYTHONPATH=src .venv/bin/python scripts/plot_training.py \
  runs/lift-chunk-ppo-v1-s42 runs/lift-chunk-grpo-v1-s42 --serve 8766
```
