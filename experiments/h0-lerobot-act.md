# H0 · Official LeRobot ACT on Lift and Stack

**14 December 2026 · Branch `codex/H0` · Base `261f079` · GPU results pending**

Does a conventional ACT training recipe improve autonomous acquisition and completion with the demonstrations we already have? H0 trains one network per task, first Lift and then timed Stack. It keeps the A-series simulation data, console adapter and evaluation protocol. Architecture, optimizer budget, sampling, image resolution and execution horizon change together. This comparison measures the combined recipe. It cannot attribute a gain to any one change.

## Run on a single GPU VM

From the existing clean checkout, after other training in that checkout has finished, use this command inside a persistent terminal such as tmux.

```bash
cd /workspace/embodied-ai-vlm && git fetch origin && git switch codex/H0 && git merge --ff-only origin/codex/H0 && bash scripts/run_h0_vm.sh --task both
```

The [launcher](../scripts/run_h0_vm.sh) uses `uv sync --locked` in [scripts/h0](../scripts/h0/pyproject.toml). It creates a separate Python 3.12 environment under `scripts/h0/.venv` and leaves the original training environment alone. The lock pins LeRobot 0.6.1, PyTorch 2.9.1, torchvision 0.24.1, DuckDB 1.5.3 and SAPIEN 3.0.3. On Linux x86-64 the PyTorch wheels bring CUDA 12.8 libraries. Install a compatible NVIDIA driver with Vulkan support and expose both compute and graphics to the VM. The first run needs access to the locked packages and the ImageNet ResNet-18 weights unless cached. No Hugging Face login or model upload is required.

The launcher sets `--default-index https://pypi.org/simple` for H0's sync only. This matches the registry recorded in `scripts/h0/uv.lock` even on VMs configured with a different default mirror. If an earlier launcher stopped at “the index for locked package … is no longer configured”, update the branch and rerun the command above. Keep the committed lockfile. Uncached packages require access to PyPI and `files.pythonhosted.org`.

The [runner](../scripts/run_h0.py) checks CUDA forward and backward execution, locks the study directory and verifies the pinned release. It calls the existing S3 downloader only when verification fails. Default `BC_DATA` is `dataset/lerobot-v3-bc-v1`, the folder containing `SHA256SUMS`. For an uncached release, configure the VM's Yandex S3 credentials with the existing AWS profile or environment variables. A locally verified release works without S3 credentials. H0 uses neither the original Stack archive nor a separate real collection.

### Memory and disk budget

H0 stores decoded images in **host RAM**. The training and validation splits each use a contiguous CPU tensor of unsigned bytes. Every frame pair uses 2 × 3 × 480 × 640 bytes. Only sampled batches move to the GPU. The cache is released when fitting a task finishes, before the next task loads. The full run keeps both cameras at 640 × 480 and uses the same sampling, normalization, optimizer and evaluation settings as before.

| Task | RGB pairs across both splits | Cache in RAM | Available RAM required, including 4 GiB headroom |
|---|---:|---:|---:|
| Lift | 12,046 | 20.7 GiB | 24.7 GiB |
| Timed Stack | 14,188 | 24.4 GiB | 28.4 GiB |

Before fitting, the trainer logs the cache estimate and free disk space. On Linux it checks available memory and any detected container limit. The margin covers temporary episode decoding and training overhead. A VM with 90 GB of RAM has ample capacity if the container can access it. The cache uses no RGB scratch files or shared-memory mount.

Allow **6 GiB free on the study volume for both tasks after installing dependencies and staging the data**. The trainer checks for 3 GiB free before each task for the six exported checkpoints, atomic resume writes and reports. The uv cache, Python environment, compressed recordings and pretrained backbone need separate space. Keep earlier results in place. The new default study directory avoids revision conflicts with `runs/bc-h0-v1`.

### Monitor, interrupt and resume

- The default output is `runs/bc-h0-v2/`. The launcher appends to `vm.log` and prints throughput every 100 optimizer steps. Actual CUDA throughput and wall time remain unmeasured.
- The dashboard uses **blocks of 1,000 optimizer updates**. The first snapshot appears after the first block and its evaluation. For a live view run `python3 scripts/plot_training.py runs/bc-h0-v2 --serve 8080` in a second shell and forward port 8080 through SSH. A static `dashboard.html` refreshes on disk at block boundaries. `results.zip` contains an offline dashboard, CSV tables and JSON, updated after each task's development evaluation. Model weights stay on the VM.
- Repeat the launch command at the same revision to resume. Each complete block atomically saves weights, optimizer, sampler, CPU and CUDA random states, selection history and metrics to `resume.pt`. An interrupted block reruns. Completed development reports are reused after checking seeds, config and weight hash. Each resumed training process decodes RGB again. A changed revision, runtime, split or recipe needs a fresh output directory via `H0_STUDY`.
- `--task lift` and `--task stack` restrict the run. `--dry-run` previews paths. `--smoke --device cpu` runs the small integration check in `runs/bc-h0-smoke-v2/` by default. Keep smoke and full runs separate.

## Data contract

The [reader](../src/so101/data/h0.py) loads pre-action camera frames and measured joints from [the same curated simulation release](demonstrations.md) as A0–A2. It verifies the recorded issued commands against the deployment limiter. The pinned `SHA256SUMS` digest is `56911377bd4180a8c50209b58ae1552b4d7ee487928ad6be7c03696e35c0e043`. Parent assignment uses seed 42 before removing rejected parents. The manifest includes those parents with zero used steps. Training seed is 42.

| Collection | Train episodes | Train frames | Held-out episodes | Held-out frames |
|---|---:|---:|---:|---:|
| Lift | 31 | 9,367 | 9 | 2,679 |
| Timed Stack | 40 | 11,507 | 10 | 2,681 |

This is an operator-derived simulation baseline with existing curation. **No original Lift operator recording contains the three-second hold.** Fourteen training trajectories include a verified simulator continuation of the last target, and 17 end at height. Nine reach height after the 300-command deadline. Timed Stack includes 32 operator-derived training episodes and eight with simulator-assisted continuations. Keep retries, recovery motion and partial episodes. H0 adds no real recordings, unrestricted Stack parents, extra clips, synthetic demonstrations, DAgger samples, phase weights or auxiliary labels.

Each optimizer draw samples a training frame uniformly with replacement. It supplies current front and wrist RGB and the measured right arm at that frame. The first action target is the issued action at the same frame. Later offsets extend only to the end of that episode. The final target repeats in padding, and `action_is_pad=True` excludes padded offsets from the posterior and L1. The held-out split contributes no normalization data.

## Architecture and loss

H0 imports the [official ACT source](https://github.com/huggingface/lerobot/tree/v0.6.1/src/lerobot/policies/act) from the [published LeRobot 0.6.1 package](https://pypi.org/project/lerobot/0.6.1/). LeRobot provides `ACTConfig`, `ACTPolicy.forward`, `predict_action_chunk`, the ACT pre/postprocessors, AdamW preset and pretrained bundle format. The [project training loop](../src/so101/trainer/h0.py) supplies release-aware batching, resumable updates, offline diagnostics and closed-loop selection. The [console adapter](../src/so101/policy/lerobot_act.py) uses the existing queue and command limiter. The reduced B0/B1 models remain separate.

```text
Current 640 × 480 front and wrist RGB → shared ImageNet ResNet-18 → spatial features
Current measured arm and gripper → standardized 6-vector → state token
Training only, state and masked future actions → posterior encoder → sampled latent
Evaluation, zero latent ────────────────────────────────────────────────┘
Visual, state and latent tokens → ACT encoder → 100 parallel queries → 100 × 6 targets
Inverse standardization → absolute target queue → joint and slew limits → 30 Hz console
```

| Setting | H0 |
|---|---|
| Upstream policy | 51,597,190 parameters, hidden width 512, eight heads, feedforward width 3,200 |
| Transformer | Four fusion layers, one decoder layer, four posterior layers, dropout 0.1 |
| Normalization | RGB scaled to [0, 1] with ImageNet statistics. Per-joint train-only mean and population standard deviation for measurements and issued commands |
| Objective | Upstream masked standardized L1 over valid scalar actions plus 10 times the batch-mean KL to a unit Gaussian, summed over 32 latent dimensions |
| Optimization | 100,000 updates per task, batch 8, AdamW, constant 1e-5 for both parameter groups, weight decay 1e-4, gradient norm limit 10, FP32 |
| Execution | Predict 100 absolute targets and execute all 100 at 30 Hz, with no ensembling. Reset clears the queue. The prompt checks task identity. Previous commands are used only by the limiter |

The budget and execution horizon follow the ACT recipe in [Cowling, Table 2](https://arxiv.org/html/2610.37170v1). That study used a physical ball-to-basket task, different demonstrations, a 30-second limit and a different LeRobot revision. Its reported success rates are not H0 targets. At 30 Hz our default queue spans 3.33 seconds. This is a material change from A1's five-action queue. If grip or placement suffers, test shorter execution with the same weights and separate reports.

## Evaluation and outputs

At 1k, 10k, 25k, 50k, 75k and 100k updates, evaluate the zero-latent model on every held-out start. Measure standardized L1 and physical errors before and after the sequential limiter at horizons 1, 5, 15, 30 and 100. Report phase and provenance groups, previous-command and measurement baselines, clipping and direction. The ACT L1 units and horizon differ from A0–A2. Compare physical errors at shared horizons and autonomous rates.

The trainer exports a standard LeRobot directory at each selection point and reloads it before simulation. Each task runs six checks of 20 selection scenes beginning at 600000, then 100 development scenes beginning at 610000 for the selected checkpoint. The two tasks total 440 autonomous rollouts. All parent seeds are excluded. Confirmation and test stay reserved.

| Selection file | Priority, highest first |
|---|---|
| `best.json` and `best_study.json` | Lift height by 300, timely pickup, full hold. Stack full success, timely pickup, supported release |
| `best_pickup.json` | Pickup by 300, pickup by 225, grasp, full success |
| `best_task.json` | Full success, timely pickup, then Lift height and hold duration or Stack supported release and stable duration |

Lower held-out issued MAE breaks remaining ties. The study choice alone goes to development. The [scorers](../src/so101/evaluation/rollouts.py) retain stable pickup at 2 cm for 0.5 seconds, Lift height at 5 cm by step 300, the additional uninterrupted three-second hold by 390 and the supported, released Stack within 5 mm for 0.5 seconds by 390.

Under `lift-H0-s42/` and `stack-H0-s42/`, inspect `run.json`, `dataset.json`, `metrics.jsonl`, `offline-*.json`, `validation-*.json` and `development.json`. The legacy `epoch` field denotes a reporting block. `optimizer_steps` is cumulative. Each selection JSON points to a `checkpoint-XXXXXX/` directory containing `config.json`, `model.safetensors`, both processors with statistics and `so101.json` with task and bounds. Copy the whole directory together with the adjacent `dataset.json` for seed exclusions.

An optional execution diagnostic on the selection set uses the same saved bundle. Run from the checkout after training.

```bash
run=runs/bc-h0-v2/lift-H0-s42
bundle=$(python3 -c 'import json,sys; print(json.load(open(sys.argv[1]))["checkpoint"])' "$run/best.json")
PYTHONPATH="$PWD/src" scripts/h0/.venv/bin/python scripts/evaluate_policy.py \
  --checkpoint "$run/$bundle" --device cuda --execute 5 --seed-start 600000 --episodes 20 \
  --output "$run/execution-5.json"
```

## Local verification and pending results

On Apple M4 with CPU policy inference and MoltenVK, both tasks passed a full 640 × 480 forward, backward and optimizer update at batch size two, plus export and reload. The launcher integration test decoded the complete splits, ran two updates at 64 × 48 with the full ACT network per task, sampled held-out frames every 50 commands and ran three-step selection and development checks. Both exported policies also ran for 102 steps each through the standalone evaluator. Those short checks verify software only. GPU training, autonomous development rates and physical follower performance remain unmeasured.

The host RAM check compared every cached byte against a fresh decode of one full-resolution training episode per task (387 Lift pairs and 384 Stack pairs). Both tasks completed one CPU optimizer update at batch size two and released the cache. A separate two-task smoke run verified the complete splits at 64 × 48, export and restart. Completed tasks skipped decoding on restart.

Run the H0 tests with `PYTHONPATH=src scripts/h0/.venv/bin/python -m unittest discover -s tests -p test_h0.py -v`. They exercise RAM and disk checks, full-resolution caching, boundary masks, training statistics, upstream loss, console reset, saved processors, checkpoint selection and interrupted training. Record full GPU results separately with the commit, config hash, selected update, weight hash, per-stage rates, confidence intervals, elapsed time and the exported reports.
