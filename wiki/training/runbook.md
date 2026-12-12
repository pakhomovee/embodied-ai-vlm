# Full simulation training run

The current LeRobot v3 release is ready for the first Lift and Stack baseline. Use the simulated recordings for behavior cloning (BC), initialize PPO from the best BC actor, and compare the two actors in seeded SAPIEN evaluation. Keep the real collections for calibration, an independent real-data baseline, and later transfer experiments. [Dataset layout](../data/README.md#unified-lerobot-v3-release) · [Training design](README.md)

The local release passed the simulation checksums and loader checks. The local simulator preflight also passed. Cloud staging, the dedicated-server CUDA preflight and the full training run are pending.

## 1. Prepare the GPU server

Use the project checkout that contains the LeRobot exporter, trainer, evaluator and current `uv.lock`. Transfer any local work that is still absent from the upstream branch. The datasets and run artifacts are local to each checkout. Run all commands below from the repository root.

The server needs Python 3.12 through `uv`, an NVIDIA driver compatible with the locked CUDA build, and the NVIDIA Vulkan graphics driver for offscreen SAPIEN rendering. Run both the CUDA calculation and the physics tests. They check independent parts of the pipeline. [Pinned dependencies](../../uv.lock) · [NVIDIA CUDA compatibility](https://docs.nvidia.com/deploy/cuda-compatibility/)

```sh
uv sync --locked --extra training
nvidia-smi
uv run --locked --extra training python - <<'PY'
import torch
assert torch.cuda.is_available(), "CUDA unavailable"
print(torch.cuda.get_device_name(0), "CUDA build", torch.version.cuda)
x = torch.rand((64, 64), device="cuda", requires_grad=True)
(x @ x).mean().backward()
torch.cuda.synchronize()
PY
uv run --locked --extra training python -m unittest -v \
  tests.test_simulation tests.test_lift_hold \
  tests.test_stack_env.StackScoringTest.test_physical_pick_transfer_release_and_dwell
```

In a container, expose the NVIDIA graphics capability in addition to CUDA. Check that the renderer is visible to the container if CUDA passes and SAPIEN aborts creating a scene. [NVIDIA Container Toolkit driver capabilities](https://docs.nvidia.com/datacenter/cloud-native/container-toolkit/latest/docker-specialized.html#driver-capabilities)

## 2. Stage and verify the simulation subset

BC reads the simulated Lift and Stack subdirectories. Staging only `sim/` downloads about 208 MiB. Export the Yandex Object Storage keys on the GPU server and run the download in the same terminal.

```sh
export AWS_ACCESS_KEY_ID='your-access-key-id'
export AWS_SECRET_ACCESS_KEY='your-secret-access-key'
uv run --locked --extra training --extra data python scripts/download_sim_demos.py
```

The downloader verifies all 358 simulation files and the release-level `manifest.json`. Rerun it after an interrupted transfer to reuse verified local files. If you have a copy of the export's original `SHA256SUMS`, compare it with the downloaded list using `cmp`. For verification before cloud cleanup, use a fresh directory and verify both domains. [Whole-release verification](../data/README.md#upload-and-validate-the-release)

| Sim collection | Release contents | Eligible for the current BC loader |
|---|---:|---:|
| Lift | 55 episodes | 50, all collected under the original height-only criterion |
| Stack | 57 episodes | 50, after filtering failures, timeouts, aborts and the scripted reference |
| Sort | 1 scripted reference | Sort needs its own dual-arm training path and simulator demonstrations |

BC expects a task directory such as `dataset/lerobot-v3/sim/lift` with `meta/info.json` and `provenance.json`. It filters by outcome and source and groups train/validation by original reset seed. At seed 42, each task has 40 training and 10 validation demos. The explicit `--data` paths below pin the intended release when several copies exist. [LeRobot BC loader](../../src/so101/data/lerobot_demos.py) · [Demo filter and split](../../src/so101/data/demonstrations.py)

### Lift hold coverage

The baseline release has **zero hold-verified simulated demonstrations**. It is suitable for the first reach-and-grasp BC baseline. BC's simulator validation and PPO already use the 5 cm clearance plus three-second hold criterion. Compare the height-crossing rate and the hold-success rate to see whether PPO is learning the missing behavior. If the policy routinely reaches the height threshold and loses the grasp, build a hold-enriched simulation release and compare it as a new BC run. [Lift hold preset](../../configs/lift_hold_env.yaml)

The optional hold-enriched recipe uses the original PNG/JSONL recordings under `dataset/sim/` and the course source under `dataset/reference/`. Run it on a checkout containing those trees with FFmpeg on `PATH`. The replay script keeps only extensions that pass the physical hold check, preserves each parent recording, and adds a new derived episode to the raw tree. Use an unused export directory and the existing simulator dependencies.

```sh
uv run --locked --extra training python scripts/extend_lift_demos.py
uv run --locked --extra lerobot-data python scripts/export_lerobot_dataset.py \
  --output dataset/lerobot-v3-hold-v1
(cd dataset/lerobot-v3-hold-v1 && shasum -a 256 -c SHA256SUMS)
```

For the enriched run, transfer the new simulated collection and set `dataset_root` to that release. Successful hold replays replace their original episode in the BC sample set, with the original reset seed retained. Keep the hold-enriched and baseline runs in separate output directories. [Hold replay script](../../scripts/extend_lift_demos.py)

## 3. Train Lift, then Stack

Once the preflight and checksum check pass, run the following in a persistent server terminal. Use a fresh tag for each run. Keep the BC folder intact because PPO reads the dataset split next to the checkpoint.

```sh
dataset_root=${dataset_root:-dataset/lerobot-v3}

train_task() {
  local task="$1" tag="$2" seed="${3:-42}"
  local bc="runs/$task-bc-$tag" ppo="runs/$task-ppo-$tag"

  uv run --locked --extra training python scripts/train_bc.py \
    --task "$task" --device cuda --seed "$seed" \
    --data "$dataset_root/sim/$task" --output "$bc" &&
  uv run --locked --extra training python scripts/train_ppo.py \
    --task "$task" --device cuda --seed "$seed" \
    --bc-checkpoint "$bc/best.pt" --output "$ppo" &&
  uv run --locked --extra training python scripts/evaluate_policy.py \
    --device cuda --episodes 100 --seed-start 500000 \
    --checkpoint "$bc/best.pt" --output "$bc/test.json" &&
  uv run --locked --extra training python scripts/evaluate_policy.py \
    --device cuda --episodes 100 --seed-start 500000 \
    --checkpoint "$ppo/best.pt" --output "$ppo/test.json"
}

train_task lift v3-s42 && train_task stack v3-s42
```

| Stage | Current defaults per task |
|---|---|
| BC | 20 epochs, batch size 64, four loader workers, 20% of unique demonstration seeds for offline validation, and 12 simulator validation episodes per epoch |
| PPO | 50 updates, two environments, 128 control steps per environment per update (12,800 transitions total), and 12 validation episodes every five updates and after the last update |
| Final evaluation | 100 held-out simulator episodes per checkpoint, with the same seeds and scoring settings for BC and PPO |

These are the initial experiment budgets. Use the validation success curve and the measured PPO collection throughput to decide whether to run longer. Hydra overrides go after the command flags. If PyTorch worker shared-memory allocation fails, try `bc.workers=0`. If learner memory is tight, try a smaller `bc.batch_size` or `ppo.batch_size`. Keep BC, PPO and final evaluation on the same environment settings when making a comparison. [Training configuration](../../configs/training.yaml) · [Success predicates](README.md#6-fine-tune-with-ppo-and-score-the-physical-outcome)

BC chooses `best.pt` by simulator success, using validation negative log-likelihood to break ties. PPO keeps the first checkpoint at its best validation success. `latest.pt` is the latest actor. Keep `dataset.json`, `run.json`, `metrics.jsonl`, the validation reports, `training.pt` and `test.json` for the experiment record. The current CLI starts each attempt in a new run directory. [BC checkpoint selection](../../src/so101/trainer/bc.py) · [PPO checkpoint selection](../../src/so101/trainer/ppo.py)

## 4. Review the run

Use the dashboard on the server or copy the run JSON files to your workstation. It reads metrics and evaluation files without checkpoints or simulator dependencies.

```sh
PYTHONPATH=src python3 scripts/plot_training.py \
  runs/lift-bc-v3-s42 runs/lift-ppo-v3-s42 \
  runs/stack-bc-v3-s42 runs/stack-ppo-v3-s42 --serve 8765
```

If the dashboard is running on the GPU server, forward its loopback port from your workstation with `ssh -N -L 8765:127.0.0.1:8765 user@gpu-server`, then open `http://127.0.0.1:8765` locally.

For Lift, read the full hold success, 5 cm crossing rate and longest hold together. For Stack, inspect release failures, offset and settled dwell. Both final test reports include the seed-level outcomes and confidence intervals. Use `--record-dir` and `--record-seed` with `evaluate_policy.py` to save a replayable example. Real-robot adaptation and gripper calibration are separate from this simulation run. [Dashboard guide](progress.md) · [Console packaging](README.md#run-the-pipeline)
