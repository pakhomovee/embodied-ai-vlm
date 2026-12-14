# Train Lift and Stack on the GPU VM

Use one CUDA VM for all reported comparisons. Keep the existing checkout, v1/v2 runs and S3 release. [Design and experiment matrix](bc-study.md) · [Results and limitations](bc-results.md) · [Launcher](../../scripts/run_bc_study.py)

## H0 on a VM with limited disk

The [official LeRobot ACT study](../../experiments/h0-lerobot-act.md) trains Lift and timed Stack sequentially. For the course tasks use `codex/H0` at revision `0c39cc1` or later. The [cap experiment](../simulation/tasks/cap-lift.md) has its own branch and study.

### Recover from the 23.7 GiB RGB scratch error

The original H0 trainer placed its decoded camera frames on disk. A failure at the `RGB scratch and checkpoints` check occurs before this launch decodes the cache or makes an optimizer update. A successful `Verified 283 files` means the curated demonstration files passed verification. Keep those files, the H0 environment and any `runs/bc-h0-v1` output. Changing the output folder alone leaves the old disk check in place.

In the existing AutoDL checkout, update the branch and explicitly select the v2 directory. The ancestry check prevents launching an older revision. The explicit study setting overrides a stale `H0_STUDY` in the shell.

```bash
cd /root/autodl-tmp/embodied-ai-vlm && \
  git fetch origin codex/H0 && \
  git switch codex/H0 && \
  git merge --ff-only FETCH_HEAD && \
  git merge-base --is-ancestor 0c39cc1 HEAD && \
  H0_STUDY=runs/bc-h0-v2 bash scripts/run_h0_vm.sh --task both
```

Look for `output runs/bc-h0-v2` and a line reporting `RGB pairs at 640x480`, `host RAM` and `disk free` in `runs/bc-h0-v2/vm.log`. The [trainer](../../src/so101/trainer/h0.py) checks available host memory, including detected container limits. The [frame cache](../../src/so101/data/h0.py) keeps both camera views at original resolution as CPU bytes. Only batches move to the GPU.

| Task | RGB pairs | Previous disk requirement | RAM for frames | Available RAM required with headroom |
|---|---:|---:|---:|---:|
| Lift | 12,046 | 23.7 GiB | 20.7 GiB | 24.7 GiB |
| Timed Stack | 14,188 | 27.4 GiB | 24.4 GiB | 28.4 GiB |

The two caches are used one at a time. Budget **6 GiB free disk for both tasks** once the environment, weights and dataset are installed. The trainer checks for 3 GiB free before each task. A VM with 90 GB of available host RAM and 20 GB free disk passes these checks. GPU memory use is separate.

The SAPIEN `glvnd ICD` warning can appear before the disk error. In this traceback the two-camera reset completed and execution reached `fit`. Investigate the graphics environment separately if the renderer fails or camera images are missing.

To resume a v2 run, stay on the same revision and repeat only the last line of the command from the repository root. The study fingerprint includes the Git revision. To view progress after the first evaluation, run `python3 scripts/plot_training.py runs/bc-h0-v2 --serve 8080` in another shell and forward port 8080.

## Stable placements and shared pickup

Run [D5–D7](../../experiments/stack-segmentation.md) after the active job finishes. The checkout must stay at the same commit throughout a study. In the existing CUDA VM terminal on `main`, run

```bash
cd /root/autodl-tmp/embodied-ai-vlm && git pull --ff-only origin main && bash scripts/run_segment_bc_vm.sh
```

The [script](../../scripts/run_segment_bc_vm.sh) uses the existing training environment, S3 configuration, CUDA, NVIDIA Vulkan, FFmpeg and pretrained ResNet-18 weights. It verifies the curated Lift and timed Stack release plus the [original Stack archive](../data/README.md#stack-segments). It downloads missing collections through the project downloader. The original Stack archive adds about 144 MiB and the local reconstruction used about 237 MiB for supplementary clips. Allow additional space for the four training directories and shared optimizer state. No uploads are needed.

1. Run regression tests and one-demo fits on both tasks. Reconstruct the extra Stack clips with the actual VM simulator. Inspect `segments/extras.json` for admissions, rejected starts and checksums. The local six-clip result can differ across hosts.
2. Train and evaluate Stack D5, then Stack D6. Each uses 20 epochs, five selection evaluations of 20 episodes and one development evaluation of 100 episodes.
3. Run shared acquisition pretraining once. The prefix lengths and loss history are in `shared/acquisition.json`. Both D7 runs initialize from `shared/acquisition.pt`. The two independent training runs are Stack then Lift, each with the same evaluation schedule as D5.
4. Inspect `stack-segments-comparison.json` for D6 and D7 versus D5 and `stack-acquisition-comparison.json` for D7 versus D6. The export includes strict success and **Stable ≤10 mm** separately. D1 controls from the previous study remain available for paired comparisons. No confirmation or test seeds are touched.

### Time and monitoring

**Budget about 9 hours on one VM, with a planning range of 7–12 hours.** This estimate assumes the current training environment and a warm model cache. The earlier Lift M0 progress snapshots put eight epochs at roughly 26–28 minutes including one selection check. Stack has more updates per epoch, and this study skips real-data validation. Throughput on this exact configuration is still unmeasured.

| Work | Estimated time |
|---|---:|
| Verify or download data, tests, fits, reconstruct clips, shared pretraining and export | 15–40 min |
| Four 20-epoch jobs including offline diagnostics and 400 selection episodes | 5–7 h |
| 400 additional development episodes assuming 14–35 seconds each | 1.6–3.9 h |

After an uninterrupted D5 the launcher projects remaining time from its logged durations, using roughly 2.9 times D5 training time plus three development blocks. This allows for the smaller Lift dataset and the extra shared updates. Every completed job saves `elapsed_seconds` for the latest attempt in its `*.job.json`. Rendering speed, downloads and replay variation can move the total outside this range.

The default study root is `runs/bc-segments-v1/`. It is independent of `STUDY` and `DEMO_STUDY`. Override it with `SEGMENT_STUDY`. Set `PYTHON_BIN`, `BC_DATA` or `STACK_ARCHIVE` for a different interpreter or release roots.

- Preview the scheduled commands with `bash scripts/run_segment_bc_vm.sh --dry-run`.
- Follow `tail -f runs/bc-segments-v1/vm.log`. For the live view use `python3 scripts/plot_training.py runs/bc-segments-v1 --serve 8767` and forward port 8767.
- Resume with `bash scripts/run_segment_bc_vm.sh` at the same revision. Completed jobs are skipped. Interrupted training continues at the last saved epoch. A changed job fingerprint requires a separate study root.
- The launcher creates `dashboard.html` and `results.zip` at completion. Run `bash scripts/run_segment_bc_vm.sh --export-only` for an interim snapshot.

If D1 has finished in the default D0–D4 directory, compare strict outcomes with the same development seeds using

```bash
PYTHONPATH=src .venv/bin/python scripts/compare_bc.py runs/bc-demos-v2/stack-D1-s42/development.json runs/bc-segments-v1/stack-D5-s42/development.json
PYTHONPATH=src .venv/bin/python scripts/compare_bc.py runs/bc-demos-v2/lift-D1-s42/development.json runs/bc-segments-v1/lift-D7-s42/development.json
```

## Demonstration recovery study

After the mixed launcher finishes, update the existing VM checkout and start [D0–D4](../../experiments/demonstration-recovery.md) in a separate study directory. From the project root on `main`, run

```bash
git pull --ff-only origin main && bash scripts/run_mixed_bc_vm.sh --demo-study
```

The same CUDA environment and pinned simulation release are sufficient. The launcher verifies the files or stages them from S3, runs the test suite and one-demo fits, then trains and evaluates D0 through D4 on Lift and Stack sequentially. The default destination is `runs/bc-demos-v2/` for the [updated Stack placement labels](../../experiments/demonstration-recovery.md#stack-placement-corrections). Keep any v1 run on its original revision and in its own directory. The demo study ignores the mixed launcher's `STUDY` variable. Set `DEMO_STUDY` for another destination. `PYTHON_BIN` and `BC_DATA` work as in the mixed study.

- Preview the ten jobs with `bash scripts/run_mixed_bc_vm.sh --demo-study --dry-run`.
- Resume at the original Git revision with `bash scripts/run_mixed_bc_vm.sh --demo-study`. Completed jobs are skipped. The saved sampler state and epoch determine the curriculum stage.
- For the [live dashboard](progress.md#live-monitoring), run `python3 scripts/plot_training.py runs/bc-demos-v2 --serve 8766` in another terminal and forward port 8766. The log is `runs/bc-demos-v2/vm.log`.
- The launcher writes `dashboard.html`, `results.zip` and a paired comparison against D0 for each task. Use `bash scripts/run_mixed_bc_vm.sh --demo-study --export-only` for an interim snapshot.

The first ten D4 epochs use clean starts. From epoch 11, check the clean and recovery counts in Training. D2 reports both ordinary and weighted L1. The ZIP includes the additional offline groups in `offline.csv`. The simulation-only comparison leaves the confirmation and test sets untouched.

Expect 15/31 clean Lift and 11/40 clean Stack training episodes in the logs. D0–D2 use the entire training split. For Stack, check **Off-center placements** under Results and `attempt/realignment` in the offline export. A dash for completion after a miss means no qualifying off-center trials were observed.

## Mixed data and measured pose study

On the CUDA VM, use a checkout containing the [mixed study launcher](../../scripts/run_mixed_bc_vm.sh) with Python 3.12, the training extra, CUDA, NVIDIA Vulkan, FFmpeg with AV1 decoding and ImageNet ResNet-18 weights. The first run verifies both pinned releases and downloads missing files from S3. Install the data extra for boto3 or have `uv` available. A fully staged VM can run offline. Budget about 5.6 GB for the shared resized real video cache in addition to the datasets, checkpoints, optimizer states and reports.

```bash
bash scripts/run_mixed_bc_vm.sh
```

1. Run regression tests and fit one demonstration per task using the measured-pose head. Keep simulation parent assignments at seed 42. The [real split and masks](../../experiments/mixed-bc-plan.md#mask-the-repaired-real-data) are identical across variants.
2. Train M0, M1 and M2 for both tasks at 0%, 25% and 50% real starts. M0 reads real data for separate validation and unaugmented diagnostics only. Each run uses 20 epochs, batch size 32, two workers, and the M0 optimizer schedule. The launcher disables early stopping to match budgets. It evaluates 20 selection resets at epochs 1, 5, 10, 15 and 20. M0 includes separate expert handoffs.
3. Evaluate `best.pt` on 100 development seeds per run. For Lift, rank by height, pickup and hold. For Stack, rank by completion, pickup and supported release. Break epoch ties using lower simulation validation command error. At the mix decision, prefer less real data on a tie. The launcher saves the outcome and hashes in `{task}-selection.json`.
4. Train R0 and R1 at the selected fraction for each task. Both have linear arm outputs and an absolute tanh gripper. R1 adds the pre-action measured arm pose to all 30 predictions before limiting. Review the paired R1 versus R0 differences and both comparisons against the selected M control. The launcher never runs confirmation or test.

The default location is `runs/bc-mixed-v1/`. The subdirectories identify task, variant, selected mix for R0/R1 and seed. Each includes `run.json`, `dataset.json`, `real-timing.json`, `metrics.jsonl`, selection reports, `best.pt`, separate `best_task.pt` and `best_pickup.pt`, and `development.json`. Real starts use a uniformly sampled replacement quota with fractional carry across short batches. The split manifest includes edit indices and per-episode valid length histograms. `real-timing.json` is a training-only lag diagnostic. The [dashboard](progress.md) and `results.zip` separate simulation and real validation, with sample counts and optimizer steps in the CSV export.

Re-run the same command at the same revision to resume. Set `STUDY` for a new independent run, `PYTHON_BIN` for another interpreter, or `BC_DATA` and `REAL_BC_DATA` for the two release roots. Monitor `tail -f runs/bc-mixed-v1/vm.log`.

For the [live dashboard](progress.md#live-monitoring), run `python3 scripts/plot_training.py runs/bc-mixed-v1 --serve 8765` in a second terminal and forward port 8765. Use your study directory if you changed the default.

| Optional flag | Effect |
|---|---|
| `--dry-run` | Preview the ten jobs. The selected mix remains a placeholder until development finishes. |
| `--task lift` or `--task stack` | Restrict the study to one task. |
| `--mix-only` | Stop after M0–M2 and the development choice. Run again without the flag to continue. |
| `--repeats` | Reuse seed 42, repeat R0/R1 at seeds 43 and 44, and repeat M0 versus the selected mix when it differs from M0. |
| `--export-only` | Refresh the dashboard and ZIP from available results without training. |

For standalone training, pass the simulation collection to `scripts/train_bc.py --data`, the matching `real/<task>` directory to `--real-data`, a fraction to `--real-fraction`, and the shared frame directory to `--frame-cache`. Use `chunk.action_representation=linear_absolute` for R0 or `chunk.action_representation=measured_relative` for R1. The original CLI without a real directory keeps its previous selection rules. The standalone `scripts/diagnose_bc.py` accepts a relocated real **release root** via `--real-data` and the same cache via `--frame-cache`.

## One command for reproducibility and A1/A2

From the existing VM checkout on `main`, preferably inside tmux, run the [VM script](../../scripts/run_bc_vm.sh). It covers both tasks through development evaluation. The remaining sections explain individual stages and optional follow-ups.

```bash
git pull --ff-only origin main && bash scripts/run_bc_vm.sh
```

The script uses `.venv/bin/python` and expects `best.pt` and `dataset.json` in both `runs/lift-chunk-bc-v1-s42/` and `runs/stack-chunk-bc-v1-s42/`. To use different locations set `PYTHON_BIN` to the training interpreter, `BC_BASELINES` to the directory containing both original run folders, or `BC_DATA` to the pinned release root. Keep the original `development.json` files for historical comparisons. The script reuses a verified local release and fetches missing data using the existing S3 configuration. Set `AWS_PROFILE` if needed.

1. Check CUDA, verify the release, run regression tests and overfit one demonstration per task.
2. For each v2 baseline, run offline probes, record the 12 Lift or 13 Stack episodes and replay those inputs on CPU and CUDA. The CUDA pass also replays recorded physical commands. Compare execution 5, 3, 1 and ensembling on the 20 selection episodes.
3. Train Lift A1, Lift A2, Stack A1 and Stack A2 with seed 42, five-action execution and up to 20 epochs. Evaluate both checkpoint roles on 100 development seeds each. Save paired comparisons and a dashboard. Confirmation and test stay reserved.

The script stops on failed commands. Numerical and outcome differences are recorded in each baseline's `reproducibility.json` and printed without interrupting training. These comparisons use traces recorded on the VM. For a cross-machine comparison, replay the same recordings on the second host as described below.

Use `bash scripts/run_bc_vm.sh --dry-run` to preview the study. Monitor `tail -f runs/bc-v3/vm.log`. After interruption run `bash scripts/run_bc_vm.sh` again at the same revision. Environment checks and tests repeat, finished study jobs are reused, and training resumes at the last committed epoch. Open `runs/bc-v3/dashboard.html` after completion. For a separate run set `STUDY` to a new directory.

Share **`runs/bc-v3/results.zip`** for the [offline dashboard, CSV tables and JSON](progress.md). The launcher builds it automatically. Run `bash scripts/run_bc_vm.sh --export-only` to refresh it at any point without launching training or evaluation.

## 1. Prepare the GPU server

From the existing GitHub checkout on the branch containing this change, fast-forward a clean tree and keep the working Python 3.12 CUDA environment. Run in one shell, including inside tmux. A fresh install can use `uv sync --locked --extra training --extra data` with a compatible driver. SAPIEN requires NVIDIA Vulkan support. Torchvision needs cached ImageNet ResNet-18 weights or access to download them.

```sh
git status --short
git pull --ff-only
git rev-parse HEAD
export PYTHONPATH="$PWD/src"
export PYTHON_BIN="$PWD/.venv/bin/python"
export STUDY=runs/bc-v3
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
"$PYTHON_BIN" -m unittest discover -s tests -v
```

Keep the commit and dependencies fixed throughout a study. The runtime manifest records Torch, Torchvision, SAPIEN, CUDA, driver, renderer, GPU identity and precision. Preserve `run.json`, `dataset.json` and job records alongside weights. Keep runs from other machines separate.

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

The original operator recordings end at height. The [replay builder](../../scripts/build_bc_release.py) continued the last target in simulation, producing 22 verified three-second holds. The remaining 18 retained examples end at the first qualifying 5 cm crossing. Ten of the 40 retained examples cross after action 300. Only 14 training examples cover holding, so check the closed-loop hold rate and duration alongside height success. See the [coverage by split](../../experiments/demonstrations.md#lift).


## 3. Train Lift then Stack

The examples use the pinned release at `dataset/lerobot-v3-bc-v1`. Pass `--data` to the launcher for a different root holding that release. A study without `--study` gets a UTC timestamp. Use a fixed study path and identical arguments to resume. `--dry-run` prints the exact jobs without opening a GPU or creating output.

### Check the baseline

Keep `runs/lift-chunk-bc-v1-s42/best.pt` and `runs/stack-chunk-bc-v1-s42/best.pt` with their original `dataset.json` files on the VM. For a different location use `--task lift --checkpoint PATH`, then repeat for Stack. The downloader supplies demonstrations only.

```sh
"$PYTHON_BIN" scripts/run_bc_study.py preflight --study "$STUDY"
"$PYTHON_BIN" scripts/run_bc_study.py diagnose --study "$STUDY"
"$PYTHON_BIN" scripts/run_bc_study.py replay --study "$STUDY"
"$PYTHON_BIN" scripts/run_bc_study.py execution --study "$STUDY"
```

Preflight requires a 70% loss reduction over 150 updates on 16 windows from one complete training demo per task. The study also runs this check before training and reuses a completed check. Diagnose writes offline probes and lossless policy traces for Lift 610005/610080 and Stack 610046/610055/610061 plus ten common development seeds. Allow several GB of storage. Execution compares queues of 5, 3 and 1 and temporal ensembling on the same 20 selection resets.

Use the same trace files on each host. Copy the complete recording directories with their metadata when comparing hosts. Replay each trace on CPU and CUDA. The second pass below additionally executes the saved physical commands and compares rendered frames, joints, object trajectories and events. Repeat with `task=stack`. Inspect the first divergent tick and maximum errors before attributing differences to training.

```sh
task=lift
base="$STUDY/$task-$task-chunk-bc-v1-s42-best-base"
ckpt="runs/$task-chunk-bc-v1-s42/best.pt"
"$PYTHON_BIN" scripts/replay_bc_trace.py --checkpoint "$ckpt" --device cpu \
  --output "$base/other-host-cpu.json" "$base"/traces/"$task"-*
"$PYTHON_BIN" scripts/replay_bc_trace.py --checkpoint "$ckpt" --device cuda --physics \
  --output "$base/other-host-cuda-physics.json" "$base"/traces/"$task"-*
"$PYTHON_BIN" scripts/compare_bc.py "$base"/execution-{5,3,1,ensemble}.json
```

### Compare action representations

```sh
"$PYTHON_BIN" scripts/run_bc_study.py actions --study "$STUDY" --dry-run
"$PYTHON_BIN" scripts/run_bc_study.py actions --study "$STUDY"
```

This runs Lift A1, Lift A2, Stack A1 and Stack A2 sequentially. Both use full command history. A1 is absolute, A2 is relative. Seed 42, batch size 32, two workers, 20 epochs, split seed 42, horizon 30 and execution 5 are fixed. The trainer checks epochs 1, 5, 10, 15 and 20 on selection seeds, with the [epoch-15 stopping rule](bc-study.md#data-and-optimization).

The launcher records commands, configuration hashes and status in `*.job.json`. A retry skips completed jobs, reruns interrupted evaluation jobs and restores `training.pt` for training. Resume uses completed epoch boundaries and restores the optimizer, training heads, random generators and checkpoint rankings. Changing the code, settings, runtime or dataset requires a new study or tag. Keep the same path for retries. Each run has `latest.pt`, `best_pickup.pt` and `best_task.pt`. `best.pt` follows task selection in this study. `training.pt` is private trainer state. Only deploy actor files.

```sh
for task in lift stack; do
  for variant in A1 A2; do
    run="$STUDY/$task-$variant-5-s42-base"
    "$PYTHON_BIN" scripts/run_bc_study.py development --study "$STUDY" \
      --task "$task" --checkpoint "$run/best_pickup.pt" || exit 1
    "$PYTHON_BIN" scripts/run_bc_study.py development --study "$STUDY" \
      --task "$task" --checkpoint "$run/best_task.pt" || exit 1
  done
  "$PYTHON_BIN" scripts/compare_bc.py "runs/$task-chunk-bc-v1-s42/development.json" \
    "$STUDY/$task-A1-5-s42-base/development-pickup.json" "$STUDY/$task-A2-5-s42-base/development-pickup.json"
done
```

The pickup report is `development-pickup.json`. The task report is `development.json`. Compare matching roles and seeds. Historical A0 has a single selected actor. To control for the revised selection procedure, train a fresh A0 with `train --variants A0`. For an execution override on any checkpoint use e.g. `scripts/evaluate_policy.py --checkpoint PATH --device cuda --execute 3 --seed-start 600000 --episodes 20 --output PATH.json`. Substitute `--temporal-ensemble --ensemble-coefficient 0.01` to ensemble.

### ACT and follow-ups

Choose the validated mode per task. The example uses five-step execution. Substitute `1`, `3` or `ensemble` if supported by the baseline evidence. Repeat the development and execution comparisons on B0 and B1.

```sh
"$PYTHON_BIN" scripts/run_bc_study.py act --study "$STUDY" --mode 5
task=stack
run="$STUDY/$task-B1-5-s42-base"
for stage in execution development handoff; do
  "$PYTHON_BIN" scripts/run_bc_study.py "$stage" --study "$STUDY" \
    --task "$task" --checkpoint "$run/best_task.pt" || exit 1
done
```

Run only the [diagnostic follow-ups](bc-study.md#experiment-order) supported by the observed failure. Available variants include A0–A3, hybrid, B0 and B1. Use `--change keyframe`, `noise`, `regularized`, `resolution`, `kl1` for B1 or `operator` for timed Stack. The operator comparison also removes assisted validation examples. Use the same development seeds. For matched auxiliary supervision run two jobs.

```sh
for change in zero-aux aux; do
  "$PYTHON_BIN" scripts/run_bc_study.py train --study "$STUDY" --task stack \
    --variants A2 --change "$change" || exit 1
done
```

## 4. Review the run

```sh
"$PYTHON_BIN" scripts/plot_training.py runs/{lift,stack}-chunk-bc-v1-s42 "$STUDY" --serve 8765
```

Forward with `ssh -N -L 8765:127.0.0.1:8765 user@gpu-server`. Inspect the [dashboard](progress.md), `offline-*.json` and per-seed reports. Save [representative videos](../evaluation/README.md#record-a-third-person-checkpoint-video) from development. Handoff results stay separate. If required after A and B, use the [correction workflow](../data/README.md#targeted-interventions).

### Repeat, confirm and freeze

Repeat the two leading configurations per task. This example assumes A2 and B0 with five-step execution. Preserve each finalist's original mode, changes, tag and checkpoint role. Use identical development episodes for all repeats.

```sh
task=lift
"$PYTHON_BIN" scripts/run_bc_study.py train --study "$STUDY" --task "$task" --variants A2 B0 --train-seeds 43 44
for variant in A2 B0; do
  for seed in 43 44; do
    "$PYTHON_BIN" scripts/run_bc_study.py development --study "$STUDY" --task "$task" \
      --checkpoint "$STUDY/$task-$variant-5-s$seed-base/best_task.pt" || exit 1
  done
  "$PYTHON_BIN" scripts/compare_bc.py --repeats "$STUDY/$task-$variant-5-s"{42,43,44}"-base/development.json"
done
```

Choose the exact checkpoint using development evidence. Confirm it on 100 independent resets. Review the confirmation before freezing that actor and manifest. To change the training default execution mode, compare a run selected with the desired `--mode` before confirmation.

```sh
chosen="$STUDY/lift-A2-5-s42-base/best_task.pt"
"$PYTHON_BIN" scripts/run_bc_study.py confirmation --study "$STUDY" --task lift --checkpoint "$chosen"
```

Only after deciding to freeze, run the following for the chosen task. The launcher checks the confirmation job, seed list and hashes, creates `frozen.json` exclusively and requires it for test. Repeating the same completed test job reuses the saved result. Do not select or tune with test results.

```sh
"$PYTHON_BIN" scripts/run_bc_study.py freeze --study "$STUDY" --task lift --checkpoint "$chosen"
"$PYTHON_BIN" scripts/run_bc_study.py test --study "$STUDY" --task lift --checkpoint "$chosen"
```
