# Dataset releases

**Use LeRobot v3 for training.** The project stores three releases in `s3://so-101-demos/`. The simulation shortcut and BC launcher use the same release by default. [GPU instructions](../training/runbook.md)

| Prefix | Contents | Download command from the project root |
|---|---|---|
| `lerobot-v3-bc-v1/` | Curated Lift and timed Stack, with unrestricted Stack available separately | `python scripts/download_sim_demos.py` |
| `lerobot-v3-real-bc-v1/` | [Real Lift and Stack with bounded target labels, recorded actions and change masks](real-bc.md) | `python scripts/download_dataset.py --prefix lerobot-v3-real-bc-v1` |
| `lerobot-v3/` | Course real data, original simulation outcomes, source metadata and Sort | `python scripts/download_dataset.py` |

## TA replay inputs

The [250-episode simulator check](../simulation/ta-refined.md#run-locally) uses the original `lerobot-v3/` release. It reads `dataset/lerobot-v3/real/{lift,stack,sort}/data/*/*.parquet`. The [replay fixture](../../experiments/records/ta-refined-replays.csv) contains frozen initial pose estimates and expected simulator outcomes. The training cuts have different coverage. To [explore a seeded scene](../simulation/interactive-review.md), no data download is needed.

## Stack segments

[D5–D7](../../experiments/stack-segmentation.md) use two immutable sources. The [audited training cuts](../../experiments/records/stack-segments.csv) apply only to the timed Stack commands in `lerobot-v3-bc-v1`. The separate original `lerobot-v3/sim/stack` archive supplies candidates for extra attempts. The original release's SHA256SUMS digest is `d6a8b8ce89c97048f128c0ad9619fd4f1640941bcde6135b98fdf199c6894951`. Neither collection is rewritten.

The [VM launcher](../training/runbook.md#stable-placements-and-shared-pickup) keeps the generated data in its own study directory. Each verified clip has an array of reconstructed pre-action views, a compressed file of measured joints and issued targets, and a record in `segments/extras.json`. Use the recorded parent and split when counting independent scenes. Each secondary attempt includes five context steps. Only the subsequent commands are eligible for supervision. Never append a removal sequence to a preceding stable placement.

The training filter allows up to 10 mm of horizontal error through a full stable released dwell. The [release audit](../../experiments/records/stack-release-holds.csv) checks persistence. Validation and strict Stack scoring retain the original 5 mm criterion. The [local reconstruction log](../../experiments/records/stack-reconstruction.csv) is a reference for comparison with the VM.

## Storage cleanup on 13 December 2026

The original LeRobot archive covers every episode ID in the retired Lift and Stack ZIPs (55 and 57). The ZIPs carried lossless PNGs, including an extra terminal image after the last labeled step. The archive retains compressed video of labeled frames, terminal state, commands and diagnostics. Exact original PNGs cannot be reconstructed from H.264. The original archive is needed for provenance, other tasks and comparisons, so keep it alongside the BC release.

The old recovery arrays matched all 100 Stack variants in the published LeRobot action and state tables. Their metadata, parent digests and recovery methods are in the corresponding provenance files. The temporary custom export, recovery arrays and build caches are retired. Three deliberately discarded Lift aborts from the local review area (0, 20 and 313 actions) and two scripted reference test runs were outside the published collection. Account for discarded attempts when reporting collection performance.

## Curated simulation demonstrations

| LeRobot collection | Episodes | Labeled steps | Seed 42 train / validation | Purpose |
|---|---:|---:|---:|---|
| `sim/lift` | 40 | 12,046 | 31 / 9 | 22 three-second holds and 18 height crossings |
| `sim/stack` | 50 | 14,188 | 40 / 10 | Full placements within 390 actions |
| `sim/stack_unrestricted` | 50 | 19,614 | 40 / 10 | Alternate recovery of the same parents, 31 finish within 390 |

A fresh S3 download verified all 439 listed files and matched the local checksum list. The default BC subset verifies 283 files including the manifest. The first two collections are the default BC inputs. Use only one Stack variant per experiment. They share all 50 seeds and 31 identical command/state sequences. LeRobot's `train` split covers each entire collection. The project makes its own split by original reset seed before applying exclusions. The ten rejected Lift candidates remain in provenance for reproducibility and evaluation exclusions. They have no training rows. Real recordings, scripted references and Sort stay outside this run.

Each collection follows the original LeRobot v3 layout. `meta/info.json`, `meta/stats.json`, `meta/tasks.parquet`, `meta/episodes/` and `data/` index synchronized 30 Hz H.264 video in `videos/` (640 × 480 front and wrist). Row t contains pre-command RGB, measured `observation.state` and the corresponding applied `action` in degrees and gripper percent. The extra terminal state is in metadata. Camera statistics use subsampled RGB. The [project loader](../../src/so101/data/lerobot_demos.py) also needs `provenance.json` with original names, source hashes, replay settings, outcomes, phases and recovery details. Gzipped diagnostics describe the result of each action. Preserve all sidecars when mirroring. The VM needs no recorder files, recovery archives or local rendering to read the prepared demonstrations.

### How the replays were produced

We started from 50 eligible operator successes per task in the original simulated LeRobot collections. We decoded commands through the shared float32 label, bounds and slew adapter beginning at the first measured state. Recorded success alone was unreliable under those limits. A direct Stack replay retained 9 full placements within the recorded horizon and 4 by the project deadline.

| Stack search | Direct | Adjusted operator motion | Generated continuation |
|---|---:|---:|---:|
| Original collection horizon, up to 1,800 steps | 9 | 34 | 7 |
| 390 steps | 4 | 35 | 11 |

We tried resampling, smoothing, changing gripper timing and adjusting approach and transfer speed separately. When these failed, a controller used simulator geometry offline to finish a retained operator prefix. In `recording.recovery`, inspect `kind`, `method`, `operator_prefix_steps`, the source hash, elapsed physics ticks, offset and dwell. Eight timed training examples and three validation examples include generated motion. The `bc.include_corrections=false` ablation removes those 11 episodes after assigning seeds. All 50 timed trajectories achieved confirmed pickup by action 300, including 44 by action 225. Small numerical differences matter. In a separate CPU probe an extra float32 tanh/inverse-tanh round trip reduced timed successes to 40/50.

For Lift, the replay continued the last issued target while testing the hold. A failed hold could contribute only through a verified height crossing within the original length plus up to one second, capped at 700 actions. Height-only diagnostics retain the hold probe's measurements. The first crossing tick defines the end of that training example. See [hold coverage](../training/runbook.md#lift-hold-coverage).

### Rebuild the curated release

The [builder](../../scripts/build_bc_release.py) reads original Lift and Stack parents and the winning Stack commands from the two curated LeRobot variants. It checks parent IDs, resets, hashes and deadlines, runs physics and replays again with cameras enabled. The states and issued commands must agree between passes. It verifies video lengths before writing LeRobot tables through the [shared exporter](../../src/so101/data/lerobot_export.py). Rerendering keeps RGB in sync with the retimed commands. This rebuild reproduces the selected trajectories without rerunning the offline controller search. The `recovery.sha256` value identifies the original search result. The release checksum list verifies the current files.

The following commands require the training and data extras, SAPIEN graphics support, FFmpeg and ffprobe. Skip this section on a training VM. Use a new output directory and cache for changes to simulator code, rendering or target settings.

```sh
python scripts/download_sim_demos.py --prefix lerobot-v3 --task lift --task stack
python scripts/download_sim_demos.py --task stack --task stack_unrestricted
for variant in lift stack stack_unrestricted finish; do
  python scripts/build_bc_release.py "$variant" --output dataset/lerobot-v3-bc-rebuild || break
done
```

The cache under `runs/lerobot-bc-v1-cache/` is disposable once the completed release has been verified. A rebuild may have different file checksums due to encoding, timestamps or dependency versions. Compare episode outcomes, actions, states, video lengths and seed assignments before publishing a new version.

### What the project permits

The [project announcement, §§4.1–4.5](../../guidance/2024389004_GG_1794129563920154830d6ae-fc67-46f5-a484-f0b711bd359c%281%29.pdf) permits planning, teleoperation and hybrid collection. The [Track 1 interface, §§3.2 and 3.4](../../guidance/track1_details/track1_realworld_details.pdf) calls for joint targets at deployment. Using privileged geometry to produce labeled demonstrations fits those collection rules. Disclose generated segments and keep all object state, contact flags and future information out of policy inputs. The 390-action deadline and stricter Lift hold are project benchmarks.

Report the original collection attempts including failures, recovery coverage of selected successes, and policy results on fresh seeds separately. The curated 50/50 measures exact replay after searching for successes. It cannot establish the course collection success rate or the deployable policy score. [Evaluation protocol](../evaluation/README.md)

## Unified LeRobot v3 release

`dataset/lerobot-v3/` contains separate `real/<task>/` and `sim/<task>/` LeRobot datasets. The format stores synchronized RGB in MP4 and steps, episodes and task metadata in Parquet. It preserves the course camera names and joint order and lets future LeRobot experiments read the same collections. The project BC trainer reads the simulation Parquet with DuckDB and decodes the video with OpenCV. [Exporter](../../src/so101/data/lerobot_export.py) · [BC loader](../../src/so101/data/lerobot_demos.py)

New single-arm teleoperation recordings store the requested target in `requested_action` and use the issued target for learning. Recording format 2 stores `first_pickup_tick` and `pickup_grasp_tick` for confirmed Stack pickups. The exporter logs and skips empty aborted trials after validating the recording. It uses the recorded simulation prompt in the task table and preserves the course tables for real data. The console adapter also accepts the older Lift prompt `lift up the red cube`.

The table counts source candidates before [command verification and replay](../training/runbook.md#verify-commands-and-observations).

| Task | Course episodes | Simulator episodes | Candidates for simulation BC |
|---|---:|---:|---:|
| Lift | 50 | 55 | 50 height-only demos, zero verified three-second holds |
| Stack | 100 | 57 | 50 operator successes |
| Sort | 100 | 1 | 0. The simulator episode is a scripted reference. |

Real media and metadata are copied byte for byte. Simulated RGB is encoded as H.264 at 640 × 480 and 30 Hz. Simulated state and applied commands are preserved as float32 in Parquet. Lift and Stack use `front` and `wrist` with six right-arm joints. Sort uses `front`, `left_wrist` and `right_wrist` with twelve joints in left-then-right order. `manifest.json` summarizes the release. Within each simulated collection, `provenance.json` retains prompts, original episode IDs, seeds, outcomes, configs and final states. Gzip sidecars retain per-step diagnostics. Failures and scripted references stay in the release for inspection. BC filters by outcome and source and splits the remaining demos by reset seed. [Training data preparation](../training/README.md#3-prepare-the-demos-and-establish-a-bc-baseline)

### How the real recordings will be used

The [real BC release](real-bc.md) preserves the observations and supplies projected action labels for 150 episodes. The [mixed study](../../experiments/mixed-bc-plan.md) uses a separate reader with masked windows, episode-level splitting and independent validation.

The full GPU runs to date used simulation only. Before claiming physical transfer, check camera framing, state/action timing, joint sign and zero conventions, and what gripper targets do on the calibrated follower. The observed sixth-action values are 20.29–54.03 in real Lift and 19.97–59.35 in real Stack. The corresponding simulated ranges are 0–92.90 and 0–100 across the exported episodes. These are command ranges from the recordings. A gripper mapping needs paired measurements of target, measured position and jaw opening on the follower. [Actuation contract](../actuation/README.md) · [Transfer plan](../training/README.md#9-prepare-for-sim-to-real)

### Stage the original archive

Use `python scripts/download_dataset.py` with the VM's existing Yandex S3 credentials. Supply `--profile NAME` for a named profile. Use `python scripts/download_sim_demos.py --prefix lerobot-v3` for just the original simulation collections. Repeat `--task` to select individual tasks. The downloader checks the selected files against `SHA256SUMS`, downloads missing or damaged files and retains the complete list even for a subset. [Downloader](../../scripts/download_dataset.py)

The [exporter](../../scripts/export_lerobot_dataset.py) is for new recordings with a local recorder tree and course reference files. Preserve new recordings until the exported LeRobot files and cloud copy are verified. Point BC at an original simulation LeRobot collection with `--data` only for an explicit comparison. That path can create a temporary replay cache in a run directory. The standard training path reads the prepared MP4s directly. [GPU runbook](../training/runbook.md#2-stage-and-verify-the-simulation-subset)

### Upload and validate the release

For the [real BC release](real-bc.md#download), use the dedicated checksum instructions. Use a fresh directory to check the full curated simulation release, including the optional Stack variant. Use the original local checksum file for an independent comparison.

```sh
verify_dir=$(mktemp -d) &&
  uv run --locked --extra data python scripts/download_sim_demos.py \
    --profile yc --prefix lerobot-v3-bc-v1 --task lift --task stack --task stack_unrestricted \
    --output "$verify_dir" &&
  cmp dataset/lerobot-v3-bc-v1/SHA256SUMS "$verify_dir/SHA256SUMS"
```

For future releases, choose a new versioned prefix. Sync the collection directories and manifest first, excluding `SHA256SUMS`. Upload that list last and pin its digest in the download configuration. Keep the original archive available for provenance and comparisons.

## Storage configuration

[Storage configuration](../../configs/download_dataset.yaml)

| Hydra key | Meaning |
|---|---|
| `root` | Dataset directory relative to the repository root, containing manifests and downloaded releases. |
| `endpoint` | S3-compatible service URL. The --endpoint option overrides it. |
| `region` | Region passed to the boto3 S3 client. |
| `tasks` | Task names accepted by the release downloader. |
| `bucket` | Source bucket name. `--bucket` overrides it. Use `--profile` or boto3's default credential chain. |
| `prefix` | Published LeRobot v3 prefix within the bucket. `--prefix` overrides it. |
| `bc_release` | Curated prefix, default and optional collections, and SHA-256 pin for the published checksum list. |
| `real_bc_release` | Real Lift and Stack prefix, tasks and SHA-256 pin for projected targets. |
| `workers` | Number of concurrent LeRobot file transfers. Set `workers=4` to lower it for one run. |


## Targeted interventions

Collect these only after the current data has been evaluated across A1, A2, B0 and B1. Review the failure histogram and target 20–30 **successful expert suffixes** per task. For Lift cover off-center approach, early closure, regrasp, grip loss and stabilization. For Stack add transport alignment, lowering, release and withdrawal. Assign fresh reset seeds in 800000–899999. Track attempted seeds including aborts and reserve disjoint blocks for later sessions.

```sh
"$PYTHON_BIN" scripts/record_lift.py --input keyboard --seed 800000 --episodes 30 \
  --policy-prefix "$STUDY/lift-A2-5-s42-base/best_task.pt" --output dataset/intervention-raw-v1/lift
```

Use `record_stack.py` for Stack and a separate output directory. Replace the example actor with the selected checkpoint. Use `--input leader --port DEVICE --calibration FILE` for a calibrated leader. During learner control press **T** to pause for takeover or set `--takeover-step N`. Reposition the leader, then press Space to engage. Every retained action goes through the command adapter. The recorder stores the learner checkpoint digest, mode, takeover index, operator, requested and applied commands, RGB and measured states. A single takeover runs to the end of the episode. Retain the raw data for the audit.

```sh
"$PYTHON_BIN" scripts/export_corrections.py --task lift --source dataset/intervention-raw-v1/lift \
  --output dataset/intervention-v1/lift
"$PYTHON_BIN" scripts/run_bc_study.py train --study "$STUDY" --task lift --variants A2 \
  --corrections dataset/intervention-v1/lift --tag corrections-v1
```

The [exporter](../../scripts/export_corrections.py) requires a successful manual takeover in the nominal environment, physical replay and exact command round-trips. Export to a fresh directory. It records provenance in LeRobot v3 alongside diagnostics and a SHA-256 list. The trainer verifies the files, seed range and disjointness with all original parents. Only the expert suffix contributes targets and ACT statistics. Its first window still sees the learner's true observation history and last applied target. The sampler replaces one quarter of original starts, preserving batch counts and the original validation split. Compare to the same training settings without the intervention path and with a distinct tag.
