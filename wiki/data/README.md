# Dataset releases

The architecture comparisons use LeRobot v3. The streamed Lift recipe generates its own data. The project stores three releases in `s3://so-101-demos/`. The simulation shortcut and BC launcher use the same release by default. [GPU instructions](../training/runbook.md)

| Prefix | Contents | Download command from the project root |
|---|---|---|
| `lerobot-v3-bc-v1/` | Curated Lift and timed Stack, with unrestricted Stack available separately | `python scripts/download_sim_demos.py` |
| `lerobot-v3-real-bc-v1/` | [Real Lift and Stack with bounded target labels, recorded actions and change masks](real-bc.md) | `python scripts/download_dataset.py --prefix lerobot-v3-real-bc-v1` |
| `lerobot-v3/` | Course real data, original simulation outcomes, source metadata and Sort | `python scripts/download_dataset.py` |

## Stack segments

[D5–D7](../../experiments/stack-segmentation.md) use two immutable sources. The [audited training cuts](../../experiments/records/stack-segments.csv) apply only to the timed Stack commands in `lerobot-v3-bc-v1`. The separate original `lerobot-v3/sim/stack` archive supplies candidates for extra attempts. The original release's SHA256SUMS digest is `d6a8b8ce89c97048f128c0ad9619fd4f1640941bcde6135b98fdf199c6894951`. Neither collection is rewritten.

The [VM launcher](../training/runbook.md#stable-placements-and-shared-pickup) keeps the generated data in its own study directory. Each verified clip has an array of reconstructed pre-action views, a compressed file of measured joints and issued targets, and a record in `segments/extras.json`. Use the recorded parent and split when counting independent scenes. Each secondary attempt includes five context steps. Only the subsequent commands are eligible for supervision. Never append a removal sequence to a preceding stable placement.

The training filter allows up to 10 mm of horizontal error through a full stable released dwell. The [release audit](../../experiments/records/stack-release-holds.csv) checks persistence. The original validation used a 5 mm cutoff. Current Stack scoring accepts a stable, released stack at any offset. The [local reconstruction log](../../experiments/records/stack-reconstruction.csv) is a reference for comparison with the VM.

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
