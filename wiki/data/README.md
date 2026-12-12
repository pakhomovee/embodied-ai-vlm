# Dataset releases

The course release under `dataset/reference/` contains 250 LeRobot v3 trajectories with synchronized images, state and actions. Local simulator recordings under `dataset/sim/` contain PNGs and replay diagnostics. Keep both source trees as the local backup.

## Unified LeRobot v3 release

`dataset/lerobot-v3/` contains separate `real/<task>/` and `sim/<task>/` LeRobot datasets. The format stores synchronized RGB in MP4 and steps, episodes and task metadata in Parquet. It preserves the course camera names and joint order and lets future LeRobot experiments read the same collections. The project BC trainer reads the simulation Parquet with DuckDB and decodes the video with OpenCV. [Exporter](../../src/so101/data/lerobot_export.py) · [BC loader](../../src/so101/data/lerobot_demos.py)

| Task | Course episodes | Simulator episodes | Eligible for simulation BC |
|---|---:|---:|---:|
| Lift | 50 | 55 | 50 height-only demos, zero verified three-second holds |
| Stack | 100 | 57 | 50 operator successes |
| Sort | 100 | 1 | 0. The simulator episode is a scripted reference. |

Real media and metadata are copied byte for byte. Simulated RGB is encoded as H.264 at 640 × 480 and 30 Hz. Simulated state and applied commands are preserved as float32 in Parquet. Lift and Stack use `front` and `wrist` with six right-arm joints. Sort uses `front`, `left_wrist` and `right_wrist` with twelve joints in left-then-right order. `manifest.json` summarizes the release. Within each simulated collection, `provenance.json` retains prompts, original episode IDs, seeds, outcomes, configs and final states. Gzip sidecars retain per-step diagnostics. The raw PNG tree retains the extra terminal frame for replay. Failures and scripted references stay in the release for inspection. BC filters by outcome and source and splits the remaining demos by reset seed. [Training data preparation](../training/README.md#3-prepare-the-demos-and-establish-a-bc-baseline)

### How the real recordings will be used

The first BC→PPO runs use simulated data only. Keep the course recordings for camera and behavior comparisons, follower calibration, and a later real-data baseline or transfer experiment. Matching field names and joint order give us a common reader. To train across domains, first verify camera framing, state/action timing, joint sign and zero conventions, and what gripper targets do on the calibrated follower. The observed sixth-action values are 20.29–54.03 in real Lift and 19.97–59.35 in real Stack. The corresponding simulated ranges are 0–92.90 and 0–100 across the exported episodes. These are command ranges from the recordings. A gripper mapping needs paired measurements of target, measured position and jaw opening on the follower. [Actuation contract](../actuation/README.md) · [Transfer plan](../training/README.md#9-prepare-for-sim-to-real)

### Rebuild or stage a release

Rebuild into a new local directory to preserve the published copy. From the repository root, with FFmpeg and ffprobe available, run:

```sh
uv run --locked --extra lerobot-data python scripts/export_lerobot_dataset.py --output dataset/lerobot-v3-next
(cd dataset/lerobot-v3-next && shasum -a 256 -c SHA256SUMS)
```

By default, BC uses `dataset/lerobot-v3/sim/<task>/` when it exists. Set `--data dataset/sim/<task>` to use the original PNG recordings or point `--data` at a different simulated LeRobot export. PPO reads the BC checkpoint and split manifest and collects fresh simulator transitions. For the first GPU run, stage only the 208 MiB simulation subset and validate its 358 checksums. [GPU training runbook](../training/runbook.md#2-stage-and-verify-the-simulation-subset)

From the repository root, export your Yandex Object Storage keys and run the downloader in the same terminal. The bucket, endpoint, region and LeRobot v3 prefix are set in the repository config.

```sh
export AWS_ACCESS_KEY_ID='your-access-key-id'
export AWS_SECRET_ACCESS_KEY='your-secret-access-key'
uv run --locked --extra data python scripts/download_dataset.py
```

The command stages the full release under `dataset/lerobot-v3/`. To download only simulation data, run `uv run --locked --extra data python scripts/download_sim_demos.py`. Repeat `--task` to select specific tasks. A configured credentials profile is also supported through `--profile NAME`.

The downloader uses the release's `SHA256SUMS` to identify and verify the selected files and `manifest.json`. It ignores unlisted objects, prints progress, and reuses local files whose hashes match. Rerun the same command after an interruption. The downloaded `SHA256SUMS` describes the whole release even if you select a subset. The [simulation-only shortcut](../../scripts/download_sim_demos.py) defaults to `--domain sim`. Use `--output` for a fresh local directory or `--prefix` to fetch another published version from the bucket. [Downloader](../../scripts/download_dataset.py)

### Upload and validate the release

Run these commands yourself with the AWS CLI profile configured for Yandex Object Storage. The upload uses a new prefix. AWS CLI displays transfer progress while files are moving.

```sh
endpoint=https://storage.yandexcloud.net
bucket=s3://so-101-demos
profile=yc
aws --profile "$profile" --endpoint-url "$endpoint" --region ru-central1 s3 sync \
  dataset/lerobot-v3/ "$bucket/lerobot-v3/" --exclude '*.DS_Store'

aws --profile "$profile" --endpoint-url "$endpoint" --region ru-central1 s3 sync \
  dataset/lerobot-v3/ "$bucket/lerobot-v3/" --dryrun --size-only --exclude '*.DS_Store'
```

An empty dry run means the local files have same-sized objects at the release prefix. Verify the bytes before retiring the legacy prefixes. Use the same `endpoint`, `bucket` and `profile` on a machine with the original exported `SHA256SUMS`. Download into an empty directory so files from the original release cannot mask missing cloud objects. To resume an interrupted verification, reuse `verify_dir` and rerun from `uv run` onward.

```sh
verify_dir=$(mktemp -d) &&
  uv run --locked --extra data python scripts/download_dataset.py \
    --profile "$profile" --endpoint "$endpoint" --bucket "${bucket#s3://}" --output "$verify_dir" &&
  cmp dataset/lerobot-v3/SHA256SUMS "$verify_dir/SHA256SUMS"
```

After verification succeeds and the training server can read the new release, preview removal of the legacy Lift and Stack prefixes.

```sh
for task in lift stack; do
  aws --profile "$profile" --endpoint-url "$endpoint" --region ru-central1 s3 rm \
    "$bucket/$task/" --recursive --dryrun
done
```

Remove `--dryrun` only after inspecting the preview and confirming it lists the old data. Retain the local source trees.

## Legacy storage helpers

With `--version`, the downloader reads a legacy `dataset/manifests/<task>/<version>.json`. Its top-level `files` array contains entries with an S3 object `key`, relative local `path`, byte `size`, and lowercase hex `sha256`. Use this mode when you have an older release manifest and know its bucket.

```sh
uv run --locked --extra data python scripts/download_dataset.py --task lift --version v1 --bucket BUCKET_NAME
```

The command verifies each file before publishing it under `dataset/real/<task>/<version>/` and reuses matching local files. Collected episodes go under `dataset/sim/`. The manifests are versioned in Git and both data directories are local to each checkout.

[Storage configuration](../../configs/download_dataset.yaml)

| Hydra key | Meaning |
|---|---|
| `root` | Dataset directory relative to the repository root, containing manifests and downloaded releases. |
| `endpoint` | S3-compatible service URL. The --endpoint option overrides it. |
| `region` | Region passed to the boto3 S3 client. |
| `tasks` | Task names accepted by the release downloader. |
| `bucket` | Source bucket name. `--bucket` overrides it. Use `--profile` or boto3's default credential chain. |
| `prefix` | Published LeRobot v3 prefix within the bucket. `--prefix` overrides it. |
| `workers` | Number of concurrent LeRobot file transfers. Set `workers=4` to lower it for one run. |
