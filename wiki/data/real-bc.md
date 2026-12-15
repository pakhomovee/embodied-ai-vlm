# Real Lift and Stack target repair

**14 December 2026** · [Builder](../../scripts/build_real_bc_release.py) · [Download settings](../../configs/download_dataset.yaml) · [Original data audit](../../experiments/demonstrations.md#real-data-compatibility)

The release at `s3://so-101-demos/lerobot-v3-real-bc-v1/` contains all 50 Lift and 100 Stack episodes from the course recordings. The LeRobot `action` column now contains six absolute targets that round-trip through the same command adapter as our simulation BC data. Each task also includes the original recorded actions and a frame-by-frame change log. The source `lerobot-v3/`, the curated simulation release and Sort are unchanged.

**Evidence boundary.** The RGB and measured states describe the original physical motion. We can replay the label conversion, but we cannot regenerate the real observations after changing a target. These are projected supervision labels. No physical replay, hold extension, placement correction or new task-success verification was performed. The [real BC reader](../../src/so101/data/real_demos.py) validates the sidecars, excludes affected starts and ends supervision at the first modified target. See the [mixed study](../../experiments/mixed-bc-plan.md) for masked window counts and validation splits.

## Download

Use the VM's existing S3 credentials from the project root. Add `--profile yc` on a machine configured with that named profile.

```sh
.venv/bin/python scripts/download_dataset.py --prefix lerobot-v3-real-bc-v1 \
  --domain real --task lift --task stack
```

The destination is `dataset/lerobot-v3-real-bc-v1/`. The explicit domain and tasks also work with the earlier downloader. The updated downloader selects those collections automatically for this prefix, verifies the pinned list and supports either task alone. The defaults for the original and simulation releases are unchanged.

For the complete release on Linux, verify the list and all 43 entries, including the manifest. A single-task download intentionally omits the other task's files.

```sh
(
  cd dataset/lerobot-v3-real-bc-v1 &&
  echo '6f8c811f427bfc571123642aad79127807c601c0655f8fed85e7c052e8ce0826  SHA256SUMS' | sha256sum -c - &&
  sha256sum -c SHA256SUMS
)
```

## What changed

| Metric | Lift | Stack |
|---|---:|---:|
| Episodes preserved | 50 | 100 |
| Action rows preserved | 8,934 | 24,883 |
| Original rows rejected by the BC label bounds | 67 | 953 |
| Original rows outside the course console bounds | 66 | 952 |
| Projected rows outside either absolute range | 0 | 0 |
| Projected rows failing adapter round trip | 0 | 0 |
| Rows requiring a step limit after applying bounds | 153 | 458 |
| Rows changed above numeric tolerance | 217 | 1,403 |
| Episodes with at least one such change | 38 | 84 |
| Changed first frames | 34 | 57 |
| Rows unchanged along with their five preceding commands | 8,444 | 22,834 |

These counts use one row per command, even when several joints changed. A row can exceed both absolute and step limits. The earlier raw audit compared adjacent recorded actions within episodes. This repair also checks the initial state-to-target change and carries forward each projected command, so one large jump can affect several successive rows.

The largest arm adjustments were 26.84° on Lift and 23.26° on Stack. Treat those transitions cautiously. A change is flagged if any channel differs by more than 0.0001° or 0.0001 gripper percentage points. Smaller differences include float32 normalization round-off.

### Algorithm and checks

1. Verify the source checksum list and every required source file. Start a new staging directory. Refuse an existing output or overlapping source and output trees.
2. Read each episode in original frame order. Initialize the previous target from its first measured state. For each recorded target call [JointTargets.demonstration](../../src/so101/actuator/targets.py#L39) with the previous **projected** target, then advance the history. Use the unchanged [training bounds and slew](../../configs/training.yaml#L1). The [console](https://github.com/pakhomovee/embodied-ai-vlm/blob/261f079cd97b2f52aa2fa00a0891c66fa5911448/guidance/track1_robot_console/scripts/policy_adapter.py#L11) clips absolute positions separately.
3. Check every target against the bounds and step limits. Require exact float32 equality after encoding the target as a BC label and decoding through the command adapter. A measured state is an observation, so it remains untouched even when outside the target range.
4. Preserve camera files, prompt tables, episode boundaries, row IDs, timestamps and measured positions. Recompute episode and collection action statistics from projected targets. Read back the written Parquet rows and check video lengths. Publish the release checksum list last.

### Reading the change log

Each `real/<task>/` contains standard LeRobot v3 `data/`, `videos/` and `meta/` plus two sidecars. `provenance.json` stores the adapter parameters, parent checksum, per-episode counts and maximum absolute changes in console order. `repairs.parquet` joins to the main tables on `index`, `episode_index` and `frame_index`.

| Sidecar field | Meaning |
|---|---|
| `recorded_action` | Original six-channel float32 value before conversion. Its presence does not establish whether the recorded command reached the physical motor. |
| `label_rejected` | The original action failed the BC adapter's absolute range check, including its rounding allowance. |
| `slew_limited` | The bounded request exceeded the per-step change permitted from the previous projected target, beyond numeric tolerance. |
| `modified` | At least one target channel changed beyond numeric tolerance. |
| `history_modified` | At least one of the preceding five commands in the same episode was modified. Earlier frames in other episodes never contribute. |

To inspect changed Stack frames from the repository root with DuckDB installed, run

```sh
.venv/bin/python - <<'PY'
import duckdb

root = "dataset/lerobot-v3-real-bc-v1/real/stack"
print(duckdb.sql("""
    SELECT episode_index, frame_index, recorded_action, action, history_modified
    FROM read_parquet(?) AS steps JOIN read_parquet(?) AS audit
    USING ("index", episode_index, frame_index)
    WHERE modified ORDER BY episode_index, frame_index LIMIT 5
""", params=[root + "/data/*/*.parquet", root + "/repairs.parquet"]))
PY
```

For a conservative first BC comparison, use starts without changed recent history and mask changed target offsets inside each chunk. Keep complete episode sequences when building history. Do not concatenate filtered rows or bridge episode boundaries. Exclude windows with no valid future targets. The flags identify edited labels and recent commands only. They cannot establish that later physical states would be identical under the revised sequence. Split real episodes before fitting normalization and keep simulation metrics separate.

A stricter filter can retain only full 30-command windows with no marked changes in the window or its preceding five commands (shorter history at reset). Before splitting, this leaves 6,491 of 7,484 possible Lift windows and 18,074 of 21,983 Stack windows. All 150 episodes contribute at least one such window. These overlapping windows share observations.

## Rebuild

Use the locked project environment with the `data` and `lerobot-data` extras, plus FFmpeg's `ffprobe`. The builder pins the source list and reads only the two real collections. A rerun needs an unused output path.

```sh
.venv/bin/python scripts/download_dataset.py --prefix lerobot-v3 --domain real --task lift --task stack
.venv/bin/python scripts/build_real_bc_release.py --output dataset/lerobot-v3-real-bc-rebuild
cmp dataset/lerobot-v3-real-bc-v1/SHA256SUMS dataset/lerobot-v3-real-bc-rebuild/SHA256SUMS
```

On the build host a second build reproduced the same checksum list. Independent checks validated all command chains, original-action sidecars, measurements, timestamps, video offsets and action statistics. All 67,634 camera frames decoded across the two views. A different Parquet writer version may change file digests even when decoded rows agree.

The published release contains 44 objects including `SHA256SUMS` (402,604,386 bytes). Every remote size and S3 ETag matched the local bytes, including 13 multipart objects. A separate downloader check reused the 16 byte-identical AV1 files from the original release, fetched all tables, sidecars and metadata from S3, and verified the pinned checksum list and all 43 entries. The command-chain and alignment checks also passed on that copy.
