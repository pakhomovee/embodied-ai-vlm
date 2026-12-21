# Numerical records

[Experiment register](../README.md) · Snapshot through 16 December 2026

These are compact extracts from the available SO-101 training archives, local manifests and transfer checks. No private machine paths, images, action streams or checkpoint binaries are needed to read the tables. Training CSVs use a stable short `run` key, decimal points and up to nine fractional digits.

| File | Rows | How to read it |
|---|---:|---|
| [camera-pairs.json](camera-pairs.json) | 10 videos | [Synchronized comparisons](../../wiki/simulation/camera-pairs.md) with source checks, tracking errors, camera model differences and red-region coverage. |
| [ta-front-comparison.json](ta-front-comparison.json) | 4 recording groups | [Overhead camera comparison](../../wiki/simulation/ta-front-comparison.md) with held-out tape landmarks, trial poses, lens consistency and arm projections. |
| [ta-simulation.json](ta-simulation.json) | 4 task and arm groups | [TA simulation verification](../../wiki/simulation/ta-calibration.md) with reset errors, fingertip projections, gripper response, cube contact and frozen MT-06 episodes. |
| [ta-wrist-landmarks.csv](ta-wrist-landmarks.csv) | 84 | Approximate upper inner fingertip corners in native 640 × 480 wrist pixels. The fit uses 28 pairs and the test uses 56. |
| [mt01-chunk-study.csv](mt01-chunk-study.csv) | 153 | [Simulated Lift chunk lengths](../mt01-chunk-study.md). Exclude eight repeated conditions for per-placement counts. A close command, a physical grasp in simulation and a successful lift are recorded separately. |
| [mt01-home-horizontal.json](mt01-home-horizontal.json) | 3 | [Home pan calibration](../mt01-grasp-alignment.md#horizontal-calibration-on-16-december). Two measured cube positions and one held out at a different depth. Table coordinates are depth and left in mm. Wrist coordinates are rectified image pixels. |
| [mt01-stack-phases.csv](mt01-stack-phases.csv) | 30 | [MT-01 simulated Stack](../mt01-home-to-ta.md). Match home starts by index. Course indices denote independent seeds. A blank supported offset means no released support after grasp. |
| [mt01-stack-lighting.csv](mt01-stack-lighting.csv) | 5 | [Fixed-weight lighting check](../mt01-home-to-ta.md#lighting-and-shadows). Each course seed has an original run, repeat and opposite light direction. Steps are control updates at 30 Hz. |
| [mt01-stack-wrist.csv](mt01-stack-wrist.csv) | 10 | [Wrist viewpoint comparison](../mt01-home-to-ta.md#wrist-camera-check) on five course seeds and five adjusted home starts. Each row compares the original camera, alternate optical pose and alternate pose with the wrist image flipped horizontally. |
| [mt01-course-inputs.csv](mt01-course-inputs.csv) | 100 | [MT-01 camera check](../mt01-home-to-ta.md). One initial observation per archived course Stack episode. Model and color-region coordinates are in native front pixels. |
| [runs.csv](runs.csv) | 10 | One row per full GPU training run. `name` is the run directory basename. `selected` counts epochs for BC and updates for PPO. `init` names the initial weights or parent BC actor. Evaluation columns are counts out of `n`. |
| [learning-curves.csv](learning-curves.csv) | 260 | All 160 BC epochs and 100 PPO updates. Join by `run`. Offline validation losses use demonstrations. The final count columns use closed-loop selection resets only. Blank `n` means no evaluation at this step. |
| [episodes.csv](episodes.csv) | 1,000 | One selected-actor evaluation per `run,seed`. Four historical test reports and six development reports. Use `reason=success` for the strict task score. Match resets only within task and evaluation block. |
| [parents.csv](parents.csv) | 100 | Fifty eligible original leader recordings per task. Join by task and episode identity. The two Lift recordings with seed 7 share a split. Rejected replays have zero curated steps. Stack rows refer to the timed variant. |
| [grasp-attempts.csv](grasp-attempts.csv) | 90 | [D0–D4 audit](../demonstration-recovery.md) of acquisition and placement events in the retained simulation data. |
| [stack-segments.csv](stack-segments.csv) | 53 | Original recordings, adapter replays and timed BC replays by parent. Timed training stops drive [D5–D7](../stack-segmentation.md). Indices are zero-based and stops are exclusive. |
| [stack-release-holds.csv](stack-release-holds.csv) | 25 | Local frozen-target checks after a released placement outside 5 mm. Use the source and split when counting trials. |
| [stack-reconstruction.csv](stack-reconstruction.csv) | 9 | Local reconstruction of secondary clips and timeout prefixes. All rejected starts remain visible. The VM writes a fresh manifest for its own physics backend. |

**Missing values.** Blank fields mean unavailable, inapplicable or an event never reached. Run flags use 1 and 0. The Stack audit also uses True and False. For instance, a blank `first_pickup_s` with `pickup_by_300=0` means no pickup. Both fields are blank for first-generation runs because they did not measure pickup. Newer Stack support flags summarize observations after pickup. Blank A0 support fields cannot be counted as failures. Times are seconds, lengths are meters unless marked `_mm`, and grip gaps are percentage points.

**Losses.** Single-command BC logs NLL. Chunk BC logs normalized absolute L1 and the previous-target baseline. A2's optimized objective uses relative coordinates. `validation_issued_mae` combines the first five limited commands in native joint units. PPO logs per-update transitions, reward, optimizer loss, approximate KL and collection throughput. Do not rank different objective functions on one scale.

**Provenance.** The first four runs come from `run.json`, `metrics.jsonl`, the 60 validation reports and four `test.json` reports in the original logs. BC epoch selection follows minimum validation NLL among ties. PPO update 5 follows the first maximum. The later six runs come from `results.json` in the GPU export dated 2026-12-14 01:05:51 UTC. A0 checkpoint hashes come from the diagnostic reports and match local `best.pt` files. A1/A2 hashes identify the task-role exports. Missing historical config or checkpoint digests are left empty. Parent assignments were matched on episode ID, seed and split between the first BC manifests and A0. Curated criteria and recovery data come from the release provenance.

## Accounting for the GPU export

| Report group | Reports | Episode rows | Use |
|---|---:|---:|---|
| Validation | 30 | 600 | Five repeated selection evaluations per chunk run. A0 validation lacked verified exclusion metadata. |
| Development | 6 | 600 | Matched, verified 610000–610099 resets for each run. Included once in the CSVs. |
| Pickup development | 4 | 400 | Both roles selected identical epochs and episode records despite different checkpoint file hashes. Excluded duplicates. |
| A0 execution | 8 | 160 | Four strategies on 20 selection resets per task. |
| A0 diagnose | 2 | 25 | Twelve Lift and thirteen Stack traces. |
| Legacy random Lift | 1 | 100 | `paired-legacy-random-100` recorded 18 timely height crossings and three holds. Different resets and unverified exclusions. Excluded from ranking. |
| **Total** | **51** | **1,885** | Counts include repeated resets and duplicate reports. |

The export also carries 1,408 offline metric rows, 198 swap rows, two fit checks and 50 recorded-input comparisons. See [diagnostics](../diagnostics.md). The smaller local checks are documented there separately. Missing historical job records cannot be reconstructed from a launcher example.

## Source fingerprints

These SHA-256 digests identify the external archives and local dataset checksum lists used for this snapshot. The BC release list is also pinned in [download_dataset.yaml](../../configs/download_dataset.yaml).

| Source | SHA-256 |
|---|---|
| `so101-training-logs.tgz` | `0a9a972e4404a545eb66b4c9c1bb930e29ac80bc97fdd4e90f6a832af9db43eb` |
| `replay-diagnostics-nhI9jy.tar.gz` | `fa15c6035be2d7d3423b760aa233b1a6469f8551522d7a38558790b067a0d700` |
| `results_bc_v3.zip` | `dfedf8baf3485be5677e6ae4ffc81328a91a284dedc2d3dcb6e8bfa09912b269` |
| `lerobot-v3/SHA256SUMS` | `d6a8b8ce89c97048f128c0ad9619fd4f1640941bcde6135b98fdf199c6894951` |
| `lerobot-v3-bc-v1/SHA256SUMS` | `56911377bd4180a8c50209b58ae1552b4d7ee487928ad6be7c03696e35c0e043` |

## Recount the paired Stack pickups

Run from the repository root with standard Python. Expected results are 13 versus 28 timely pickups, with 22 gains and seven losses.

```sh
python - <<'PY'
import csv

with open("experiments/records/episodes.csv", newline="") as stream:
    rows = list(csv.DictReader(stream))
def pickups(run):
    return {r["seed"] for r in rows if r["run"] == run and r["pickup_by_300"] == "1"}
a0, a1 = pickups("stack-A0"), pickups("stack-A1")
print(len(a0), len(a1), len(a1 - a0), len(a0 - a1))
PY
```
