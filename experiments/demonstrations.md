# What the demonstrations teach

[Experiment register](README.md) · [Parent-by-parent audit](records/parents.csv) · [Data releases](../wiki/data/README.md) · [Replay builder](https://github.com/pakhomovee/embodied-ai-vlm/blob/261f079cd97b2f52aa2fa00a0891c66fa5911448/scripts/build_bc_release.py)

**Use both domains as a controlled experiment.** The real recordings add operator approaches, grips and placements. The value of each example depends on whether the action means the same thing for the observed state and whether it covers a missing behaviour. Existing full runs used simulation only. The real-data audit below found concrete incompatibilities to resolve before combining action labels.

The [announcement, §§4.2–4.5](https://github.com/pakhomovee/embodied-ai-vlm/blob/261f079cd97b2f52aa2fa00a0891c66fa5911448/guidance/2024389004_GG_1794129563920154830d6ae-fc67-46f5-a484-f0b711bd359c%281%29.pdf) permits imitation learning. The [Track 1 handout, §§2–4 and 6](https://github.com/pakhomovee/embodied-ai-vlm/blob/261f079cd97b2f52aa2fa00a0891c66fa5911448/guidance/track1_details/track1_realworld_details.pdf) describes the provided recordings and explicitly allows using real data alone. Mixed training appears compatible with those instructions. Keep evidence for simulation collection, autonomous simulation evaluation and physical trials separate. The deployable actor receives RGB, the prompt and robot proprioception, retains its own causal history and emits joint-position targets.

## Lift

The [grasp attempt audit](demonstration-recovery.md) tracks unsuccessful closures, recoveries and off-center releases within the retained Lift and Stack replays. The D-series experiments keep the pinned data and split unchanged.

**The original Lift demonstrations have no three-second operator hold.** The course asks for a grasp and a rise of at least 5 cm. Our [height scorer](../src/so101/simulator/lift_env.py) measures the lowest transformed collision corner above the table while the jaws grasp red. We report that event by command 300. The original study scored three seconds of elevation with drift and speed constraints by command 390. The [current hold preset](../configs/lift_hold_env.yaml) measures displacement and rotation over those three seconds.

1. The original `lerobot-v3/sim/lift` archive contains 50 successful leader recordings and five failures. The 50 eligible successes supplied first-generation BC. Seventeen were longer than the 300-command height budget.
2. The release builder decoded the commands through the shared limiter, stepped physics and continued requesting the last recorded target. Each retained frame has the corresponding pre-command image and measurement. This is simulated continuation of a target. It supplies **no additional human examples of correcting slip**.
3. If the replay completed the hold by 390, the release kept it through success. Otherwise it kept only a verified prefix through the first height crossing within the original length plus up to one second, capped at 700. Ten parents failed replay acceptance. They remain in the split and evaluation exclusions with no training rows.

| Curated `lerobot-v3-bc-v1/sim/lift` | Train | Validation | Total |
|---|---:|---:|---:|
| Replay with verified hold | 14 | 8 | 22 |
| Height only, crossed by 300 | 8 | 0 | 8 |
| Height only, crossed after 300 | 9 | 1 | 10 |
| Rejected parent | 9 | 1 | 10 |
| Retained episodes | 31 | 9 | 40 |
| Retained commands | 9,367 | 2,679 | 12,046 |

The 14 training holds contain 1,480 commands beyond the original recording lengths. The split is heavily skewed toward holds in validation (8/9 versus 14/31). Report error by phase and provenance. Mask the unavailable future at every episode end. Never turn padding into repeated hold targets. A useful follow-up would compare height prefixes alone with the same parents plus verified tails, keeping updates fixed. Score both height and hold. If the intent is active stabilization, collect corrective examples at height.

## Stack

The [first stable placement audit](stack-segmentation.md) compares original commands with the timed replays and documents a training-only 10 mm threshold, causal segment boundaries and the recovered attempts. The [VM runbook](../wiki/training/runbook.md#stable-placements-and-shared-pickup) reproduces the study.

Human collection and policy evaluation have different deadlines. The original archive contains 50 successful leader recordings, three timeouts, three aborts and a scripted success. Manual recording can run to 1,800 commands. Only 17 of the 50 leader successes ended by the 390-command benchmark. Forty-eight had a grasped 2 cm lift for 15 successive recorded frames by then, a control-rate pickup proxy.

The original replay study used a 5 mm centering requirement. The [current Stack scorer](../src/so101/simulator/stack_env.py) accepts any offset and allows [1,350 commands](../configs/stack_env.yaml). After an opposing-jaw red grasp, green must be supported by the table, red supported above green, and both blocks clear of the arms. Both must remain at or below 0.01 m/s and 0.2 rad/s. All conditions must persist for 120 consecutive physics ticks at 240 Hz. A violation resets dwell.

| Recovery of 50 successful parents | Direct replay | Retimed operator motion | Assisted suffix | By 390 | Labeled commands |
|---|---:|---:|---:|---:|---:|
| Unrestricted | 9 | 34 | 7 | 31 | 19,614 |
| Timed, used by A0–A2 | 4 | 35 | 11 | 50 | 14,188 |

The drop from 17 recorded finishes to four direct timed replays occurred when replaying commands through the deployment adapter. The search adjusted timing, smoothing and grip schedules. When needed, a simulator-assisted controller completed an operator prefix. Both variants share all 50 parents and 31 identical command/state sequences. Evaluate the unrestricted variant separately. Combining both would overweight some scenes.

The timed split contains three direct, 29 retimed and eight assisted training episodes (11,507 actions). Validation contains one direct, six retimed and three assisted (2,681 actions). Generated suffixes account for 1,051 training and 329 validation steps. All 50 timed placements passed replay after search, 44 picked up by 225 and all picked up by 300. Median final offset was 3.54 mm and 15 ended more than 4 mm off center. An extra float32 tanh round trip reduced timed replay success to 40/50 in a [separate CPU check](../wiki/data/README.md#how-the-replays-were-produced).

**Training eligibility and scoring serve different purposes.** A verified approach or successful pickup can still teach useful actions in an episode that fails a placement check. For a future partial-data ablation, stop supervision before the failure, preserve causal history and exclude uncertain suffixes. Keep the original strict evaluation fixed and log support, release, offset and dwell separately. A brief alignment while airborne cannot qualify as a placement. Curated replay success also cannot serve as a collection or learned-policy success rate.

## Real data compatibility

**14 December follow-up.** The [real BC release](../wiki/data/real-bc.md) projects the original commands through the simulation target adapter. All 33,817 projected actions now round-trip. Changes above 0.0001 native units affected 217 Lift and 1,403 Stack frames, including slew corrections. Observations remain the original physical recordings. The table below describes the source data before projection.

The local LeRobot v3 tables share two 640 × 480 front/wrist streams, 30 Hz metadata and six joint names in the same order. Course video is AV1. Curated simulation video is H.264. The following read-only audit used **all** real and curated actions, before any future real-data split.

| Collection | Episodes | Actions | Gripper action range | Rejected by label bounds (episodes affected) | Excess adjacent changes / pairs |
|---|---:|---:|---:|---:|---:|
| Real Lift | 50 | 8,934 | 20.29–54.03 | 67 (2) | 64 / 8,884 |
| Curated Lift | 40 | 12,046 | 0.01–75.54 | 0 (0) | 0 / 12,006 |
| Real Stack | 100 | 24,883 | 19.97–59.35 | 953 (25) | 220 / 24,783 |
| Timed Stack | 50 | 14,188 | 0.01–100.00 | 0 (0) | 0 / 14,138 |

The out-of-range values involve elbow flexion and wrist flexion. For example, real Stack wrist targets reach 99.69° while the current upper bound is 94.99°. Slew counts use consecutive recorded targets in one episode with a 0.0001 numeric tolerance. They exclude the initial measurement-to-command transition. The two checks can overlap. They measure compatibility with **our current adapter**. They do not prove recording errors, identify the true follower limits or establish a gripper calibration.

The [simulation loader](../src/so101/data/lerobot_demos.py) expects simulation provenance and diagnostic sidecars. The [real reader](../src/so101/data/real_demos.py) handles the course recordings separately. A1 and A2 depend on a faithful previous issued target. If a target is changed while the recorded next image and state stay fixed, the resulting transition may be inconsistent.

<details>
<summary>Reproduce the bounds and step-size audit from the repository root</summary>

Use the project Python environment with the `lerobot-data` extra and both releases present. This checks the recorded actions only.

```sh
python - <<'PY'
from pathlib import Path
import duckdb
import numpy as np
from so101.actuator.targets import JointTargets
from so101.config import compose_run

limits = JointTargets(**compose_run("training").targets)
for task in ("lift", "stack"):
    for domain in ("lerobot-v3/real", "lerobot-v3-bc-v1/sim"):
        root = Path("dataset") / domain / task
        rows = duckdb.sql("""
            SELECT episode_index, action FROM read_parquet(?)
            ORDER BY episode_index, frame_index
        """, params=[str(root / "data/*/*.parquet")]).fetchall()
        episode = np.array([r[0] for r in rows])
        targets = np.array([r[1] for r in rows])
        rejected = []
        for i, action in enumerate(targets):
            try:
                limits.label(action)
            except ValueError:
                rejected.append(episode[i])
        same = episode[1:] == episode[:-1]
        delta = np.abs(np.diff(targets, axis=0))[same]
        excess = (delta > limits.slew.astype(float) + 1e-4).any(axis=1)
        print(root, len(rows), len(rejected), len(set(rejected)), excess.sum(), len(delta))
PY
```

</details>

## Proposed mixed-data comparison

The original design below informed the [implemented protocol](mixed-bc-plan.md). The protocol adds a 50% real comparison and matched linear arm heads. The simulator scorer is unchanged.

1. **Keep the domains traceable.** Implement a separate real reader. Check decoding, camera identity and registration, frame timing, action versus follower state lag, joint units, signs and zeros, requested versus issued commands, grip aperture and reset history. Review terminal video for usable phases. The real tables alone cannot certify three-second holds or 5 mm placements. Mask missing auxiliary labels. If action correspondence remains uncertain, use suitable images for a separate visual pretraining experiment.
2. **Freeze splits first.** Retain simulation split 42 including rejected parents. Hold out complete real sessions or related episode groups, targeting 20% per task. Fit transforms on training data only. Keep real validation separate. Preserve masks for partial trajectories, exclude incompatible transitions and any windows requiring unavailable history, and report how much data remains per phase.
3. **Isolate the effect of mixing.** For each task train matched current-code controls on simulation only, then try 75% simulation / 25% verified real windows. This ratio is a starting hypothesis. Use A0 for Lift and A1 for Stack, holding augmentation, sampling within domains, optimizer updates, seed, execution and evaluation resets fixed. Avoid a raw frame pool that would give longer trajectories more influence. If promising, compare against real-only and real pretraining followed by simulation fine-tuning at the same total budget.
4. **Decide on outcomes.** Report per-domain held-out action errors alongside paired simulation pickup, Lift height, optional hold and strict Stack placement. Check for regressions in approach and release, then repeat with training seeds 43 and 44. Claim physical improvement only after actual hardware trials. Report any active simulation corrections separately from course recordings.
