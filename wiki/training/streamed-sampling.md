# Streamed DAgger sampling

The [collector](../../src/so101/trainer/streamed.py) accepts Lift, Stack and Sort students. The [A1 run](../../scripts/lift_dagger/aggregate.py) uses it automatically for Lift. The separate [manifest trainer](dagger.md) has its own sampling schedule.

## Which corrections get saved?

The student drives the entire episode. Every five commands it receives RGB and joints and issues a new plan. At each visited state the task expert records the phase it would recommend. This annotation never changes the student's command.

The [sampler](../../src/so101/expert/sampling.py) first shortlists **up to 28 decisions** from the live recommendations. It groups the recommendations into five-command blocks, prioritizes rare phases and recoveries for each arm, and spreads candidates over the episode. Only shortlisted RGB and joint histories are sent to a worker. A reversal on the student path belongs to the next actionable decision.

The [worker](../../src/so101/expert/branches.py) replays the student trajectory with the scorer once, checks each decision state, and saves the scorer state at shortlisted steps. For each candidate it resets a physics-only scene, repeats all prefix commands with all physics substeps, restores the scorer and checks the physical state again. This preserves the contact history. It checks the first expert command and phase against the live recording, then uses the **first five valid expert actions** from each independent 30-command continuation for final selection. The other 25 actions still contribute to the supervised loss.

The eight extra candidates give the sampler room to choose among actual expert futures. A short event that occurs only in an unqueried teacher future can be missed. Pass `candidate_budget=None` to `gather_policy` for the original exhaustive reference path, or set a larger integer to increase coverage. For an episode with at most 28 decisions the default queries every decision.

For example, on Stack seed 3100001 with the binary expert driving a replay, the correction at step 105 contained `lower, release, release, release, retreat`. A first-command label would say only `lower`. The sampler credits all three phases and gives priority to the entry into release.

Selection uses the episode seed and returns up to 20 unique decisions in time order. It prioritizes recovery, then one example of each listed phase per arm, preferring windows that enter the phase. It spreads remaining examples over time, fills phase targets where possible and draws any spare examples uniformly without replacement. Targets are best effort. One example can satisfy multiple targets.

| Task | Phase targets per active arm | Recovery priority | Time bins |
|---|---|---|---|
| Lift | 2 close, 3 descend, 4 lift, 3 hold. Aim for 5 distinct descend or close windows combined. | 8 | 8 |
| Stack | 2 release, 2 close, 3 lower, 2 carry, 1 each of raise, retreat and descend | 8 | 6 |
| Sort | 1 each of release, close, lower, carry, raise, retreat and descend | 4 per arm | 4 |

Recovery tags describe changes in the expert's recommendation. They are heuristics, so a `drop` tag alone cannot prove loss of physical contact. The sampler gives priority to returning to pickup after closing (`miss`), returning to pickup from transport or holding (`drop`), and restarting pickup after placement (`regrasp`). It also covers rebuilding jaw pressure (`reclose`) and backing out to adjust alignment (`realign`). Ordinary release, retreat and parking do not trigger a retry.

A reversal along the student path is assigned to the next decision at or after that event. If the episode ends first, no later student correction exists. A reversal inside an expert's first five commands is assigned to that branch. The collector compares adjacent actions only within a trajectory. Sort tracks both arms separately throughout.

## Collect a round

Call the shared entry point from a Python script with a multiprocessing main guard. Supply a compatible student and use a fresh folder for each round and checkpoint.

```python
from so101.trainer.streamed import gather_policy

if __name__ == "__main__":
    files = gather_policy(
        policy, "runs/sort/round-1", range(1400000, 1400100), workers=6,
        task="sort", binary_gripper=True, candidate_budget=28,
    )
```

The policy exposes `device` and `predict_chunk(batch)`. The collector calls `reset()` when available. For a single arm the batch contains `rgb[1,2,2,3,144,192]` and `joints[1,3,6]`. Sort uses three views (front, left wrist, right wrist) and 12 joint values (left then right). Return normalized absolute targets shaped `[1,H,6]` or for Sort `[1,H,12]` or `[1,H,2,6]`, with H at least five. The existing A1 Lift actor is single-arm. The binary option chooses the teacher controller. A policy predicting binary grip must decode its output before returning normalized targets.

Each round writes `coverage.json` with available and selected decision counts by arm, phase and recovery type. Phase availability counts only actual teacher branches. Recovery tags include the entire live path and the replayed branches. The `inside_only` counts identify windows where the phase first appears after command one.

In the episode NPZ, `steps // 5` indexes the selected rows in `all_phase_windows` and `all_recovery`. The Boolean `replayed` marks which decisions have independent teacher futures. Unqueried rows in `all_phase_windows` are empty. The archive includes the per-command recommendations on student states in `student_phases`, selected teacher trajectories in `chunk_phases` and `close_intents`, and a validity `mask` for terminal padding. Legacy `phases` and `all_phases` describe the first command for error reporting. Only RGB and joints enter the student.

Sampler version 3 checks the candidate budget, teacher version, binary mode, seed and task before reusing files. The archive encodes exhaustive mode as budget zero. Use a new round folder when changing these settings.
