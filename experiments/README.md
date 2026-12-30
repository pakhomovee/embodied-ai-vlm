# SO-101 experiment register

The [motor-history DAgger experiment](dagger-motor-history/README.md) includes the [training design and round scores](dagger-motor-history/spec.md), a reproducible recipe and the [round 16 checkpoint](https://huggingface.co/StanleyYang/so101-multitask-dagger-motor-history/tree/round-16).

**Through 15 December 2026** · [Run registry](records/runs.csv) · [Learning curves](records/learning-curves.csv) · [Individual rollouts](records/episodes.csv) · [Demonstration parents](records/parents.csv)

Ten full GPU training runs have saved results, all with training seed 42. Eight used behaviour cloning (BC) on simulated demonstrations. Two fine-tuned the first BC actors with PPO. [Two reduced CPU checks](mixed-bc-plan.md#local-implementation-checks-on-14-december) have since used mixed real and simulated batches. The [MT-01 v2 bench check](mt01-console-v2.md) passed a supervised physical reset. The elbow fell after torque release in the next motion test. Physical Lift is paused.

**BC study recommendation.** Keep A0 as the Lift height baseline and A1 as the leading Stack pickup candidate. A1 made 28 timely Stack pickups, but never released red while supported on green after pickup. Complete the mixed study and its handoffs, then run [D0–D4](demonstration-recovery.md) to isolate the effect of failed attempts inside successful recordings.

**MT-01 transfer.** The [home setup and TA station checklist](mt01-home-to-ta.md) covers a separately trained DAgger checkpoint. The [wrist experiment](mt01-wrist.md) covers the calibrated USB lens, the single-arm adapter and its paired simulation tests. These results are separate from the BC and PPO runs.

## What ran

| Study | Question | Evidence and outcome |
|---|---|---|
| [Scene and physical checks](diagnostics.md#scene-and-physical-references) | Can the environment represent a successful trajectory? | Camera fit, renderer trials, scripted Lift, Stack and Sort, and the Linux Stack regression. |
| [First BC and PPO](single-command.md) | Can a one-command policy learn from the original operator trajectories? | Four GPU runs. Lift BC completed one hold. PPO lost that success. Neither Stack policy completed. |
| [Demonstration replay](demonstrations.md) | Which commands remain executable under the deployment adapter? | Lift height prefixes and simulated hold extensions, plus two Stack recoveries of the same parents. |
| [Chunk BC](chunk-bc.md) | Does the previous command help? Does predicting offsets improve execution? | Six GPU runs. A1 improved Stack pickup. A2 minimized offline error but rarely lifted in time. |
| [Diagnostics and small runs](diagnostics.md) | Do inference, scoring, training and replay behave consistently? | CPU smoke runs, one-demo fits, replay, execution sweeps, handoffs, camera swaps and spatial checks. |
| [Real and simulated data](mixed-bc-plan.md) | Does mixing help, and does predicting arm movement from measured pose help? | [Bounded real targets](../wiki/data/real-bc.md) prepared for 150 episodes. Reduced training, export and simulator checks passed. GPU comparisons pending. |
| [Demonstration recovery](demonstration-recovery.md) | Can we learn from successful grasps and placement corrections? | [90 audited episodes](records/grasp-attempts.csv). Ten earlier grasp losses per training split. [Off-center support](demonstration-recovery.md#stack-placement-corrections) in 19 of 40 Stack training episodes. D0–D4 passed reduced CPU checks on both tasks. Full GPU runs pending. |
| [Stable placement and shared pickup](stack-segmentation.md) | Should a stable off-center stack end supervision? Can we reuse new attempts and share acquisition? | D5 removes 777 commands in seven training parents. D6 locally adds six replay-verified clips. D7 pretrains on 71 acquisition prefixes and fine-tunes both tasks. Reduced CPU checks passed. GPU results pending. |
| [H0 · Official LeRobot ACT](h0-lerobot-act.md) | How well does the full upstream ACT recipe work on the same Lift and timed Stack demonstrations as A0–A2? | Branch `codex/H0`. Both tasks passed local training, export and simulator checks. The 100,000-update GPU runs and development scores are pending. |
| [Shampoo-cap transfer](cap-lift.md) | Can the same Lift policy pick up a household object in simulation and on the physical follower? | On the simulated cap the scripted teacher held 19/20. The existing cube-trained A0 checkpoint grasped 0/5. Forty verified demonstrations are ready. Cap-trained ACT and physical scores are pending. |

## Selected checkpoints

All entries are **counts out of 100 autonomous episodes per run**. Compare within a task and seed block. A dash means unavailable or inapplicable. The older reports did not record stable pickup.

| Evaluation block | Run | Selected epoch or update | Pickup by 300 | Lift 5 cm by 300 | Lift 3 s hold by 390 | Stack by 390 |
|---|---|---:|---:|---:|---:|---:|
| Historical test | Lift single BC | 12 | — | 3 | 1 | — |
| Historical test | Lift PPO | 5 | — | 0 | 0 | — |
| Historical test | Stack single BC | 8 | — | — | — | 0 |
| Historical test | Stack PPO | 5 | — | — | — | 0 |
| Development | Lift A0 | 20 | **13** | **11** | 1 | — |
| Development | Lift A1 | 5 | 8 | 4 | **3** | — |
| Development | Lift A2 | 15 | 0 | 0 | 0 | — |
| Development | Stack A0 | 20 | 13 | — | — | 0 |
| Development | Stack A1 | 15 | **28** | — | — | 0 |
| Development | Stack A2 | 20 | 2 | — | — | 0 |

**Lift.** The operator recordings ended at height. The course asks for a grasp and a rise of at least 5 cm. Our evaluator measures underside clearance and reports this by 300 commands (10 s). It separately scores a three-second stable hold by command 390 (13 s). The curated hold examples come from replaying the last target. [Lift data and scoring](demonstrations.md#lift)

**Stack.** The course asks for a centered, stable placement. Our scorer requires support, release, ≤5 mm horizontal offset and low motion together for 0.5 s. A stable pickup requires grasp and ≥2 cm underside clearance together for 0.5 s on either task. Pickup is an intermediate milestone. [Stack data and scoring](demonstrations.md#stack)

## Comparing studies

| Cohort | Code | Demonstrations | Closed-loop selection | Reported evaluation |
|---|---|---|---|---|
| Single BC and PPO | `7a22eeb` | `lerobot-v3/sim` for BC | 300000–300011 | 500000–500099 |
| A0, historical chunk BC | `d3fc170` | `lerobot-v3-bc-v1/sim` | 600000–600019 | 610000–610099 |
| A1 and A2 | `f763e73` | Same curated release | 600000–600019 | 610000–610099 |

The 1,000 rollout records reuse the same resets across policies within each block. They are paired observations. Selection resets were reused across training epochs. Development resets have informed design decisions. No three-seed repeat, independent confirmation (620000 block) or frozen test (700000 block) appears in the results. Full ACT training, targeted corrections, mixed-domain BC and further PPO remain open. The local ACT checks only exercised the implementation.

## Reproduce or extend

- [Mixed simulation and real BC plan](mixed-bc-plan.md) specifies six matched runs, masking of repaired commands and a separate test of arm targets relative to the measured pose.
- [Record definitions and source digests](records/README.md) identify the archived inputs, checkpoint hashes and missing fields. The register keeps compact numerical results in Git. Raw video, credentials, weights, dataset files and private run directories stay outside it.
- [Study design](../wiki/training/bc-study.md) · [GPU runbook](../wiki/training/runbook.md) · [Scoring protocol](../wiki/evaluation/README.md) · [Offline export](../wiki/training/progress.md). Use the recorded revision for a historical reproduction. Give any new study its own directory.
- For a new result, record the hypothesis, changed settings, run path, revision, release and parent split, training seed, effective execution settings, budget, selection rule and evaluation seeds. Add the selected checkpoint, per-seed outcomes and a short decision. Identify smoke checks, partial runs, expert prefixes and repeated checkpoint exports explicitly.
