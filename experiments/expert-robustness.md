# V6 expert robustness in simulation

**Historical deadline.** These V6 measurements used 360 Sort commands (12 seconds). The current [Sort configuration](../configs/sort_env.yaml) allows 1,350 commands (45 seconds). For comparison, score only successes by step 360. See the [binary gripper evaluation](binary-gripper.md) for both deadlines.

The test perturbs every command from the start of the episode through the final hold or placement dwell. B is the magnitude of a constant target offset, with an independent random sign on each joint and arm. S is the standard deviation of independent zero-mean Gaussian errors sampled per joint and command. Both values are in degrees. All five arm joints are affected. The gripper uses percentage points and receives no disturbance.

The [benchmark](../scripts/check_expert_robustness.py) adds both errors after the expert and [actuator compensation](../src/so101/actuator/trim.py), before normal joint limits and slew limits. These limits can reduce the realized errors. The controller receives no noise draws or noise parameters. It estimates bias from issued and applied target pairs after each step. The simulation reports applied targets separately from measured joint angles.

## Held-out runs

Each entry counts successes in 100 episodes on seeds 2,800,000–2,800,099. The same seeds, bias signs and underlying Gaussian draws are reused across levels. The planner restarts every five steps, keeping the physical scene, last command and actuator calibration. The environment, success thresholds and time limits are unchanged. An error-free sample cannot guarantee future success. Gaussian errors are unbounded and the effects of slew clipping depend on direction.

| B (°) | S (°) | Lift | Stack | Sort |
|---:|---:|---:|---:|---:|
| 0 | 0.8 | 100 | 100 | 100 |
| 2.3 | 0 | 100 | 100 | 100 |
| 1.5 | 0.5 | 100 | 100 | 100 |
| 1.75 | 0.55 | 100 | 100 | 100 |
| 2 | 0.5 | 100 | 100 | 100 |
| 2.2 | 0.55 | 100 | 100 | 100 |

## Higher disturbances

This follow-up uses the first 50 seeds of the same block. Each entry counts successes out of 50. These trials probe the sensitivity to the choice of operating point.

| B (°) | S (°) | Lift | Stack | Sort |
|---:|---:|---:|---:|---:|
| 0 | 0.9 | 49 | 50 | 50 |
| 2.5 | 0 | 50 | 50 | 45 |
| 2 | 0.65 | 48 | 50 | 50 |
| 2.4 | 0.55 | 50 | 50 | 50 |

## Checking the boundary

I extended the 2.4° plus 0.55° test through the other 50 seeds and tested 2.3° plus 0.60° on all 100. The first row below includes the 50 trials shown above. Both rows show successes out of 100.

| B (°) | S (°) | Lift | Stack | Sort |
|---:|---:|---:|---:|---:|
| 2.4 | 0.55 | 100 | 100 | 98 |
| 2.3 | 0.60 | 98 | 99 | 100 |

At 2° plus 0.65°, both Lift misses reached the hold phase but stopped short of the required 720 consecutive physics ticks. At 2.5° fixed bias, Sort ran out of time during or just after the second release in five episodes. The 3° per-command limit on pan and wrist motion leaves only 0.5° of travel per step against a 2.5° bias on those joints.

## Causal feedback and restarts

These paired runs use seeds 2,700,000–2,700,019. Each entry counts successes in 20 episodes. With compensation enabled the checker also compares the uninterrupted planner with a fresh one every five steps on the same live states. The actuator keeps its estimate across these planner restarts.

| Compensation | B (°) | S (°) | Lift | Stack | Sort |
|---|---:|---:|---:|---:|---:|
| On | 0 | 0 | 20 | 20 | 20 |
| On | 1.5 | 0.5 | 20 | 20 | 20 |
| Off | 1.5 | 0.5 | 10 | 0 | 0 |
| On | 2 | 0.5 | 20 | 20 | 20 |
| Off | 2 | 0.5 | 0 | 0 | 0 |

All 31,612 planner proposals and phases matched exactly. The calibration uses only completed commands from the current episode. A deployment with only joint encoders would need a separate estimate of the applied targets.

## Reproduction

Run from the repository root after [setup](../README.md#setup). Each output includes individual episode outcomes, phase transitions, offset estimates and the root mean square applied command error relative to the issued target.

```bash
python scripts/check_expert_robustness.py --episodes 100 --seed-start 2800000 --workers 18 --level 2.2 0.55 --level 2 0.5 --level 1.75 0.55 --level 1.5 0.5 --level 0 0.8 --level 2.3 0 --output runs/robust/final.json
python scripts/check_expert_robustness.py --episodes 50 --seed-start 2800000 --workers 16 --level 2.4 0.55 --level 2 0.65 --level 0 0.9 --level 2.5 0 --output runs/robust/stress.json
python scripts/check_expert_robustness.py --episodes 50 --seed-start 2800050 --workers 12 --level 2.4 0.55 --output runs/robust/extension.json
python scripts/check_expert_robustness.py --episodes 100 --seed-start 2800000 --workers 12 --level 2.3 0.6 --output runs/robust/frontier.json
python scripts/check_expert_robustness.py --episodes 20 --seed-start 2700000 --workers 6 --verify-restarts --level 0 0 --level 2 0.5 --level 1.5 0.5 --output runs/robust/restarted.json
python scripts/check_expert_robustness.py --episodes 20 --seed-start 2700000 --workers 6 --no-trim --level 2 0.5 --level 1.5 0.5 --output runs/robust/no-trim.json
```
