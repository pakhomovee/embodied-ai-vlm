# Binary gripper validation

The same [decoder](../src/so101/actuator/gripper.py) serves all tasks and both arms. The expert supplies one CLOSE bit per arm. OPEN is used during approach, descent, release, retreat and after placement. CLOSE is used while parked, closing, lifting, carrying, lowering and holding. A parked arm keeps its jaws compact so it leaves room for the other arm.

At 30 Hz OPEN increases the jaw target by up to 10 percentage points toward 46%. From 46%, sustained CLOSE commands 43, 40, 37, 34, 31, 28, 25 and then 17%. Every third tick during regulation the controller targets four points below the measured jaw opening, bounded to 17–24% with at most 1.5 points of easing. It uses only the bit, previous applied jaw target, jaw encoder and command clock. [Tests](../tests/test_binary_gripper.py) reconstruct the jaw commands with a fresh decoder at every step.

The scripted planner still uses privileged scene state to choose the bit and the arm motion. The gripper test evaluates expert timing in simulation. Learned timing and real hardware remain untested. The original controller is the default. Enable this path with `binary_gripper=True` on the V6 experts and read `expert.close_intents[side]` after each call to `act`. The existing BC training data format still stores continuous targets.

## Paired runs

Each cell shows successes in 100 episodes as original / binary. Both runs start from the same seed and use the same per-joint bias signs and noise draws. Bias B and Gaussian standard deviation S are in degrees on the five arm joints. The [feedback setup](expert-robustness.md) stays the same for both controllers. Clean tests disable arm compensation. Noise continues during hold and release.

| Seed start | B | S | Lift | Stack | Sort | Binary Sort by 12 s |
|---:|---:|---:|---:|---:|---:|---:|
| 3100000 | 0 | 0 | 100 / 100 | 100 / 100 | 100 / 100 | 100 |
| 2800000 | 0 | 0.8 | 100 / 100 | 100 / 100 | 100 / 100 | 100 |
| 2800000 | 1.5 | 0.5 | 100 / 100 | 100 / 100 | 100 / 100 | 100 |
| 2800000 | 1.75 | 0.55 | 100 / 100 | 100 / 100 | 100 / 100 | 100 |
| 2800000 | 2 | 0.5 | 100 / 100 | 100 / 100 | 100 / 100 | 100 |
| 2800000 | 2.2 | 0.55 | 100 / 100 | 100 / 100 | 100 / 100 | 100 |
| 2800000 | 2.3 | 0 | 100 / 100 | 100 / 100 | 100 / 100 | 99 |
| 3200000 | 2.2 | 0.55 | 100 / 100 | 100 / 100 | 100 / 100 | 100 |

The 2,800,000 block was used during development and the original controller ran with the old 12-second Sort timeout. The 3,200,000 block is the fresh noisy comparison under the new 45-second Sort timeout for both controllers. The last column also scores the binary runs at the old cutoff. Lift and Stack deadlines are unchanged.

## Coordination and restart checks

In both sets of 100 clean Sort scenes the left arm began its approach before the right arm released red. In every case left-arm raising began after the right arm started releasing. This ordering is an observation. The left arm may start approaching as soon as red has been transported 10 mm horizontally or its center rises above 68 mm. It can yield the shared pickup area again during a right-arm retry.

The clean binary runs compared every phase and proposal from a fresh expert every five steps against an uninterrupted expert. All 50,523 decisions agreed.

## Reproduce

Run after the [repository setup](../README.md#setup). The original six-level reference is documented in the [V6 study](expert-robustness.md).

```bash
python scripts/check_expert_robustness.py --seed-start 3100000 --episodes 100 --level 0 0 --no-trim --workers 8 --output runs/binary/legacy-clean.json
python scripts/check_expert_robustness.py --seed-start 3100000 --episodes 100 --level 0 0 --no-trim --binary-gripper --verify-restarts --workers 7 --output runs/binary/final-clean.json
python scripts/check_expert_robustness.py --seed-start 2800000 --episodes 100 --level 2.2 0.55 --level 2 0.5 --level 1.75 0.55 --level 1.5 0.5 --level 0 0.8 --level 2.3 0 --binary-gripper --workers 17 --output runs/binary/final.json
python scripts/check_expert_robustness.py --seed-start 3200000 --episodes 100 --level 2.2 0.55 --workers 8 --output runs/binary/legacy-fresh.json
python scripts/check_expert_robustness.py --seed-start 3200000 --episodes 100 --level 2.2 0.55 --workers 8 --binary-gripper --output runs/binary/binary-fresh.json
```
