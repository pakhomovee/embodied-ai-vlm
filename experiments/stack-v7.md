# Stack V7

[Stack V7](../src/so101/expert/placement.py) keeps the centered approach as its first choice. When red touches the upper face of green, the planner projects the red center two command intervals ahead using relative horizontal velocity. A slow, supported cube can be released anywhere the projected and current centers remain inside that face. A moving cube needs more clearance. The planner opens the jaws before withdrawing and leaves a released stack alone while it settles. A fall back to the table reactivates pickup.

The [scorer](../src/so101/simulator/stack_env.py) still requires a previous grasp, release, red supported above green, green supported on the table, and low linear and angular speeds for 0.5 seconds. The horizontal center distance is diagnostic. The tests use the same 1,350-command environment for both planners.

## Using the longer episode

- After five seconds of episode time the planner also permits a short drop from less than 10 mm above the nominal resting height, with 7 mm to spare on each side of the predicted landing. The original precise release remains available.
- If the desired overhead pose exceeds joint limits, the planner checks lower waypoints during pickup and transport.
- Near the base, a dropped cube can leave the elbow blocked. After eight seconds the expert cycles through alternative pickup orientations every eight seconds. It keeps the aligned face pair near contact. These decisions use the simulator clock and current geometry so five-command restarts need no recovery history.

## Paired simulations

Each row reuses seeds 3650000–3650099 with the same disturbance draws for the previous Stack V6 planner and V7. These 100 seeds were separate from the development seeds. Each episode used [joint trim](../src/so101/actuator/trim.py), five-command restarts, and the full scoring rules. Noise affects the five arm targets. Bias is a fixed signed error per joint, and σ is the per-command Gaussian standard deviation. The binary mode uses [jaw feedback](../src/so101/actuator/gripper.py) for both planners. The default mode uses the original placement gripper. For V7 all proposals and phases were checked against an uninterrupted planner.

| Gripper | Bias | σ | V6 successes | V7 successes | Median commands V6 → V7 | V7 successes after 390 | V7 successes beyond 5 mm |
|---|---:|---:|---:|---:|---:|---:|---:|
| Binary | 0° | 0° | 100 | 100 | 113 → 113 | 0 | 0 |
| Binary | 2.2° | 0.55° | 100 | 100 | 143 → 143 | 0 | 9 |
| Binary | 0° | 2.5° | 100 | 100 | 218.5 → 189.5 | 10 | 50 |
| Binary | 0° | 3° | 99 | 100 | 346 → 241.5 | 21 | 56 |
| Default | 0° | 2.5° | 98 | 100 | 224 → 188 | 9 | 65 |

The 3° binary run finished 79 of 100 episodes by command 390, up from 61. The longest successful V7 episode took 1,148 commands. A separate development run at 3° finished 99 of 100 episodes. Seed 3610034 started its last release at command 1,345, leaving too little time for 15 commands of stable dwell. These are finite simulation samples. Student success remains unmeasured.

To repeat the V7 runs from the repository root, use the [robustness checker](../scripts/check_expert_robustness.py).

```bash
python scripts/check_expert_robustness.py --tasks stack --seed-start 3650000 \
  --episodes 100 --workers 12 --binary-gripper --verify-restarts \
  --level 0 0 --level 2.2 0.55 --level 0 2.5 --level 0 3 \
  --output runs/stack-v7/binary.json
python scripts/check_expert_robustness.py --tasks stack --seed-start 3650000 \
  --episodes 100 --workers 12 --verify-restarts --level 0 2.5 \
  --output runs/stack-v7/default.json
```
