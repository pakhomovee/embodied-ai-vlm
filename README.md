# SO-101 DAgger

The [multitask policy](wiki/policy/multitask.md) handles Lift, Stack and two-arm Sort. It uses four synchronized RGB and joint observations, predicts 30 actions and executes five before replanning. The earlier Lift-only experiments are documented below.

- [Test the published checkpoint or resume training](wiki/training/multitask-handoff.md)
- [Download round 20 from Hugging Face](https://huggingface.co/StanleyYang/so101-multitask-dagger-mt01/tree/round-20)
- [MT-01 physical Lift trials and TA equipment plan](wiki/equipment_overview.md)
- [Training schedule and recovery sampling](wiki/training/multitask-training.md)
- [Validation history with separate scoring rules](experiments/multitask/validation.csv)

## Setup

Use Python 3.12, a working SAPIEN Vulkan renderer and CUDA for the streamed A1 run. Start at the repository root. The first BC run loads pretrained ResNet-18 weights.

```bash
uv sync --locked --extra training
export PATH="$PWD/.venv/bin:$PATH"
export PYTHONPATH="$PWD:$PWD/src"
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
python -m unittest discover -s tests
```

## Lift success and teacher control

The [Lift hold environment](configs/lift_hold_env.yaml) checks every physics tick at 240 Hz. During one continuous three-second window the jaws must maintain a grasp and the cube’s lowest point must remain at least 5 cm above the table. The center must stay within 3 mm and the orientation within 3° of the pose at the start of that window. The [scorer](src/so101/simulator/lift_env.py) tracks overlapping starts and logs speeds for diagnostics. The deadline is 1,350 commands at 30 Hz (45 seconds).

By default, V6 opens toward 46% and closes toward 17%, moving the closing target by at most four percentage points per command. Once the jaws grasp the cube, the arm finishes closing before lifting. The arm keeps the pickup grip through the first centimeter of lift. Above that clearance, the [gripper controller](src/so101/actuator/gripper.py) updates every third command. It targets four percentage points below measured opening, with a 12% floor and at most 1.5 points of easing per update. A lost grasp returns control to the approach routine. This uses the live state and simulation clock so replayed DAgger branches need no private timer.

Use a fresh run directory for V6. Historical V4 scores used a different hold rule. To compare the controllers under the current rule, run these checks from the repository root.

```bash
python scripts/check_lift_noise.py --version 4 5 6 --seed-start 1960000 --episodes 100 --sigma 0 1 2 --stop-at-hold --workers 12 --output runs/lift-v6/paired.json
python scripts/evaluate_lift_expert.py --version 6 --seed-start 1970000 --episodes 50 --force-release --workers 6 --output runs/lift-v6/release.json
```

## Stack and Sort experts

By default, the [placement experts](src/so101/expert/placement.py) use the same jaw feedback introduced in V5 on each active arm. They restrict transport targets to 17–24% so a fresh controller can distinguish pressure adjustments from a release. The 55% release target moves the commanded opening past 25% in one step. The simulator clock sets the feedback cadence and the initial clearance period.

- [Stack](src/so101/simulator/stack_env.py) uses the right arm to place red on green. Center offset is recorded for diagnostics. Any stable, supported placement counts after release.
- [Sort](src/so101/simulator/sort_env.py) uses both arms. The default setup sends red to the right zone and green to the left. Both cubes must be fully inside their assigned zones, released, supported by the table and stable together for 0.5 seconds. Carry history is recorded for diagnostics and expert coordination only. Commands contain the six left-arm targets followed by the six right-arm targets.

[Stack](configs/stack_env.yaml) and [Sort](configs/sort_env.yaml) each allow 1,350 commands at 30 Hz (45 seconds). In Sort, both arms receive a command on every tick. After nine startup commands the right arm approaches red. The left arm aligns pan and wrist roll while parked. It can approach green when the simulator records 10 mm of horizontal red transport, the red center rises above 68 mm, or the first arm finishes placing red without a recorded carry. A right-arm regrasp can send the waiting arm back to park. Each arm independently selects park, approach, descend, close, raise, carry, lower, release, retreat or done from the live state.

Stack V7 aims for the center but opens when red is already supported and its projected center stays on green. It backs away as red settles and retries if red falls back onto the table. After five seconds it can also release from a short distance above green when the predicted landing has enough edge clearance. If an overhead target exceeds joint limits, the planner tries a lower waypoint. For a blocked pickup near the base, it tries alternate approach angles on an eight-second schedule. The clock is measured from episode reset so a fresh DAgger query needs no private retry counter. See the [Stack V7 checks](experiments/stack-v7.md).

Both tasks require a released, supported placement for half a second. To [check restarts](scripts/check_expert_restarts.py), run the following from the repository root.

```bash
python scripts/check_expert_restarts.py --tasks stack sort --episodes 100 --seed-start 2000000 --sigma 0 1 --workers 12 --chunk-episodes 1 --output runs/stack-v7/restarts.json
```

Each seed runs twice with the same perturbations. The second run constructs a fresh expert every five commands, retaining the simulator and last applied command. The check compares proposals, applied targets, phases, episode length and outcome exactly. It also replays prefixes on the first seed of each condition and compares the overlapping 25 steps and masks of independently generated 30-step label chunks. The [placement evaluator](scripts/evaluate_placement_experts.py) records phase transitions and retries. The streamed training recipe below remains specific to Lift.

## Binary gripper validation

Pass `binary_gripper=True` to `LiftExpert`, `StackExpert` or `SortExpert` to use the [shared decoder](src/so101/actuator/gripper.py). After `act`, `expert.close_intents[side]` provides the one-bit label. The expert still chooses timing from simulator geometry and contacts. The decoder receives only that bit, the last applied jaw target, measured jaw opening and command index. The default jaw feedback remains available. Stack and Sort use planner V7 with either gripper mode. Lift uses V6. See the [paired evaluation](experiments/binary-gripper.md).

## Robust execution under joint errors

All three planners share a [pickup check](src/so101/expert/pickup.py). When a cube is between the fingers they accept up to 7° of maximum joint error on entry to closure and 13° during closure. They steer back onto the descent path after small disturbances and withdraw if the fixed jaw is blocked above the cube. Lift counteracts loaded elbow deviations during the hold. Stack and Sort can turn the hand around for a shorter regrasp. Sort prepositions the waiting arm, keeps the hand clear when the elbow lags and yields the shared pickup area again after a dropped cube. See the [noise sweep and feedback comparison](experiments/expert-robustness.md).

For noisy execution use the [feedback loop](scripts/check_expert_robustness.py) with one [JointTrim](src/so101/actuator/trim.py) per episode. Each step calls `teacher.act(env, previous)`, then `trim.command(nominal, previous)`. After execution call `trim.observe(previous, issued, applied)` before replacing `previous` with `applied`. The bias estimate uses completed commands and accounts for clipping at joint and slew limits. This requires the final applied target, which differs from measured joint position during motion. Preserve the actuator estimate across planner restarts. Replaying the issued and applied command pairs reconstructs it. Unperturbed BC and DAgger teacher queries use the planner directly.

The [robustness benchmark](scripts/check_expert_robustness.py) takes repeated `--level B S` pairs in degrees. Each of the five arm joints independently gets a fixed sign times B for the episode and a fresh Gaussian draw with standard deviation S per command. Errors are added after compensation and before enforcing the original actuator limits. Both Sort arms are disturbed. Gripper percentages are unchanged. Noise continues through hold, release and dwell. The benchmark rebuilds the planner every five commands. Add `--verify-restarts` to compare every proposal and phase with a continuously running planner. Use `--no-trim` to measure the geometry controller alone.

```bash
python scripts/check_expert_robustness.py --episodes 100 --seed-start 2800000 --workers 12 \
  --level 2.2 0.55 --level 2 0.5 --level 1.75 0.55 --level 1.5 0.5 --level 0 0.8 --level 2.3 0 --output runs/robust/final.json
```

## Streamed DAgger sampling

The [shared collector](src/so101/trainer/streamed.py) supports Lift, Stack and Sort. It shortlists up to 28 decisions per episode using live phase recommendations, then selects up to 20 using all phases in the first five commands of each replayed expert correction. This captures short releases between replans. Recovery gets explicit priority and Sort tracks each arm independently. See the [selection rules, student interface and coverage report](wiki/training/streamed-sampling.md). The A1 training commands below use this sampler for Lift.

## Reproduce the Lift run

Use a new directory under `runs/` for each independent experiment. All commands below run in that directory. The generator stores the two resized camera views losslessly alongside applied commands, measured joints and phase names. The student receives no phase labels as input.

```bash
mkdir runs/lift-a1
cd runs/lift-a1
python -m scripts.lift_dagger.generate --workers 6
python -m scripts.lift_dagger.train_stream
python -u -m scripts.lift_dagger.aggregate > dagger.log 2>&1
python -u -m scripts.lift_dagger.aggregate --extend > dagger-10.log 2>&1
```

BC can start while generation is running. It waits for successive blocks of 20 complete episodes. One phase-balanced epoch trains A1 with batches of 32. Each of the first five DAgger rounds collects 100 autonomous rollouts, samples up to 20 decisions per rollout, and trains for 250 AdamW updates with a frozen encoder. Each batch combines 24 original examples with eight corrections drawn from all rounds so far.

The extension restores the round 5 actor, optimizer and previous correction files. Rounds 6–10 revisit the same five groups of 200 BC demonstrations with fresh sampling. Run the same command again to resume an interrupted stage in its original directory. Keep the data, manifests and optimizer checkpoints together. The actor alone suffices for inference.

| Purpose | Reset seeds |
|---|---|
| Successful BC demonstrations | 1200000–1200999 |
| Offline validation | 1201000–1201099 |
| Autonomous validation and checkpoint selection | 1300000–1300099 |
| DAgger training | 1400000–1400999 |
| BC versus the first selected checkpoint | 1500000–1500299 |
| Round 5 versus the extension selection | 1600000–1600299 |

The generator retries an unsuccessful demonstration at an offset of 10,000 seeds. The manifest records the accepted seed. Autonomous success requires a stable three-second hold by action 1,350. The selected checkpoints are `dagger/best.pt` and `dagger/best-10.pt`. Each round also retains its own `actor.pt` and `optimizer.pt`. The extension preserves the original test results.

After BC validation, open the monitor from a second shell with the same exported paths and run directory. Visit [the local dashboard](http://127.0.0.1:8787/).

```bash
uv run --no-project --with matplotlib python -m scripts.lift_dagger.dashboard
```

## Architectures and other starting checkpoints

The [model index](experiments/README.md) links each variant to its design notes, results and [training commands](wiki/training/runbook.md). The [architecture study](wiki/training/bc-study.md) describes the shared backbone, action representations and supervision. [BC training](scripts/train_bc.py) and [architecture comparisons](scripts/run_bc_study.py) retain the single-step RGB actor, A0–A3 and hybrid chunk actors, deterministic and variational ACT, and optional auxiliary heads. The [mixed study](scripts/run_mixed_bc.py) covers the linear absolute and measured-relative heads, including Lift and Stack evaluation. The [policy module](src/so101/policy/actor.py) also loads residual checkpoints.

A1 uses 192 × 144 front and wrist images five commands apart, both joint measurements and the last issued command. It predicts 30 absolute actions and executes five at a time. The streamed run above uses this specific architecture. For a queued Lift chunk policy trained on prepared LeRobot data, use the separate [manifest-based DAgger trainer](wiki/training/dagger.md). Its data format, schedule and sampling differ from the streamed recipe.
