# Scripted controllers: Lift, Stack and Sort

Branch `luca/ta-sim-scripted` (on `codex/ta-simulator-fix`). A non-learned controller for all three benchmark tasks,
built from reusable skills (pick, lift and hold, carry, place, re-centre, hand over). It
plans top-down or tilted grasps with inverse kinematics on the SO-101 URDF and sends the
usual console targets (five joint angles in degrees, then gripper opening in percent),
every command passing through the shared `JointTargets` adapter like the operator recorder.

The skills see the scene through one of two **worlds**, which decides what the controller
is allowed to count for:

| World | Knows the cubes from | Course use |
|---|---|---|
| `SimWorld` (`--perception sim`) | simulator object poses and contacts | **Trajectory collection** (1 point per task above 50%), demonstrations for BC, task validation. Not a deployable policy. |
| `CameraWorld` (`--perception camera`) | the front camera, joint state and fixed station calibration only | **Deployable policy** ("vision-based control or a hybrid" is allowed). Runs on the course console via `scripts/scripted_eval.py`. |

[Evaluation rules](../evaluation/README.md) · [Project announcement §4.4](../../guidance/2024389004_GG_1794129563920154830d6ae-fc67-46f5-a484-f0b711bd359c%281%29.pdf)

## Results

Held-out test seeds from 500000, with the presets used for the BC/PPO comparison
(`lift_hold_env` with the 3-second hold and `stack_env`, 390 actions; `sort_env`, 360
actions). Wilson 95% intervals in brackets. Measured on main at f2fb35e.

| Task | Simulator poses (collection), 100 seeds | Camera only (deployable), 30 seeds |
|---|---:|---:|
| Lift (3 s hold) | 96/100 (0.90–0.98) | 28/30 (0.79–0.98) |
| Stack | 96/100 (0.90–0.98) | 22/30 (0.56–0.86) |
| Sort (two arms) | 79/100 (0.70–0.86) | 25/30 (0.66–0.93) |

### On the calibrated TA simulator (`setup=ta_fixed`)

Same presets, horizons and success rules as main (Lift: 3 s hold; Stack: red within 5 mm
of green's centre and stable, 390 actions; Sort: both cubes in their zones, 360 actions),
with the [TA profile](../simulation/ta-fixed.md) as an environment override. The
controller reads the fitted joint zeros (`arm.ta.<side>.joint_delta_deg`), base shifts
(`root_delta_world_mm`) and jaw range (`lower_pct`) from the same config as the
simulator. Without them it scored 0/4 on Lift. `scripts/scripted_eval.py` now plans with
`ta_fixed` by default, since it is fitted to the real station (`SO101_SETUP=track1` for
the nominal one).

| Task | Simulator poses, 30 seeds | Camera only (deployable) |
|---|---:|---:|
| Lift (3 s hold) | 30/30 (0.89–1.00) | 19/20 before the last changes; re-measuring |
| Stack | 26/30 before the last changes | 16/20 (seeds 500000–19); **23/30 (0.59–0.88) on fresh seeds 500020–49** |
| Sort (two arms) | 26/30 before the last changes | 18/20 (0.70–0.97) |

```sh
uv run --locked python -m scripts.run_scripted --task stack --episodes 30 --seed-start 500020 \
    --perception camera --env-override setup=ta_fixed
```

What it took, each a property of the station rather than a tuned constant:

- **Joint stops.** The fitted elbow zero (about −11° on the right arm) puts the wrist flex
  near its stop in parts of the far zone. Grasp yaws are chosen so the same grip also
  reaches the place point; a Sort destination is the nearest zone point a vertical tool
  reaches with room above; a straight-line move may switch IK solution or skip an
  unreachable waypoint (the end point must still be reached).
- **Where a held cube sits.** The squeeze pushes the cube against the fixed jaw, so its
  place between the jaws is fixed by the jaw geometry: 12 grasps per profile, spread under
  1 mm. The fitted TA jaws hold it 7 mm farther along the jaw axis than nominal
  (`HELD_OFFSETS` in `world.py`).
- **Grasp check.** Closed on air the TA jaws read their calibrated floor (18.4 % right,
  14.3 % left), not 0 %, and the jaw closes slowly while it pushes a cube it is losing. The
  check waits until the reading settles and compares it with the floor.
- **Green under the arm.** After the pick the arm hides part of green, and a new fit was
  about 6 mm off. The camera policy keeps its first clear view; any refresh needs at least
  90 % of that view's top-face pixels. A re-centre on an apparent error above 15 mm is
  treated as a misdetection instead of nudging the stack over.

Colour thresholds and the morphological close come from the real TA console frames. On
the first front frame of the TA Lift sample, the detected red cube is 2.6 mm from the
estimate in `experiments/records/ta-fixed-replays.csv` (episode 0), a separate method.

For reference, the first BC and PPO actors scored 1/100 and 0/100 (Lift), 0/100 and 0/100
(Stack) on the same seeds. [First run analysis](../first_bc_failure_analysis.md)

**Remaining failures.**
- *Lift:* the held cube keeps chattering in the jaws above the hold's 0.25 rad/s spin limit.
- *Stack:* red ends 5–10 mm off centre. Opening the jaws shifts it by about 4.5 mm on average
  (±4 mm), and the camera-only policy cannot re-check green's position once red covers it.
- *Sort:* mostly the 360-action limit. When a cube starts deep on the other arm's side, the
  other arm first hands it over, and the extra carry often runs out of time. Tilted grasps
  near the far edge (x ≈ 0.30–0.33 m) sometimes find no reachable continuation.

## Files

| Path | What |
|---|---|
| `src/so101/policy/scripted/kinematics.py` | NumPy forward and inverse kinematics on the URDF chain the simulator loads (no Pinocchio needed, so it runs on macOS); top-down and tilted grasp frames. |
| `src/so101/policy/scripted/expert.py` | The skills and the `LiftExpert`, `StackExpert` and `SortExpert` controllers. |
| `src/so101/policy/scripted/world.py` | `SimWorld` (privileged) and `CameraWorld` (deployable) scene interfaces. |
| `src/so101/policy/scripted/perception.py` | Front-camera cube detection: colour masks, lens model, silhouette fit. |
| `scripts/run_scripted.py` | Evaluate on seeds, or record demonstrations in the operator-recorder format. |
| `scripts/scripted_eval.py` | Course console entry point (`DummyPolicy`) for the camera-only policy, all three tasks. |
| `tests/test_scripted_expert.py` | Kinematics against the reference grasp and the `ta_fixed` offsets, sim-mode Lift/Stack/Sort, detection accuracy, camera-mode Lift. |
| `src/so101/data/demonstrations.py` | One-word change: the BC loader accepts demos with `source: scripted`. |

## Commands

```sh
# Success rate with simulator poses (collection); --no-images skips rendering
uv run --locked python scripts/run_scripted.py --task lift --episodes 100 --no-images
uv run --locked python scripts/run_scripted.py --task stack --episodes 100 --no-images
uv run --locked python scripts/run_scripted.py --task sort --episodes 100 --no-images

# Camera-only, deployable; --no-images renders the front frame only when the policy asks
uv run --locked python scripts/run_scripted.py --task stack --episodes 30 --perception camera --no-images

# Record demonstrations (source "scripted"); seeds from 100000, away from validation
# (300000+) and test (500000+). Failed recordings are deleted unless --keep-failures.
uv run --locked python scripts/run_scripted.py --task lift --episodes 200 --record-dir dataset/sim/lift
uv run --locked python scripts/run_scripted.py --task stack --episodes 200 --record-dir dataset/sim/stack
uv run --locked python scripts/run_scripted.py --task sort --episodes 200 --record-dir dataset/sim/sort

# Tests
uv run --locked python -m unittest tests.test_scripted_expert -v
```

Add `--env-override reset_profile=augmented` for the augmented appearance preset, and
`--output report.json` to save per-episode results. Recorded episodes (format 2, with pickup
timing) pass `so101.data.recording.replay`, and each target decodes exactly from its float32
BC label.

## How the skills work

- **Kinematics.** IK targets the URDF `gripper_frame_link` by damped least squares on the
  five arm joints. Forward kinematics matches SAPIEN's link poses to 0.0001 mm. Solutions
  outside the drive limits are rejected. The grasp centre's position in the tool frame
  (`GRASP_OFFSET`, 2.6 cm along the jaw axis, 4 mm down) comes from the verified seed-887
  reference grasp; the test checks it.
- **Grasps.** The three pitch joints are parallel, so a vertical tool can take any yaw
  through wrist roll. The controller tries the four yaws aligned with the cube's faces and
  picks a reachable one with the least wrist motion, keeping the jaws off a nearby cube.
  Beyond vertical reach it tilts the fingers 15–45° about the jaw axis. With five joints
  that needs the jaws across the arm's pan plane; the squeeze turns a misaligned cube (up to
  about 40°) into line. It grasps 6 mm above the cube's centre, which tilts it less.
- **Reach.** A vertical tool reaches a grasp-centre height of about 9 cm over most of the
  right zone but only 5.5–6.5 cm at its far edge (x ≈ 0.32 m). Hovers, lifts and carries are
  capped by a reachability search; Lift pulls the cube towards the base while rising.
- **Lift.** Open to 50%, hover, descend, close fully, verify the grasp (up to 3 attempts),
  lift to 8.8 cm, hold. If the cube chatters in the jaws, ease the grip to a few percent
  below the measured opening so the drive stops saturating.
- **Stack.** Pick red, carry it above green, correct the held cube's offset in a closed
  loop, lower until red presses 2 mm into green so a tilted grasp seats flat, release and
  back off. Then check red's position from the camera (or simulator) and, if it is more than
  3 mm off centre, re-grasp it, aim off by the shift the last release caused, and set it
  down again (up to twice).
- **Sort.** The right arm delivers red to the right zone and the left arm green to the left
  zone (the configured destinations). The arms take turns in the shared middle zone: the
  second starts once the first has lifted its cube. When an arm cannot reach its own cube
  at all, the other arm first relocates it to a hand-off spot both reach. Actions have 12
  values (left six, then right six).

## Camera-only policy (deployable)

Each step the controller receives exactly what the course console provides: RGB frames,
joint state and the prompt. It also uses fixed station calibration from `configs/`: the
front camera's intrinsics, five distortion coefficients and mount pose; the arm mounts; and
the zone rectangles. No simulator state is read.

- **Finding cubes.** HSV colour masks on the front frame. A first estimate comes from the
  lit top face, undistorted with the course lens model and intersected with the plane of the
  top face. A silhouette fit then refines position and yaw: it projects a 3 cm cube's eight
  corners through the lens model and adjusts the pose until the outline best overlaps the
  colour blob (with printed markings filled in). Against simulator truth over 160 cubes:
  median 1.2–1.4 mm, worst 4.9 mm; yaw median 0.5–0.7°.
- **Is the cube held?** The gripper's measured opening: about 0% when closed on air,
  25–30% around a cube.
- **Where is the held cube?** The gripper hides it from above (camera estimates were 9 mm
  off), so it comes from forward kinematics of the *measured* joints plus the cube's
  calibrated position between the jaws (`HELD_OFFSET`: 4 mm along the jaw axis, 2 mm down;
  std 1.5 mm over 108 simulated carries).
- **Stack check.** After the release the arm parks out of view, and the camera measures red
  on top of green (top face at 6 cm) to decide whether to re-centre.

`scripts/scripted_eval.py` picks the task from the prompt and handles Lift and Stack
(six values) and Sort (twelve). It was checked through the course's own
`PolicyFileAdapter` in simulation.

```sh
.venv/bin/python scripts/robot_console.py /path/to/embodied-ai-vlm/scripts/scripted_eval.py
```

## Before the real robot

The controller transfers as code; these calibrations need checking on the hardware.

1. **Arm kinematics.** Command IK poses above known table points (tape corners) and measure
   where the gripper ends up. More than ~5 mm off points to follower calibration or mount
   offsets (`mount_pose` in `world.py`, `configs/setup/track1.yaml`).
2. **Front camera.** Put cubes at measured spots and rotations and compare `detect()` with
   the truth. Errors that grow towards the image edge point to the mount pose or lens
   calibration in `configs/setup/track1.yaml`.
3. **Colours.** Tune `COLOURS` in `perception.py` on real frames under the lab lighting.
4. **Gripper.** Re-measure the opening that means "holding" (`HELD_PCT`) and the held-cube
   offset (`HELD_OFFSET`) with a real cube; check that a fully closed command holds during the
   lift. The simulator's gripper force and friction are unmeasured.
5. **Open-loop test.** Run the Lift skills with a hand-measured cube position before relying
   on detection end to end.

## Known limits and next steps

- `--perception sim` reads privileged state: use it for collection and demonstrations only.
- Recorded actions are the expert's clean targets. Small action noise while recording (DART)
  would give BC recovery examples.
- Stack (camera): re-detect green before releasing red, e.g. from the wrist camera, to remove
  the error from green's remembered position.
- Sort: a faster hand-off, or both arms working at once when the cubes are far apart.
- A language-model planner that chooses skills from the prompt ("Code as Policies") fits on
  top of these skills and suits the self-defined task (instruction following, dual-arm).
