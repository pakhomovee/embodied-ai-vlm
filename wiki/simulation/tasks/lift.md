# Lift

## Run or record an episode

Use the [renderer setup](../../../README.md#simulation-smoke-test) first. From the repository root, start the live recorder with a seed for reproducibility. Omit the seed for a fresh draw.

```sh
uv run --locked python scripts/record_lift.py --seed 7
```

The window opens paused with a large third-person view of the active arm and the cube. Use **[** and **]** to orbit in 15-degree steps and **+** and **−** to zoom, even while paused. The jaw close-up follows the gripper from the side so you can see both tips and the cube. Its label shows how many jaws touch the cube and changes to **Holding cube** on an opposing grasp. The smaller front and right-wrist views show what the recorder saves for the policy. **Space** starts or pauses simulated time. Keys **1–6** select shoulder pan, shoulder lift, elbow flex, wrist flex, wrist roll or gripper. Use **A/D**, the left/right arrows, or a horizontal left-drag to adjust the selected target. **F** toggles fine steps and Shift-drag gives fine mouse adjustment. **Esc** saves an unfinished trial as aborted. Success, a fall or timeout saves the recording automatically and leaves the result on screen. Press **Enter** or **Esc** to close it.

For a batch, add `--episodes 10`. Each trial starts paused. During a difficult attempt, press **N** to save it as aborted and advance to the next layout. After a saved result, press **Enter** for the next trial or **Esc** to end the batch. With `--seed 8`, ten trials use seeds 8 through 17. Omit the seed for independent random resets. Use `--until-successes 50` in place of `--episodes` to stop when the output directory contains 50 successful demos, including those already saved. Each failure leaves the remaining target unchanged.

### SO-101 leader

Connect the calibrated leader in its free-moving, torque-off state. Supply its USB serial port and its own LeRobot calibration JSON (motor IDs, ranges and directions). Use the file generated when calibrating that physical leader. On macOS select the leader's `/dev/cu.*` port. On Linux it is typically a `/dev/ttyACM*` or `/dev/ttyUSB*` device. [SO-101 setup and calibration](https://huggingface.co/docs/lerobot/en/so101)

```sh
uv run --locked --extra leader python scripts/record_lift.py --input leader \
  --port /dev/ttyACM0 --calibration /path/to/leader-calibration.json --seed 7
```

Space engages the current leader pose relative to the simulated arm's held target. Move the leader to command the arm. Pause, reposition and re-engage to pick up control at the same target. The recorder retries incomplete or corrupt USB replies up to twice. If a complete fresh reading still cannot be obtained, or a servo reports a hardware error, it pauses before issuing another command. After reconnecting on the same port, press Space to take a new reference. The optional driver reads the six STS3215 position registers at 1 Mbaud using the Feetech SDK. The motor firmware applies its saved homing offsets. The adapter converts encoder motion to joint angles and the calibrated gripper range to percent. [STS3215 register table](https://github.com/huggingface/lerobot/blob/v0.4.4/src/lerobot/motors/feetech/tables.py)

### Privileged Lift expert

The [simulation teacher](../../../src/so101/expert/lift.py) solves the SO-101 arm geometry from the red cube's collision center and orientation. It tracks the cube through approach and descent, checks joint motion before closing and uses opposing contacts to decide when to lift. Distant grasps move inward to leave room for another attempt if the cube slips. During the hold the teacher can ease grip pressure if the cube keeps rotating. The student never receives these measurements.

Call `expert.reset()` at the start of each independent teacher rollout. For a takeover, pass the last command actually issued by the student, keeping the simulator and clock intact. At episode start use the first measured joint vector. Every teacher command goes through `JointTargets.demonstration` so it can be decoded from a BC label under the same slew limits. Each call advances the controller's internal phase. To label a chunk, follow the teacher in a separate rollout from the decision state. The evaluator below measures takeovers and does not collect DAgger labels.

Run the [expert evaluator](../../../scripts/evaluate_lift_expert.py) from the repository root with the simulator dependencies. The student prefix also needs the policy dependencies and a local checkpoint.

```sh
python scripts/evaluate_lift_expert.py --workers 6 --episodes 200 --output runs/lift-expert/nominal.json
python scripts/evaluate_lift_expert.py --workers 4 --episodes 100 --force-release --output runs/lift-expert/release.json
python scripts/evaluate_lift_expert.py --workers 4 --episodes 100 \
  --env-override setup.arm.jaw_material.static_friction=0.7 \
  --env-override setup.arm.jaw_material.dynamic_friction=0.63 --output runs/lift-expert/friction.json
python scripts/evaluate_lift_expert.py --workers 3 --episodes 50 --prefix 150 \
  --checkpoint runs/lift-chunk-bc-v1-s42/best.pt --output runs/lift-expert/takeover.json
python scripts/evaluate_lift_expert.py --workers 3 --episodes 25 --prefix 200 \
  --checkpoint runs/lift-chunk-bc-v1-s42/best.pt --output runs/lift-expert/late.json
```

The default seed range starts at 810000, separate from the student evaluation suite. The shorter runs repeat the first seeds for paired comparisons. The forced release requests 55% opening for six actions during the first elevated hold. The report tracks actual loss of grasp and subsequent success. The takeover run charges all student commands to the same 390-action horizon. Each worker loads its own student when a checkpoint is supplied.

Results on the course resets with the three-second hold scorer follow. These describe the privileged teacher and the specified handoffs. They do not measure the standalone student's success.

| Condition | Full holds | Median actions to success |
|---|---:|---:|
| From reset | 200/200 | 213 |
| Jaw friction coefficients reduced 30% | 100/100 | 212 |
| Forced release, all 100 lost grasp | 100/100 | 291 |
| Student for 150 actions | 50/50 | 339 |
| Student for 200 actions | 17/25 | 382 |

The student checkpoint SHA-256 was `8e2c4203af057d7bfcb1a83ab96b1316918e37773b965702df216218aba91e4e`. At action 150, 46 of 50 handoffs lacked an opposing grasp. At action 200, all 25 episodes reached the height threshold by action 300, but eight timed out. Six of those eight held for at least 2.6 seconds. Favor earlier interventions for full recovery demonstrations. Keep the teacher's internal phase and the simulator state synchronized throughout each continuation.

### Reference demonstration and replay

```sh
uv run --locked python scripts/record_lift.py --input reference
uv run --locked python scripts/record_lift.py --replay /path/to/saved/episode
```

The reference is a fixed sequence of approach, descend, close and raise targets for course seed 887. It verifies the complete episode through the same action API used by the operator. Its single-seed result measures feasibility. The verified reference run completed in 133 actions, with both jaws in contact and the underside crossing 5 cm. The original seed-3 reconstruction remains a separate contact fixture.

Each completed trial gets its own directory in `dataset/sim/lift/` or the supplied `--output` directory. The two camera folders contain lossless PNGs numbered from zero. Row *t* in `steps.jsonl` pairs frame *t* and its measured joint state with the applied target and resulting reward, flags, physics tick count and predicate measurements. Frame *t + 1* shows the resulting state. `episode.json` holds the resolved setup, prompt, source, seed, sampled and settled spawn poses, pause/engage events for manual inputs, final state and outcome. Interrupted I/O leaves a directory marked `.partial`. Replay applies the saved targets and checks joint states, recorded cube poses and terminal outcome.

### Reset, action and success

The course preset samples B/1 or G/6, one of six resting faces and uniform yaw. It fits the rotated 3 cm collision box fully inside the clear right zone, settles the cube and checks support, motion and unwanted contact. The augmented preset also samples a marking pair, a red paint shade and a plain or tinted-grain texture. The independent appearance seed preserves the placement draw. For example, append `reset_profile=augmented` to the launch command. [Episode configuration](../../../configs/lift_env.yaml)

`LiftEnv.reset(seed=...)` returns the observation and spawn manifest. `step(action)` accepts six absolute targets in console order (five joint angles in degrees, then gripper percent) and returns observation, reward, terminated, truncated and info. Each observation contains the prompt, `state.right_arm`, and synchronous uint8 RGB `front` and `wrist` images. The default control rate is 30 Hz over 240 Hz physics. The benchmark horizon is 300 actions. A successful demonstration can use up to 700 actions, inclusive. The manual recorder ends an unfinished trial at step 701 and labels over-limit completed trials `failed`. For these trials, `episode.json` retains the simulator outcome in `physics_outcome` for replay. A `max_steps=N` override changes the simulation horizon while the demonstration cutoff stays at 700. [Shared control loop](../../../src/so101/simulator/environment.py)

On each physics tick the scorer measures the lowest transformed collision corner above the tabletop. A successful lift needs at least 0.050 m clearance plus simultaneous impulse-bearing contacts on both right jaws with opposing contact normals. Reward is 1 on success. A fall ends the trial with reward 0 and the time limit truncates it. The Lift preset uses a 0.35 Nm gripper drive limit and configured jaw/cube friction to hold the cube during ascent. These values are simulation parameters. Their real-world equivalents have not been measured. [Lift predicate and sampler](../../../src/so101/simulator/lift_env.py)

### Three-second hold for policy training

BC closed-loop validation, PPO and final evaluation use `lift_hold_env` with a 390-action horizon. The scorer requires the clearance and opposing grasp to persist for three continuous seconds. The cube must stay within 10 mm of the position where the hold started, with filtered linear speed at most 0.02 m/s and angular speed at most 0.25 rad/s. A broken condition restarts the hold. Reports retain the original crossing within 300 actions and the longest uninterrupted hold so a successful lift and a successful hold can be measured independently. [Hold preset](../../../configs/lift_hold_env.yaml) · [Scoring details](../../training/README.md#2-define-lift-success-as-a-three-second-hold)

The [curated LeRobot v3 release](../../data/README.md#curated-simulation-demonstrations) retains 40 of 50 original Lift candidates after command verification. Of these, 22 include a verified hold, while 18 terminate at the height crossing. The original seed split gives 14 training holds and 8 validation holds. [Hold coverage](../../training/runbook.md#lift-hold-coverage)

## Reconstructed Lift scene

[Inspect the reconstructed Lift scene interactively](../interactive-review.md) at reset, approach, or verified two-jaw contact.

The gallery and Lift both compose the Hydra group [setup/track1.yaml](../../../configs/setup/track1.yaml). It holds Figure 2 measurements in metres, native camera intrinsics in pixels, and the five distortion coefficients in course order. The table, arm mounts, tape and Lift spawn region are derived from these inputs. The independent geometry test checks the built scene against the handout. To override a value for one run, use Hydra syntax, e.g. `uv run --locked python scripts/render_lift.py seed=3 setup.cameras.wrist_fovy_deg=55 output=runs/lift/wide-wrist`. Omit the FOV override for the calibrated view.

Run `uv run --locked python scripts/render_lift.py --seed 3` after the [renderer setup](../../../README.md#simulation-smoke-test). The two 640 × 480 PNGs in `runs/lift/` show the same physics state. Seed 3 is a demonstration placement visible from the right wrist.

The [Lift scene](../../../src/so101/simulator/lift.py) uses a finite 120 × 60 cm tabletop. Its top is at z=0. Table thickness is modeled as 2 cm. The two base footprints are centered 11.9 and 48.1 cm from the diagram's left edge. The SO-101 base shell is 11.0925 cm wide, about 0.93 mm wider than the diagram's nominal 11.0 cm. We preserve the mesh scale, align its rear edge to the near table edge, and use the mesh underside to set mounting height. Exact base reference points in the lab are unspecified. The right follower uses the console Lift starting angles, and the parked left follower uses its documented Sort starting angles. Gripper opening is mapped linearly over the URDF joint range. The red cube is axis-aligned at spawn and its footprint fits within the right zone.

The [Lift run configuration](../../../configs/render_lift.yaml) controls the initial scene and capture. The wrist observation comes from the active right follower.

| Hydra key | Meaning |
|---|---|
| `seed` | Seed passed to NumPy’s generator when sampling the target center uniformly inside the clear right-hand zone, inset by half its footprint. |
| `block` | Catalogue ID of the target. The course Lift task uses red_cube. |
| `arm_settle_steps` | Physics steps taken after setting both follower drive targets and before spawning the target. |
| `cube_settle_steps` | Additional physics steps the render command takes after spawn and before capturing both cameras. |
| `output` | Directory receiving front.png and wrist.png. |
