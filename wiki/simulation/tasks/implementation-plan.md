# Implementation plan for Lift, Stack, and Sort

The three simulator environments and recorders are implemented. Use the [task pages](../README.md) for current scoring and command details and the [GPU runbook](../../training/runbook.md) for the Lift and Stack policy experiments. The table below describes the course outcomes. The Lift training preset adds a three-second hold.

Build three Gym-style environments on the existing SAPIEN station. Each episode should be reproducible from its task, configuration and seed, accept commands in the course console's units, and return a success decision that can be audited against the physics state. The first milestone is a complete Lift episode from reset through a measured grasp and lift. Stack and Sort then reuse the same control loop, sampler and contact measurements.

## 1. Course contract

| Environment | Reset | Active followers | Required outcome |
|---|---|---|---|
| Lift | One red 3 cm cube in the right zone | Right | Grasp red and raise it at least 5 cm above the tabletop. |
| Stack | One red and one green 3 cm cube, separately resting in the right zone | Right | Pick red up and leave it centered and stably supported by green. Green is a movable cube. |
| Sort | One red and one green 3 cm cube, separately resting in the middle zone | Left and right | Use both arms to transport the cubes. Both must remain stable inside their respective outer zones. |

The announcement requires repeatable reset, step, task-specific success, finite episode lengths, seeded evaluation, success rates and representative failures. Figures 2–6 supply the station, blocks and task layouts. The drawings use a view from the followers, with their bases at the near edge. The colored fills in Figure 6 identify regions in the diagram. Use the existing taped tabletop for camera observations. [Project Announcement §§4.2–4.4](../../../guidance/2024389004_GG_1794129563920154830d6ae-fc67-46f5-a484-f0b711bd359c%281%29.pdf) · [Real-World Details §§1–3](../../../guidance/track1_details/track1_realworld_details.pdf)

**Sort has an unresolved scoring convention.** Figure 6's final panel and the sampled completed course demonstrations place green on the left and red on the right. The legend gives the reverse assignment. The Sort configuration uses the final-panel mapping and records it in the reset manifest. Confirm the official interpretation with course staff before publishing course-comparable numbers, then keep the mapping fixed across evaluation episodes. [Figure 6](../../../guidance/track1_details/track1_realworld_details.pdf) · [Sort configuration](../../../configs/sort_env.yaml) · [Evaluation protocol](../../evaluation/README.md)

## 2. Share the station and expose all three zones

The current Lift constructor already builds the table, tape, followers and three camera mounts. It retains the right wrist and front camera handles, settles the arms, and samples one axis-aligned cube. Factor the reusable scene assembly into the simulator package and retain handles by arm, camera role and task object role. Reuse the current station, object and camera builders, front distortion and Hydra composition. Continue to support the Lift renderer, gallery and the seed-3 reconstruction, whose scripted grasp expects one specific pose. Keep their existing reset preset as a regression fixture. [LiftScene](../../../src/so101/simulator/lift.py) · [Station builders](../../../src/so101/simulator/station.py) · [Seed-3 grasp](../../../scripts/reconstruct_lift.py)

Extend `Layout` with named clear rectangles derived from the rail and crossbar edges. Keep `right_zone` as a compatible accessor. All dimensions below are metres. The origin is at the near table edge on the working side of the divider. Positive x points away from the followers, positive y points left, and the tabletop is at z = 0.

| Zone | x range | y range |
|---|---|---|
| Right | 0.168–0.332 | 0.038–0.204 |
| Middle | 0.168–0.332 | 0.222–0.378 |
| Left | 0.168–0.332 | 0.396–0.562 |

These are expected values for the default configuration. Placement, scoring and review overlays should all query the same layout so a Hydra dimension override moves them together. Keep the tape visual-only. Add task presets for object roles, start zone, active arms, console home poses, prompt, horizon, success parameters and Sort destinations. Keep station dimensions in the existing setup group. [Layout](../../../src/so101/simulator/setup.py) · [Station dimensions](../../../configs/setup/track1.yaml) · [Console task definitions](../../../guidance/track1_robot_console/scripts/robot_console.py)

## 3. Sample each episode before building its blocks

Generate a replayable specification with one record per cube. Record the role (red or green), catalogue specimen, paint and texture parameters, letter/reverse pair, orientation, center in metres and destination where applicable. Role is the stable key for scoring. Use independent seeded random streams for placement and appearance so changing a texture option preserves the physical start. Choose joint placements symmetrically for the two roles to avoid consistently putting one color closer to a particular arm.

| Variation | Course evaluation preset | Augmented training preset |
|---|---|---|
| Color and texture | Sample real red cube entries B/1 or G/6 and real green cube entries C/2, J/9, X/7 or Y/8 with their catalogue finishes. Use only 3 cm boxes. | Independently jitter paint within each role's recognizable hue and vary finish, e.g. painted grain or roughness. Document ranges and review samples under the task lighting. |
| Symbol | Preserve each course specimen's paired markings on opposite faces. | Independently draw a letter/reverse mask pair from the catalogue and apply it to the cube mesh. This allows red and green objects to share a marking and reduces the value of guessing color from the glyph. |
| Printed face and rotation | Choose one of the six local faces uniformly to rest on the table, then sample uniform yaw over a full turn. This exposes the letter, reverse or an unprinted face from above and allows either printed face to point toward a wrist. | Apply the same rigid rotations. If independently varying print placement on a fixed body pose, orient the visual mesh about the cube center to place the paired prints on a sampled opposite-face pair. Record that transform separately from the actor pose. |
| Position | Uniform center proposals in the designated clear rectangle, conditional on full footprint containment and valid separation. | Use the same physical placement rules so appearance comparisons use comparable grasps. |

The handout specifies color, size and object count. The specimen frequencies, face probabilities and finish distributions are project choices. Use equal specimen weights within each color as an initial documented default. Keep the existing B/1 and C/2 assets available as fixed examples. An unrestricted hue swap would change what the course prompt asks the robot to pick. Catalogue cylinders and reference shapes belong outside these three benchmark resets. [Block catalogue](../../../configs/objects/course.yaml) · [Course blocks and finishes](../objects.md)

**Placement algorithm**

1. Select the objects and sample their stable orientations. Transform the eight collision-box corners around the geometric center. Use their horizontal extents to inset each zone edge, then sample x and y. Choose z so the lowest corner touches the tabletop. The current block builder locates the actor origin at the base, so convert the sampled center pose to the actor frame before spawning. This matters when flipping a cube.
2. Reject a proposed pair if the oriented footprints overlap or violate a configurable initial clearance (start with 5 mm). Reject intersections with the settled followers. Use bounded, deterministic retries and identify the seed, zone and failed constraint on exhaustion.
3. Spawn both cubes as dynamic bodies with the existing collision dimensions and contact materials. Settle them before the first observation. Check their actual poses for containment, table support, separation and low velocity. Retry invalid starts deterministically. Record both sampled and settled poses.
4. Build per-instance visual descriptors from the immutable catalogue entries. Apply texture and mask changes to the printed faces and preserve the paint on unprinted faces. The current box mesh maps the four blank sides to a single texel. If side grain is enabled, supply usable side UVs and a texture tile for the finish. Inspect a six-face sheet plus front and wrist captures. [Block builder](../../../src/so101/simulator/objects.py) · [Cube visual mesh](../../../assets/blocks/collection/box.obj)

## 4. Implement one control loop and observation contract

Expose `reset(seed=..., options=...) -> (observation, info)`, `step(action) -> (observation, reward, terminated, truncated, info)` and `close()`. Start with a fresh scene per reset to clear velocities, drive targets, object handles and contact history. Reuse the same env instance across repeated resets in tests. If using Gymnasium, declare the dependency and spaces in the project and run its environment checker.

| Task | Policy images | Measured state and action | Proposed simulation horizon |
|---|---|---|---|
| Lift | `front`, `wrist` | Right arm, 6 values | 300 actions / 10 s |
| Stack | `front`, `wrist` | Right arm, 6 values | 390 actions / 13 s |
| Sort | `front`, `left_wrist`, `right_wrist` | Both arms, 12 action values ordered left then right | 360 actions / 12 s |

Use the console's per-task initial joint targets and prompt. Park the left follower at its existing home for single-arm episodes. Expose RGB uint8 arrays of shape (480, 640, 3) and `state.right_arm`, plus `state.left_arm` for Sort. Support the console's `arm` alias at the policy adapter. Read achieved joint positions after stepping. For each arm the target is shoulder pan, shoulder lift, elbow flex, wrist flex and wrist roll in degrees, then gripper opening in percent. Resolve joints by name, convert to URDF units and limits at the drive boundary, and validate shape and finite values before commanding either arm. A policy returning an action chunk advances the environment one target at a time.

Use 30 control steps/s and the existing 240 Hz physics clock (8 physics ticks per action). Evaluate contacts at physics frequency and capture all cameras at one physics state after the action. Validate the substep ratio when either rate is overridden. The proposed Stack and Sort horizons match the console durations. Lift's console loop is open-ended, so 10 s is a simulation choice. Start with reward 1 on success and 0 otherwise. Terminate on success or an irrecoverable fall, and truncate at the time limit. Include the reason and predicate measurements in evaluator diagnostics. The deployable policy receives RGB, the prompt and proprioception. [Console interface](../../../guidance/track1_robot_console/README.md) · [Control rate](../../../guidance/track1_robot_console/scripts/lift_loop.py) · [Physics settings](../../../configs/simulation/tabletop.yaml)

### Operator input and demonstration recording

Lift, Stack and Sort implement the shared episode loop, automatic scoring, operator input and demonstration recorder. See the [Lift](lift.md), [Stack](stack.md) and [Sort](sort.md) guides for run commands. Use one collection runner for keyboard and mouse, a physical SO-101 leader, and scripted or learned policies. On each control tick the runner reads the current observation, obtains a target, applies the common joint limits and calls `env.step(action)`. The environment owns the success predicate. Show its measurements in the operator display and save its terminal label automatically. An operator can abort a trial and the recorder labels that outcome separately.

| Input | Proposed operator behavior |
|---|---|
| Keyboard and mouse | In a live simulator window, select one of the five named arm joints or gripper with keys 1–6. Jog the selection with the arrow keys or a horizontal mouse drag, with Shift for fine adjustment. Show the selected follower, joint, target and measured position. Releasing the control holds the last target. Joint jogging covers all six commands without requiring an inverse-kinematics solver. |
| SO-101 leader | Read six calibrated joint positions from the selected leader port. Map joint names, signs and ranges to each simulated follower's five angles in degrees and gripper opening in percent. Keep hardware access in an optional adapter so desktop collection and replay work without a connected leader. Verify the direction, scale and gripper endpoints on both virtual followers. |

**Sort with one leader.** Record the whole demonstration in a single scene on one simulation clock. Either follower can move first.

1. At reset, initialize both command vectors from the settled poses. Select the first follower. On engagement, capture the leader reading and selected follower's current target as references. Subsequent calibrated leader motion changes that target relative to the references. The other follower holds its last six targets, including the gripper.
2. Move and release the first cube, then withdraw the first gripper. Disengage the leader (clutch), switch the selected follower, reposition the physical leader comfortably and re-engage. The new references make the first command after the switch equal the second follower's held target. Allow switching back to correct a placement. A stale reading or reconnect also requires fresh references.
3. During handover, hold both targets. A collection-only pause can freeze the simulation clock, horizon and recorder while the operator repositions the leader. On resume, continue from the same world state. During every running tick both arms and both objects remain subject to physics. A misplaced first cube can still invalidate the final result.
4. At **every** running tick, write the pre-action observation (all three RGB views and both measured arm states), the full applied 12-value target in left-then-right order, and the resulting reward and termination flags. Save the final observation, seed, reset manifest, active-follower and clutch events, and the predicate measurements. Use the same convention with six targets and two views for Lift and Stack. Replay consumes the saved targets directly from the same reset.

Keep the 12 s Sort limit for the proposed evaluation preset. Time a complete manual demonstration and configure a longer collection horizon if necessary. Store the horizon with each episode so human collection and benchmark success rates can be interpreted separately. A released cube in the first zone is a progress indicator. Automatic Sort completion requires both placements to pass the predicate below in the same scene.

## 5. Turn the course success descriptions into measurable predicates

Use collision geometry, actor-specific contacts and simulated time. Both followers share URDF link names, so resolve jaw contacts by articulation and link identity. Track which arm grasped which object. Expose individual checks so a failed placement can be explained from its rollout.

| Environment | Proposed predicate |
|---|---|
| Lift | Right gripper holds red, with opposing-jaw contact and measurable normal impulse. The lowest transformed collision corner is at least 0.050 m above the tabletop. Using the underside makes a level 3 cm cube pass at a center height of 0.065 m. Check while grasped so a tossed cube cannot pass. |
| Stack | A right-arm red grasp occurred. Green is supported by the table and red by the upper face of green. Both are released. Require an upward support contact, red's center above green's, and both cubes stable for a continuous 0.5 s. Report horizontal center distance separately. |
| Sort | Both followers participated in grasping and transporting the cubes. Track which cube each carried from the mixed area and allow either assignment. Both cubes are released, supported by the table and stable for the same continuous 0.5 s, with every projected collision corner inside its assigned clear rectangle. A cube overlapping tape, a cube still held inside its zone or one correct cube alone must fail. |

For Stack and Sort, start with stable meaning linear speed ≤ 0.01 m/s and angular speed ≤ 0.2 rad/s for each cube throughout the interval. Reset the dwell timer whenever any required ongoing condition fails. At 240 Hz, 0.5 s is 120 consecutive physics ticks. For Sort, log the two arm histories separately from the final placement checks so any later clarification of the procedure can be applied to recorded trials. The 5 cm Lift requirement comes from the course. Its measurement point, the Stack centering tolerance, the stability bounds and the dwell interval are proposed conventions. Calibrate these on successful placements and deliberate near-misses before freezing an evaluation version.

## 6. Delivery sequence and acceptance checks

| Milestone | Work and acceptance |
|---|---|
| A. Shared station and reset | Add named zones, role-indexed handles, task presets and a pure episode sampler. Cross-check all rectangles against actual tape edges. Sweep at least 1,000 proposed starts per task without rendering. Check object counts, colors, sizes, clearances, all six resting faces and rotated footprints. Replay a seed after other resets and verify the same sample. Run settled-scene checks on representative boundary cases. |
| B. A playable Lift episode | Implement joint conversion, camera observations, reset/step and grasp/height checks. Drive a reference grasp through the public action API and raise the cube. Test just below and exactly at the threshold, an airborne released cube, timeout and repeated reset. Preserve the existing seed-3 contact view and run the current geometry, gallery and smoke tests. |
| B2. Human-operated Lift | Record one successful Lift with keyboard and mouse and one with a calibrated SO-101 leader. Test unit conversion, hold on input loss and re-engagement using recorded leader readings. Replay the applied targets and check the same terminal label and final poses within documented physics tolerances. |
| C. Stack | Add the second dynamic cube and support contacts, centering and dwell checks. Demonstrate pick, place, release and stability through the same API. Fail reversed colors, side contact, off-center placement, gripper-supported red and a stack that falls before the dwell interval ends. |
| D. Sort | Enable both controllers and synchronized wrist views. Use a one-arm-at-a-time reference sequence initially so each arm's grasp and delivery can be inspected. Exercise swapped action halves, reversed destinations, a rotated corner on tape, one cube correct, one inactive arm and loss of stability. Repeat scorer tests with the destination map inverted. |
| D2. Single-leader Sort recording | Record and replay complete Sort episodes in both arm orders. Check that the inactive six targets hold, switching introduces zero target jump, paused time adds zero transitions or dwell ticks, and every transition aligns both states, all three images and the full action to the same control tick. Verify that displacing the first cube during the second placement prevents success. |
| E. Seeded evaluation and handoff | `scripts/evaluate_policy.py` runs Lift and Stack. Use the same 100 final seeds starting at 500,000 for the BC and PPO actors. Retain the report, resolved configs, split manifest and a representative success and failure recording for each task. Investigate invalid resets before comparing experiments. [Evaluation protocol](../../evaluation/README.md) |

Use pose fixtures to test predicate boundaries and physics-driven rollouts to demonstrate task feasibility. Run each task on the course appearance preset first. Report augmented or held-out-finish performance as a separate experiment with the same placement seeds. The announcement grades trajectory collection above 50% per task separately from environment reproduction and deployable-policy success. Record which controller produced each result. A scripted controller using simulator poses can validate the environment and collect data. The deployable policy must achieve its own measured success rate from the console observation. [Evaluation requirements](../../evaluation/README.md) · [Current Lift tests](../../../tests/test_lift_scene.py)
