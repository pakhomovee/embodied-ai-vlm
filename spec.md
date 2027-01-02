# SO-101 wall copy · Code policy and evaluation

The right SO-101 copies a colored reference wall at a separate construction site in Home Copy PILOT. Use [the wall expert](experiments/home-wall-expert/) for simulation and privileged DAgger labels. This branch includes the task, controller, fault fixtures and evaluator. It contains no trained student or hardware deployment.

## Code policy requirements

> [!IMPORTANT]
> **The teacher must be stateless.** For a fixed revision, the same permitted pre-action snapshot must yield the same phase, five arm targets, close intent and stop decision, even on the first query halfway through a student rollout. **Never carry a phase, target, waypoint, plan, timer, retry counter or correction between calls.** The simulator owns physical continuity. The evaluator owns the logs.

| What the code policy must do | How to check it |
|---|---|
| **Infer the phase on every call.** Use current poses, velocities, loads and contacts, the goal and the available causal command and feedback records. Choose deterministic tie breaks. | Copy, repeat, skip and interleave queries. The answer and the input snapshot must remain identical. Restart at a loaded grasp, a push, release and dwell without warming up the teacher. See §6. |
| **Respect the privilege boundary.** The expert starts with the exact shape, colors, physical state and realized episode parameters. It does not scan. Keep per-action and per-frame noise samples, random seeds, future actions, private motor queues, jitter gate, scores and fixture schedules hidden. | Reconstruct pending targets from issued commands and known delay. Change future innovations and verify that the current label stays identical. Later observations can differ. See §§4–6. |
| **Issue one bounded command at 30 Hz.** Keep calibration, bias, delays, drive dynamics, clipping and the shared jitter rule live. Give DAgger the exact reported targets and binary close intent at issue time. | Compare every expert command with a fresh instance before stepping. Verify the issued digest offline. Never shift labels to arrival or compensate twice. A stop yields no label. See §§4–5 and §8. |
| **Copy the complete wall.** Use 2–8 adjacent columns, height 1–5, at most eight 29 mm cubes and zero design gap. Preserve every color and the column order. Verify enough loose stock of each color. | Generate 40% four-high, 40% five-high and 20% shorter maxima in each full stratified block. Match distinct physically grasped supply bodies. Protect the model throughout. See §§3 and 9. |
| **Adapt to simultaneous randomization.** Use the same randomized plant during expert development, rollouts and takeovers. Adapt to friction, mass, calibration, lag and motion already in flight. | Use one shared wood friction per episode and separate jaw and table draws. A bare pad push must retain jitter. Only verified opposing grip and the bounded release rule may suppress added arm jitter. See §8. |
| **Inspect the whole partial wall after every placement or correction.** Restore support before adding weight. Correct the affected cube, a neighbor or a loaded base. Regrasp, stage or rebuild if a push would be unsafe. | Check all layers after release and withdrawal. Measure motion through braking and settling. A required push needs measured contact, improved alignment and preserved support. Regrasp alone cannot prove a nudge. See §§7 and 9. |
| **Finish within one clock.** All retries, recovery, prefix actions, withdrawal and final dwell share `15 + 30 × N` simulated seconds for `N` target cells. | At 240 Hz require 720 consecutive valid ticks with the arm clear. Grid error must be ≤3 mm, layer error ≤2 mm and adjacent face separation within 0.65 mm of zero. The other checks in §9 also apply. |

The learned policy has a different input contract. The initial student can receive episode context. A later camera policy must learn to infer hidden context, including by scanning. The stateless requirement above applies to the code teacher. See §5.

## How to evaluate

### Reproduce the 4+4 wall build

This example has **two columns, four cubes high each**. Run these commands in Bash on Linux with Python 3.12, `uv` and a Vulkan driver. For headless software rendering, install Mesa Vulkan with the lavapipe ICD. The root lockfile pins the Python dependencies, including SAPIEN 3.0.3. No external simulator checkout, checkpoint or camera feed is required.

```bash
git clone --single-branch --branch codex/home-wall-expert https://github.com/pakhomovee/embodied-ai-vlm.git
cd embodied-ai-vlm
uv sync --frozen --no-install-project
wall=./experiments/home-wall-expert/run
export WALL_SOFTWARE=1
export WALL_RUN="$PWD/runs/wall"
export WALL_REVISION=216
"$wall" evaluate.py build44
```

Use an unused output label each time. The launcher resolves paths from this checkout. To use the system Vulkan driver, unset `WALL_SOFTWARE`. The teacher acts without reading RGB. Camera exposure timing stays active and pixel shading is deferred until a caller requests an image.

**Expected on the tested stack** — seed `1016122`, strong disturbances, `1/1 audited passes`, eight checked placements, 2,005 issued commands, 16,035 physics ticks, 66.8125 simulated seconds and 720 ticks of stable dwell. Compare the command digest in `results.jsonl` for exact replay on matching systems. It was `1c0b43585911d6036807d91f6b1db4315261735a886288f83d8be83db69577b2`. Floating-point or physics differences across machines can change a trajectory.

### Check statelessness and a real loaded repair

Run from the same shell. The two control indices are zero-based and belong to the reference repair. For a different trace select indices at or after its handoff, before termination.

```bash
"$wall" -m unittest test_wall test_protocol test_stateless test_evaluation
"$wall" evidence.py "$WALL_RUN/panel/build44/000000.npz" --replay
WALL_REVISION=218 "$wall" evaluate.py repair --suite repair
WALL_REVISION=218 "$wall" audit_contact.py repair
WALL_REVISION=218 "$wall" check_restart.py "$WALL_RUN/panel/repair/000000.npz" 923 1194
```

Version 218 takes over a physically displaced `[2,1]` wall at control 729, holding yellow. It corrects the blue cube, then the red base with blue still supported. The recorded continuation used 579 teacher commands and the contact audit confirmed both movements. The two restarts reproduce 385 and 114 remaining commands respectively on the tested stack. Each restart restores physics by replaying prior issued commands, then constructs a fresh expert on every step. It checks the complete suffix, including contacts and the final partial interval. The setup prefix is excluded from imitation labels.

### Compare complete panels

| Command from the same shell | Previously observed result | Coverage |
|---|---:|---|
| `"$wall" evaluate.py mixed --suite distribution -j 4` | 96/100 | Version 216, block 2 mixed starts, seeds 1016100–1016199 |
| `"$wall" evaluate.py strong --suite reset-strong -j 4` | 80/100 | Version 216, strong starts, seeds 1016200–1016299 |
| `WALL_REVISION=218 "$wall" evaluate.py pushes --suite nudge-strong -j 4` | 98/100 | Version 218, 25 cases each of inward, loaded inward, slide and neighbor faults |

These are **inspected development cases**. They cannot qualify a controller or supply training data. The nudge panel includes the original material and delay extremes. Both inward rows require a physical correction. The two misses in this panel were slide recoveries. The two controller revisions are evaluated separately. Version 221 is available through `WALL_REVISION=221` for experiments only. Its evaluation was interrupted.

For a custom development run, the short shape argument uses one height per digit. The following commands exercise a `[5,1,2]` profile on two seeds at two severities. Use a multiple of 100 consecutive new seeds and omit `--shape` for a complete stratified random panel. Keep training and qualification seed sets disjoint.

```bash
"$wall" assessment.py custom --base 340000 -n 2 --tiers moderate,strong --shape 512 -j 2 --save poses
"$wall" review.py custom --verify
```

### Read the results

The [evaluation entry point](experiments/home-wall-expert/evaluate.py) checks 304 pinned files, records the controller source and revision, verifies the physical trace and checks the command digest. It returns zero only for a complete passing panel. A nonzero result on a stress panel can indicate a real failure. Inspect `$WALL_RUN/panel/<label>/` before drawing conclusions.

- `report.md` and `summary.json` separate physical completions, audited passes, failures, missed triggers and invalid cases. A zero exit status from a lower-level reporting command alone does not imply success.
- `results.jsonl` includes the shape, episode settings, step counts, stop reason, per-placement checks, issues, timing and teacher comparisons. `queries.executed` counts issued teacher commands. A terminal stop can add one query.
- `cases.jsonl`, `run.json`, `src/` and `000000.npz` onwards retain the exact cases, code and physical evidence. Never expose the replay record to the teacher. `review.py <label> --verify` rechecks an existing panel. See the [metric definitions](experiments/home-wall-expert/METRICS.md).

### Run a new qualification block

**The target is 100% in each required row. No revision in this branch has met that target.** The [protocol](experiments/home-wall-expert/QUALIFICATION.md) defines 8,380 cases across 92 rows. Use an unused block for each frozen revision. Blocks 0–2 have already been used. The example below starts only two cases in the distribution row. Resume with the same revision, execution environment and output root. Each claimed case keeps its original outcome, including interruptions.

```bash
"$wall" qualification.py declare candidate --block 3
"$wall" qualification.py resume candidate --rows distribution --limit 2 -j 2
"$wall" qualification.py report candidate --verify
```

To finish that block, run `"$wall" qualification.py resume candidate -j 4` and then repeat the report command with `--verify`. The coordinator skips tickets already started. Read `$WALL_RUN/matrix/candidate/matrix-summary.json`. Require `verified=true` and `all_passed=true` for qualification. A partial report, a pilot or a successful demonstration cannot meet the objective. Never replace a failed case with a later rerun.

## 1. Agreed requirements

| Topic | Decision |
|---|---|
| Wall | Two through eight adjacent columns for ordinary episodes, at most five high and eight cubes total. Use zero horizontal gap. Favor seven- and eight-cube walls. Reserve single towers for regression checks. |
| Colors and supply | Use blue, green, red and yellow. Repeats are allowed. Generate the reference first and verify enough usable loose cubes of every required color. |
| Shared environment | Enable every randomization family in every episode from the start of expert development through demonstrations, policy training, RL and evaluation. Randomize both wall sites and scatter the supplies. |
| Expert | Give the expert the exact wall, all realized episode parameters and live physical state. No scanning or camera wait. |
| Stateless expert | At every 30 Hz decision, infer the phase from the current observation and privileged simulator state. Phase-specific strategies are allowed. The expert must have zero private memory across calls. See §6. |
| Direct imitation | Keep the live motor wrapper active in expert rollouts and DAgger branches. Train on the command the expert actually issues, at its issue time. Keep the shared post-grasp jitter rule for every controller. |
| Policy plan | First supply the true episode parameters to learn manipulation. Then use RL to learn to look, act and estimate the hidden context. Keep per-action and per-frame noise samples private at every stage. |
| Alignment | Check the entire partial wall after every placement and correction. Tune tolerances by how well the remaining wall can be built. The expert may nudge a disturbed neighbor or a lower layer with cubes still above it, or dismantle and rebuild. |
| Friction | Use the same wood friction for every cube within an episode. Randomize wood, jaw and table friction independently across episodes. |
| Execution | Fresh feedback and one action at 30 Hz throughout. No execution-frequency comparisons. Keep the future policy architecture open. |
| Clock | Allow **15 + 30 × N simulated seconds**, where `N` is the number of cubes in the reference. All retries, handoffs and the final three-second stability check share this budget. |

The following sections preserve the design requirements. The learned representation, student training and RL reward remain proposals. The runnable expert uses the exact grid. The evaluation protocol above identifies the tested revisions and their limitations.

## 2. Simulator and controller provenance

The wall task builds on the multi-column scene builder in [main at 8308d80][main]. The controller and scorer are separate from the simulator’s original single-chain task. Record the exact source, asset, profile and wrapper hashes for each run.

| Source | Finding and migration |
|---|---|
| [Home Copy geometry][scene], [example build][example] and [scene viewer][viewer] | `bonus(columns=...)` already creates adjacent columns. The example has heights `[2,3,2,1]`. Retain the geometry and coordinate convention. Replace the hard-coded loose colors. |
| [Symbolic validator][plan] | Assumes one to four columns, height up to six and at most two of each color for a physical model. Write a wall validator and check actual spawned bodies. |
| [HomeCopyTask on main][task] | Use its episode interface, scene construction and reference protection as the scaffold for a separate `WallCopyTask`. Its reset samples a pole and its scorer walks one chain at control frequency. Replace both. Select PILOT explicitly. Enable timed views for every episode. |
| [Phone observation][phone] | The default masks the model. Keep the model visible through both wall camera streams, recorded observations and replay. The wall wrapper exposes this through `task.observe()`. |
| [Luca's color definitions][palette] at `luca/home-copy@4f22bfe` | Borrow only the color definitions from Luca's expert. The four [block textures][textures] and material source match main by Git object ID. Use main's material renderer. Do not port the Tower controller, vision routine, planner, waypoints or success criteria. |
| Lift and Stack project | Retain the command, contact, recovery and audit principles. Give each cube its own identity and role. Use the wall scorer for multi-column geometry. |

The design inherits the Lift and Stack requirements for observable progress, cold takeovers, recovery, actuator handling and trajectory verification. Previous Lift and Stack scores do not qualify this controller.

### Simulator compatibility

The pinned simulator and contact setup are part of the evaluation contract. The Lift and Stack controller informed the loaded-wrist and withdrawal guards. A successful stack can still exceed a wall’s much tighter alignment and row tolerances.

| Integration point | Required adaptation |
|---|---|
| Scene and reset | Build a fresh `HomeCopy` under `solid_contacts()` with explicit blocks, yaws, start and a private `config` derived from PILOT. The separate `pilot` argument supplies camera data. Use Home `START` as the initial nominal candidate, then apply §8 and preflight. Replace Tower’s default refined profile, 240-tick settling, timing and single-chain score. |
| Layout and reach | Replace the two-body `layouts.py` assumptions. Only loose and base cubes must touch the table. A five-high column reaches 145 mm with its top cube centered at 130.5 mm. The old 70 mm carry waypoint cannot be a universal clearance height. Check top access, side approach, opening and retreat at the actual height. At 29 mm pitch adjacent cubes leave no finger gap. Prefer grasping across the wall depth when needed and plan the build order around withdrawal. |
| Clock and replay | Remove fixed lengths of 1,350 commands, 1,351 readings and 10,800 ticks from motor and sensor arrays, scorer, fixtures, trace checks, reports and later training paths. Allocate `30T` commands, `30T + 1` readings and `240T` scored ticks. Permit partial final commands and arbitrary takeover times. Remove the old verifier’s five-command divisibility check. |
| Disturbances | Extend the old two-body `View` with the read-only episode record. Replace the old estimate of added motor bias with the known bias. Retain feedback for native servo lag, load and residual error. Keep the expert branch on the live command path from its first command, including while earlier commands are pending. |
| Rendering | Use single-sample timed captures for both views in every episode. Bypass the default phone mask and the old lazy observation path that returns clean joint state. Use the randomized reported readings for the policy. Verify the wrist light override, lens warp, phone pose fit and textured surfaces individually. See `vision.py` for appearance and exposure handling. |

For separate camera audits use Luca's OpenCV HSV ranges below. Hue wraps modulo 180. Keep the rendered material identity as simulator truth. Test color readability again after lighting, optics, resizing and noise.

| Color | Hue, inclusive | Minimum saturation | Minimum value |
|---|---:|---:|---:|
| Blue | 98–128 | 100 | 30 |
| Green | 45–90 | 75 | 30 |
| Red | 168–179 or 0–8 | 120 | 40 |
| Yellow | 16–34 | 130 | 60 |

## 3. Wall generation, inventory and reachability

**Target.** Represent the reference as two to eight adjacent columns in ordinary episodes from chair-left to chair-right, each ordered bottom to top. Each height is an integer from 1 through 5. The sum `N` is 2 through 8. Single-column regression fixtures may use one through five cubes. No holes, floating cells, overhangs or second depth layer. Exact copying preserves order, heights and cell colors. A reversed column order or displacement beyond the grid tolerance fails. Equal-color loose cubes are interchangeable. Keep the target fixed after reset even if something bumps the reference.

For example, the requested `[5,1,2]` wall could be

```text
level       left      middle    right
  5         yellow      ·         ·
  4         red         ·         ·
  3         blue        ·         ·
  2         red         ·       green
  1         red       green     blue
```

It needs **three red, two green, two blue and one yellow**. Eight cubes with two of each color would fail the inventory check.

### Generated distribution

The required majority applies to accepted randomly generated walls, measured before the expert runs. **80% must have a column at least four high** in each complete stratified block. Choose the maximum height first. Uniform sampling over all legal walls would give a different mix.

| Maximum column height | Share | Per 40 layouts | Per 100 layouts | Possible widths |
|---|---:|---:|---:|---|
| Exactly 4 | 40% | 16 | 40 | 2–5 |
| Exactly 5 | 40% | 16 | 40 | 2–4 |
| 1–3 | 20% | 8 | 20 | 2–8 |

Shuffle height groups independently of motor, friction, appearance and color draws. Use the same probabilities for individual resets. Within each group select a feasible total before choosing width and the ordered heights. As a working default, give each of seven and eight cubes twice the sampling weight of each smaller feasible total. Vary width and the position of high columns. Include rectangles, steps, valleys, reversed profiles, end and middle peaks, `[4,4]`, `[4,1,1,1,1]` and `[5,1,2]`. Keep single towers out of the ordinary distribution.

For maximum height `H` and width `W`, at least `H + W − 1` cubes are needed. Widths six through eight therefore belong to the shorter group. Include all three widths in each 100-layout reset panel. When a generated layout fails preflight, preserve the intended shape, colors and physical draws while resampling placement first. Report proposed and accepted counts by maximum height, width and total, including rejections. Keep fixed regressions and event-specific fixtures separate from the random distribution. Never change a quota in response to expert performance.

### Inventory

1. Draw each target color independently and uniformly with replacement. Include same-color neighbors, repeated vertical colors and single-color walls in regressions. Test malformed input, height six, a ninth cell, gaps, an unknown color, short supply and an adequate total with one missing color.
2. Flatten the target colors into a supply list, add `8 − N` random spare colors, then shuffle independently of cell order and spatial placement. Spawn distinct dynamic bodies for reference and supply, with immutable IDs, roles and colors. Keep origin immutable. Track loose, held, staged and placed status separately so a placed body cannot also count as free supply.
3. Before accepting reset, recount **settled, physically usable loose bodies**. For every color require `available[color] ≥ required[color]`. Check that distinct bodies can be assigned to all cells through a feasible build order. Reject an explicit deficient scene with the missing counts. For generated layouts log rejection reasons and resample geometry without biasing colors toward easy cases. No borrowing from the model or spawning replacements mid-episode.
4. After a disturbance, recompute assignments from actual positions, including held, staged, misplaced and recoverable bodies. Reserve each correct cube once. If a needed cube must be removed from below others, plan safe top-down access. For a positional error, first consider direct correction under §7. A loss after reset stays in the episode record.

**Zero-gap geometry.** Use 29 mm rounded cubes and exactly 29 mm center pitch for both walls. No spacer, enlarged pitch, per-column placement jitter or intentional gap is allowed. For width `W`, zero-based column `j` and level `k`, nominal centers relative to either site are `(0, 29 × ((W−1)/2 − j), 29 × (k+0.5))` mm. Measure actual face separation after settling. Distinguish solver precision and rounded edges from a real gap. Freeze a numerical contact tolerance using simulator evidence. Never build clearance into the target to make placement easier.

**Wall sites.** Randomize the reference and construction XY centers separately around the Home anchors `(370, 0)` and `(235, 0)` mm. Translate each whole grid rigidly. Predeclare admissible regions by width and height after checking tabletop bounds, visibility from attainable camera poses, loaded reach, withdrawal and separation. Store both realized centers. Keep the construction center fixed during the episode. For the future camera policy, make the random destination observable. A proposed cue is a flush, collision-free marker at a known offset from the center that reveals no shape or colors. Verify that the policy can locate the site without privileged coordinates. The expert still starts without scanning.

**Loose cubes.** Scatter all eight supply centers across validated reachable tabletop regions, with independent upright yaw over a full turn. Check rotated hulls and at least 5 mm initial edge clearance between loose cubes only. Reserve the reference, the entire future wall, approach and withdrawal paths and staging space. The old Tower slots are unsuitable as universal locations. At the nominal copy center an eight-wide row has outer centers at Y ±101.5 mm. A zero-yaw cube at `(235,101.5)` overlaps the old loose position `(255,95)`. Include tight pairs, corners and long carries without excluding wide walls.

**Preflight.** Check that reference and supply settle upright, the copy site is empty and there is a collision-free sequence under the sampled base, joint limits and geometry. Include a loaded exit, clearance around existing columns, access to the fifth level, release, withdrawal and any staging legs. Check both links and pads along swept paths. Preserve the Tower wrapper's scoped `solid_contacts()` setting during scene creation and verify contact behavior independently. Document this difference from direct Home construction. Freeze the sampler before evaluation. Record rejected, infeasible and unresolved layouts by shape. A planner timeout, an occluded initial view or expert failure cannot justify dropping a case. Report inaccessible combinations separately and correct the layout generator before freezing the distribution.

## 4. Episode parameters shared by the expert and policy

**Sample once, apply once and keep the values available throughout the episode.** Use the same wall generator, randomization code, observation processing, disturbance order and physical plant for expert development, expert demonstrations, privileged policy training and subsequent reinforcement learning (RL). Change what the controller may read between stages. Use separate seeds for development, training and held-out evaluation.

### Initialization and reset

| Interface | Contract |
|---|---|
| `WallEnvConfig` | Holds the pinned PILOT configuration, distribution ranges and probabilities in §§3 and 8, units, schema version and optional explicit parameter overrides. Accept an exact wall or a distribution. Supply a complete episode record to reproduce a case. |
| `EpisodeParams` | An immutable, named record with `wall`, `layout`, `dynamics` and `appearance` sections. Resolve defaults and overrides, sample missing fields, construct the scene, validate settled inventory and read back effective settings. Freeze the accepted record before the first command. |
| `privileged_context` | A deterministic numerical encoding of the accepted record. The expert can read every field by name. The first policy receives the same information through structured inputs, including a wall representation. Expose actual values in physical units as well as documented normalized features. |
| `live_state(t)` | Current body poses and velocities, contacts, loads, hand transforms, slip, actual joint state, timing and permitted causal evidence. Refresh at every expert control. Derive progress and phase anew under §6. Keep these separate from reset parameters. The policy uses its own observations and history for current state. |
| Private replay record | Store sampler flags, attempted and accepted draws, seeds, generator state, noise streams, motor queue, intervention schedule, terminal state and scoring counters for replay. Keep these out of both controllers’ context. |

Allow explicit field overrides for replay and matched comparisons without switching off any randomization family. Validate consistency when overrides constrain each other, such as a wall requiring more red cubes than an explicit supply provides. Record the requested setting and what the simulator actually applied. Reject invalid combinations and flag unsupported settings explicitly. Never pass a sampled but inactive value as an applied effect. Verify that rendered observations reflect the actual visual draws. A replay preserves the exact configuration and uses the separate private replay record for disturbances. A fresh episode may reuse the same parameters with independent noise for robustness tests.

### Proposed numerical fields

Use named arrays with a fixed order. The counts below describe one proposed encoding. Some inputs are related or derived from one underlying draw. The detailed ranges are in §8.

| Group | Fields fixed at reset | Values |
|---|---|---:|
| Arm calibration | `gain[5]`, `offset_deg[5]` | 10 |
| Added arm disturbances | `bias_deg[5]`, `delay_controls`, `jitter_sigma_deg[5]`, `jitter_rho` | 12 |
| Six driven joints | `stiffness_scale[6]`, `damping_scale[6]`, `extra_servo_delay_ticks` shared by all six | 13 |
| Material and mass | `wood_scale`, `jaw_scale`, `table_scale`, `cube_density_kg_m3` | 4 |
| Base and readout | Net `base_delta_mm[3]`, `jaw_readout_bias_pct`, `arm_readout_sigma_deg` | 5 |
| **Dynamics and sensing subtotal** | **`dynamics[44]`** | **44** |
| Initial geometry | `reference_delta_xy_mm[2]`, `copy_delta_xy_mm[2]`, `start_arm_deg[5]`, `start_jaw_pct` | 10 |
| Loose cubes | Eight rows of four one-hot color values, initial X and Y in mm, sine and cosine of initial yaw | 64 |
| **Initial layout subtotal** | **`layout[74]`** | **74** |
| Wall | Exact 8-column × 5-level categorical grid. A proposed learned `z_wall[32]` can encode it for the policy. | 40 labels or 32 latent values |
| Cameras and rendering | Structured fields below. Keep global settings separate from per-cube appearance. | Additional inputs |

The proposed policy input contains **150 values before visual settings** (44 dynamics + 74 layout + 32 goal) when using the 32-value wall code. Keep the exact grid for the expert, scorer and auxiliary targets. The width of a learned code is a design choice to validate. The environment can function without a trained encoder.

- **Physical meaning.** Use the five-joint order in the command contract below, adding the jaw last for six-channel arrays. Report base shifts and wrist offsets after combining their component draws. Record the reset arm pose in reported coordinates before sensor noise. Give the expert the effective friction coefficients, masses, drive properties and delays computed from the scales and fixed PILOT profile. Record both requested and settled initial poses. Use the accepted initial layout in the policy vector. Current poses change during manipulation and belong to live feedback.
- **Visual settings.** Per camera store local translation XYZ, rotation vector XYZ, common focal scale, exposure, three color-balance gains, blur width, pixel noise standard deviation and JPEG quality. Also store two phone registration offsets and the shared brightness gain. Record the lighting tint, ambient and key intensity, light direction, fill and shadow settings, table brightness and RGB gains, robot tint and both surfaces’ roughness and specular values. For each cube store pigment gains, face orientation, markings and finish. Encode categorical choices consistently, with masks for unused reference slots. The two camera records use 14 numbers each. With two phone offsets and the common brightness gain, this adds 31 values before lighting, surface and cube settings. These settings are available to the expert even when its geometric controller can ignore them.
- **Stable indexing.** Keep supplies in their initial randomized body order, independent of target cell order. The eight rows never get rearranged as cubes move. Keep reference appearances in a separate array. Do not encode a solution, cell-to-supply assignment, pick order or preferred grasp. Width, height, total count and deadline follow from the grid. Fixed constants such as cube edge, camera cadence, nominal servo tables and the two nominal site anchors belong in the environment configuration.
- **Serialization.** Save field names, shapes, units, encoding, normalization and version with each dataset and checkpoint. Record actual values, including any legitimate neutral draw. Independent jitter uses `rho = 0`. Verify that round-tripping the record reproduces the same wall and settings.

### Which noise information is visible?

A draw that defines the episode belongs in the context. A new random sample at a command or exposure stays private, even when generated in advance.

| Visible to the expert and first policy | Private to the simulator |
|---|---|
| Fixed motor bias, delay, jitter standard deviations and time correlation | Actual per-command jitter, innovations, gate state and any future disturbance |
| Fixed jaw readout bias and arm sensor noise scale | Individual sensor errors and clean-minus-noisy residuals as labels at inference |
| Exposure, blur, balance, JPEG quality and image noise scale chosen at reset | Pixel noise arrays for each frame and future images |
| Accepted wall, supply and initial poses | RNG seeds, random tapes, intervention schedules and future body trajectories |

For example, with nominal calibration, a +2° shoulder-pan bias and a three-control delay, the controller can request 38° for a desired 40° target about 100 ms later, subject to slew limits, clipping and the native servo. If the jitter standard deviation is 1.5°, it can reduce approach speed near contact. It sees the consequences of each noise sample through feedback. It never receives the sample itself. Do not redraw a parameter on a retry, camera read, expert takeover or policy replan.

### Simulator and command contract

Use one right arm in [Home Copy PILOT][scene] with baseline, servo, refined, photometric and phone profiles merged in that order. Preserve native encoder quantization, servo delays, compliance, gravity, joint limits and the passive 3 mm jaw slide. Validate forward and inverse kinematics against real simulator link transforms. Use geometric centers, the scaled rounded hull and its local pose. Convert metres to millimetres and apply the PILOT zeros exactly once.

- **Cadence.** Settle for 120 physics ticks, then run at 240 Hz with one fresh feedback command at 30 Hz for every controller. Call `sim.step(action, ticks=1)` once, then `sim.step(None, ticks=1)` seven times unless terminal. Inspect every substep. At reset fix `T = 15 + 30 × N` seconds, `30T = 450 + 900 × N` controls and `240T = 3,600 + 7,200 × N` scored physics ticks. Count only required replica cells. The number of loose cubes, spares, completed cells, regrasp attempts and repairs never affects `T`. For `[5,1,2]` the budget is **255 seconds, 7,650 controls or 61,200 scored ticks**. Derive all buffers, noise streams, fixture deadlines, logs and timeout checks from that horizon. Prefix, takeover, retries, withdrawal and final dwell share one clock. Score the last eligible tick before timeout.
- **Arm.** Use shoulder pan, shoulder lift, elbow flex, wrist flex and wrist roll in that order. The controller issues five absolute arm targets and a close intent. The adapter delivers one six-vector of five physical follower degrees and native jaw percent to Home Copy. Intersect console limits with `(bounds − zero) / scale`. Cap expert changes at `[3,4,4,3,3]°` per control in reported coordinates, anchored to the last issued target before disturbances, or bounded feedback at reset. Check requested and issued changes independently, including retreat and the first loaded command.
- **Jaw.** Preserve the binary close intent and map closed/open to 10%/48% of mechanical travel. Slew by at most ten travel percentage points per control from the preceding jaw target, initially the home reading. Clip the reported reading to 0–100. Never actuate the passive slide. Verify actual opposing contact, retention and release.
- **Expert command access.** Use exact current physical feedback and the fixed episode record. The expert must reconstruct pending arm targets from the last issued commands, reset history and the known delay. The simulator owns the real queue and keeps future noise private. Only ordinary arm and jaw commands affect the scene. No direct writes to bodies, drive internals, contacts, scoring or clocks. No attachments, teleportation or reset-based recovery.

## 5. Learning manipulation first and estimating hidden parameters later

These stages describe the proposed training design. This experiment provides the simulator and teacher interfaces.

### Wall representation

Use `wall[column, level]` in chair-left to chair-right and bottom-to-top order. The five classes are empty, blue, green, red and yellow. Preserve all 40 cells including padding. This represents color order, shape and width exactly. Keep physical placement and rendering separate from the symbolic goal.

For the proposed learned representation, train an encoder from the exact grid to `z_wall` and a decoder from that code alone to 8 × 5 × 5 logits. Minimize per-cell cross-entropy with separate accounting for occupied and empty cells so padding cannot dominate. Compare with conditioning directly on the grid. Report exact whole-wall reconstruction, occupancy, height and color errors on held-out shapes and color arrangements. Include reversed profiles, repeated colors and goals differing by one cell. Save the encoder and decoder versions together. Keep the lossless grid available as a baseline if compression loses detail. Expert success always uses the exact goal.

### Access by stage

| Stage | Controller input | Learning and evaluation |
|---|---|---|
| 1. Code expert | Exact goal, full episode parameters and current privileged physical state | Act without scanning. Adapt control to the actual episode and provide physical demonstrations, including recovery, under the shared randomizations. |
| 2. Privileged policy | Delivered phone and wrist RGB, measured joints, jaw and command history, plus the true fixed episode context including the goal grid or its encoding | First learn manipulation with the parameters supplied. Keep live simulator object poses, contacts and progress labels outside the actor. Compare against a policy trained with the same observations but no supplied context. |
| 3. RL with hidden parameters | Only causal observations, its own past actions and memory. A learned estimator can supply estimates and uncertainty to the manipulation policy. | Replace true context with estimates. Learn where to look and which safe actions reveal information needed to finish. Evaluate from reset with all privileged actor inputs removed. |

For the learned policy, keep 16 causal issued-command/feedback pairs with validity bits and previous close intent. The policy may use longer recurrent or episodic memory for the reference and accumulated evidence. In stage 3 the estimator predicts the wall code from camera and action history. Decode that prediction with the same wall decoder and compare it to the exact grid only during training and evaluation. The proposed transition is to initialize from stage 2, train the estimator on causal prefixes and progressively mask true parameter groups until all are hidden. Provide explicit masks when context is partially supplied. Evaluate fully hidden episodes throughout. Hold the physical randomization distribution fixed across stages.

**What RL should learn.** Use the two views together to resolve occluded colors and column heights. Use ordinary reaches to estimate lag and calibration, and safe grasp, lift and correction responses to estimate load and friction. Preserve uncertainty when different parameter combinations explain the same motion. Predict effective motion or slip where exact parameter recovery is ambiguous. Avoid forcing the robot to probe every rendering or material variable.

**Proposed reward.** Make exact stable completion the main objective. Reward net increases in supported, correctly colored cells and alignment. Reverse progress credit if a placement is lost. Test a small, bounded bonus for improved wall reconstruction and better predictions of motion or slip from causal history. Give no repeated credit for revisiting the same view, regrasping the same cube or undoing and rebuilding the same progress. Penalize unsafe contact, reference damage, collapse and wasted time. Keep the independent success test in §9 unchanged. Compare task-only and information-seeking rewards on paired layouts.

**Prevent leakage.** Simulator truth may supervise an estimator, decoder, reward or training-only critic. The final actor receives no exact context, goal encoding from truth, initial object list, simulator IDs, privileged masks, true task-dependent deadline, reward decomposition or clean physical state. The deadline reveals the required count through `T = 15 + 30N`. Use elapsed time if needed. Do not feed a privileged reward back as an observation. Check that changing a hidden record while replaying the same observable prefix cannot change the actor’s output distribution.

### Exact imitation targets for demonstrations and DAgger

Use the same stateless decision function from §6 for every demonstration step, isolated DAgger label and action in an expert continuation. Query the exact pre-action snapshot reached by the acting controller, including when the student has acted alone until this point. A label-only query must leave the simulator, observation buffers, command history and random streams unchanged. If the student acts, only its executed command enters the live history. A hypothetical expert command enters a branch history only when executed in that branch.

1. The expert compensates for known dynamics when choosing its action. At control `t`, store the bounded, issued arm target in reported degrees `u[t]` and the binary close intent `close[t]`. This is the supervised action. If adapting the old controller that works internally in physical degrees, convert its bounded output `p[t]` once using `u[t] = (p[t] − c) / g`. Log the decoded jaw percentage separately so the common slew decoder can be checked.
2. The simulator queues the corresponding physical arm target `p[t] = g × u[t] + c`. Preserve already pending targets. Apply added bias, eligible jitter and clipping at arrival, then native encoder quantization and servo dynamics. The jaw follows the common decoder immediately at the wrapper level. Retain native jaw dynamics. Record the issued target separately from what reaches the servo and what the arm does.
3. Use same-index arm regression and close-intent supervision for valid expert decisions. Replace the [old arrival-aligned loss][loss] and [nominal teacher continuation][branch]. Never shift the label by the delay, subtract the bias again, relabel using a pending student target or train on disturbed servo inputs. Every branch uses its own physical contacts to update jitter suppression. Match the live expert and restored branch on the first issued action and subsequent execution.
4. Run all controllers at **30 Hz only**. Read fresh feedback each control, issue one action and replan at the next control. Use this cadence in expert development, takeovers, demonstrations, DAgger, RL and evaluation. Keep the policy architecture open. Any reused network must accept the wall task and episode context, replace incompatible two-object heads and separate normalization from Home command limits.

### Camera checks

The expert starts without scanning the reference or waiting for camera visibility. It can take over during a future policy’s scan. Physical alignment checks after each placement remain mandatory. Apply the full randomized observation pipeline from the first episode, even when the geometric expert ignores images. Preserve camera timing and appearance draws in the record.

Preserve both unmasked [timed camera streams][streams]. Keep the sideways 1280 × 720 phone view, linearly resize it once to 640 × 480, then area-resize it and the 640 × 480 wrist view to 192 × 144. Preserve full RGB, visible arm and wrist distortion. Nominal capture is every eight physics ticks with a 13-tick delivery lag. At tick 120 expect exposure 104 delivered at 117. Record exposure, delivery, sampling time, repeats and age.

Test paired goals with identical loose cubes and silhouettes but different arrangements of the same colors. Verify that the learned policy uses both cameras to uncover the full reference across the episode. A cell may be clear in either camera. Compare active sensing with fixed views and with the true context supplied. Separately vary friction or motor lag on visually matched layouts to measure adaptation from action feedback.

## 6. Stateless expert and cold takeover

### Infer the phase at every decision

**Hard requirement for DAgger.** At each 30 Hz control, let `x_t` be the current observation and the read-only privileged simulator state available to the expert. For a fixed expert revision and configuration, both phase and action must be deterministic functions of this input alone.

```text
phase_t  = infer_phase(x_t)
action_t = strategy[phase_t](x_t)
```

The expert may choose different strategies for approach, closure, lift, carry, placement, withdrawal, alignment checks, nudging and recovery. For example, use measured pad loads, the cube’s pose relative to the hand, its support contacts and its distance from the intended cell to distinguish lifting from placement. Infer the phase again on the next call. If several interpretations fit, use a deterministic decision rule based on current evidence and the safety priorities below. No scan or new camera exposure is required.

- **Allowed inputs.** Use the exact goal and realized episode parameters, current physical measurements, elapsed and remaining simulator time, and the permitted causal command, feedback and contact evidence already supplied in the current snapshot. These records must be available under the same rules when the student acted before the query. Reconstruct pending arm commands from actual issued commands and the known delay. Keep private fields and future noise inaccessible under §4.
- **No private expert memory.** Never carry forward a phase, phase age, chosen body or cell, waypoint, plan, retry counter, controller integral, correction offset or nudge state. Recompute any needed quantity from the allowed inputs. Do not move expert bookkeeping into the environment, an observation field, a global variable or a log. A phase recorded for evaluation must never become an input. Use deterministic tie-breaking for equivalent cubes and routes.
- **Query independence.** A first query halfway through a student rollout must work with no earlier expert calls. Repeated, skipped, reordered or interleaved queries must have no effect on the answer for a given snapshot. Temporary calculations within a call are permitted. The simulator owns physical continuity, and the evaluator owns audit records.

### Statelessness acceptance tests

1. Freeze a pre-action snapshot. Compare the continuing expert, a newly constructed expert, repeated calls on independent copies, and a query after unrelated states from another episode. Require identical inferred phase, all five bounded reported arm targets, binary close intent and any stop decision. Check that the input and live simulator remain unchanged by each query.
2. At every control of the test rollouts, compare with a fresh expert before advancing physics. Include student or scripted prefixes with no prior expert calls, pending commands, ambiguous phase boundaries, partial grasps, disturbed supports, interrupted nudges and retries. Compare uninterrupted execution with a rollout that reconstructs the expert on every step under identical simulator conditions.
3. Retain the strong-noise regression at seed `82000`, zero-based control index `1`. Versions 147, 161 and 175 chose `launch` when continuing and `transit` when queried fresh on the identical snapshot. Their shoulder-lift targets differed by about 4.095°. Recreate the snapshot from the original reset and first issued command. Require agreement without prescribing either old answer. Also test the revised expert’s own rollout from reset.

**Qualification requires zero mismatches.** Log the first differing input snapshot, inferred phases and outputs. A successful cold takeover alone cannot establish statelessness. Earlier stateful scores remain historical results. Requalify the revised expert before claiming compliance or using its actions as DAgger labels.

### Adapting decisions to the sampled episode

| Known parameters | Expected change in expert behavior |
|---|---|
| Wall geometry, colors, initial supply and placement | Choose construction order, grasp faces and clear routes to the next supported cell. Update from live measured positions after the first motion. |
| Base shift, initial joints, gains and offsets | Recompute the reachable workspace, calibrated command bounds, inverse kinematics, staging and withdrawal. |
| Motor bias, added delays, stiffness and damping | Compensate predictable offsets once in the correct coordinates. Predict motion still in flight, slow approaches and allow settling before issuing another correction. |
| Jitter strength, sensor uncertainty and jaw readout bias | Adjust control lead, evidence windows and confidence margins. Cross-check a reported opening against the physical grasp. |
| Shared wood friction, jaw and table friction, mass | Reconsider grip retention, carry acceleration, release height, nudge speed and stopping distance. Regrasp when the intended interface is unlikely to slide safely. |
| Visual parameters | Make them available for observation processing and calibration. With privileged geometry and identical physics a change in image brightness alone should not change the expert’s commands. |

Before qualification, run paired cases with the same wall, layout and disturbance innovations while varying one relevant parameter at a time. Log the parameter, the decision affected, measured motion, first error and outcome. Compare an informed expert with the same controller using nominal parameter assumptions under the same randomized plant. Use this to distinguish useful adaptation from simply accepting extra inputs.

### Progress and recovery

Reconstruct progress every control from the physical scene. A new expert must be able to take over at any control with no trusted phase counter. Prioritize immediate safety, stable work already done, a retained load, a viable partial grasp and then a fresh approach. Preserve valid progress even when it differs from the original plan.

| Evidence | Action |
|---|---|
| Empty hand, correct partial wall | Match bodies to cells one-to-one. Build only on verified supports. Prefer lower levels first. Choose among supported cells using reach, approach clearance, future access and stability. Leave a withdrawal path. |
| Near a cube or already through a waypoint | Skip cleared waypoints. Choose a viable face and check the loaded route through release before closing. Adjust yaw, tilt and finger orientation for neighboring columns. |
| One jaw touching or partial closure | Slow down and recenter within the capture region. Continue closing if viable. On empty closure or a jam, reopen safely, rise, reacquire and change the failed approach. |
| Loaded or off-center grasp | Verify opposed loads and stable hand-relative motion. Carry using the measured grasp transform, including tilt and slip. Avoid discarding a good grasp to center it. Stage and regrasp only when necessary and both legs are feasible. |
| Slip, drop or shifted support | Stop transport. Stabilize or lower a retained load. Reacquire a fallen cube once settled. Follow measured supports within the grid limits. Repair an out-of-place support before adding weight. |
| Placement or release underway | Approach gently. Center before unloading. Confirm support, open, check separation from both pads and withdraw without dragging. A stuck release requires a changed unload or retreat. Recheck after the hand clears. |
| Displaced neighbor, loaded lower layer or wrong color | Check the whole affected structure. Correct an exposed face directly if the loaded column and neighbors can remain stable. For a trapped body, a wrong color or excessive risk, remove only the necessary cubes top-down to clear staging sites, repair the error and rebuild. |
| Correct and stable copy | Clear the arm and maintain quiet until independently scored. Preserve any valid dwell already accrued. |

Use tolerance bands for reach, speed, capture, overlap and clearance. Derive any persistence, hysteresis, retry counts and elapsed maneuver time from the permitted evidence in the current snapshot. When the evidence is insufficient, reassess the scene using the safety priorities above. A timeout triggers reassessment. Time alone never proves a grasp, placement or release. Detect a stall over a window covering added lag and native settling. Bound lead, saturation, corrections, retry counts and phase deadlines before qualification. Change the approach, angle, speed, staging plan or target on a retry. Log the cause and outcome. Stop safely on invalid state, unsafe force, demonstrated unrecoverable geometry or exhausted time.

**Simulator continuity.** Preserve the last issued command, pending queue, servo filters and fractional delays, velocities, jaw target and slide, contacts, disturbance process, observation buffers, physical contact history and scoring clock. If restoring the simulator requires replaying a prefix, use recorded actions in isolation. Never restore or warm up expert memory. The expert receives only the allowed snapshot fields. Compare loaded, releasing, nudging and mid-dwell continuations with uninterrupted execution. Never call `place_arm` to resume. Keep 30 Hz feedback in future branches as well. If later requested, branches last at most 30 commands or the remaining episode, whichever is shorter. Use the same live randomized plant in branches and avoid double motor compensation.

## 7. Mandatory alignment check and careful nudging

**Never add another cube until the previous placement has passed a fresh physical check.** A failed check permits further corrective actions, including a loaded-layer nudge, removal and regrasp. Inspect before release, after unloading, after withdrawal and after each correction. Check the base row too. Reopen any previously accepted cell that moves. Track the contact chain across columns. The cube most in need of correction can be several contacts away from the last release. An independent monitor detects each release onto the copy site and records the check, any repair and its outcome before the next constructive pick.

For each occupied cell measure horizontal center `p`, intended grid center `g` and the actual supporting cube center `s`, all in table XY. Log signed X/Y offsets as well as norms. For a base use the table and grid. For upper levels evaluate both `‖p − s‖` and `‖p − g‖`. Check same-row spacing, depth, elevation, tilt, yaw modulo 90°, face overlap, linear and angular speeds, contact loads and movement of all lower cubes. At each interface project the mass-weighted center of the entire supported substack onto the support plane. Require it inside the overlap polygon with a positive safety margin. Never rely on side contact to replace support.

**Find the alignment that gives the best chance of finishing the wall.** A small error near the base may prevent several later placements. A correction can also damage a stable wall. The values below are experimental starting points. Measure whether making another correction now improves the probability of placing the next cube and completing the full three-second dwell.

| Development measurement | Initial value to evaluate |
|---|---:|
| Target adjacent-level horizontal error | ≤1 mm |
| Maximum adjacent-level horizontal error | 2 mm |
| Maximum horizontal grid error, including bases | 3 mm |
| Maximum error of the horizontal vector between adjacent same-row cells | 3 mm |
| Maximum absolute center-height error | 2 mm |
| Maximum tilt from upright and face yaw error modulo 90° | 3° and 5° |
| Minimum projected substack center margin inside supported overlap | 2 mm |
| Quiet interval after each placement or correction | 24 consecutive physics ticks with the arm clear and final speed limits met |

Compare first placement, one correction and multiple corrections on matched development scenes with identical disturbances and clocks. Measure the settled error before and after each attempt, then again at the end of the dwell. Report the median, 95th percentile and maximum of each wall’s worst adjacent-level and grid errors. Report base-only rows separately. Include completion, collapse, timeout and retry counts alongside precision so failed builds cannot disappear from the comparison.

Use matched development cases to vary the tolerated offset by level, number of cubes still to be added above it, side contacts and friction. Compare accepting the placement, correcting it directly and rebuilding. Measure later placement success, support drift, whole-wall completion, collapse, retry cost and remaining time. Give lower supports tighter limits where the evidence warrants it. Choose by safe whole-wall completion first, then residual error and time. Test cumulative lean even when each pairwise offset is small. Keep the zero-gap geometry and independent physical validity checks fixed. Freeze the resulting tolerance schedule and scorer before qualification.

### Correction policy

1. **Choose the cube to correct.** Compare the latest placement, every disturbed neighbor, the lower supports and any group that moved together. Rank corrections by the stability of the entire wall and access for the remaining placements. Recenter through the existing grip when possible. After release, a direct nudge may target any accessible layer, including a base carrying several cubes. Check for motion transmitted into the adjacent column and for relative slip above the target. No automatic dismantling is required.
2. **Check the contact path.** Approach an exposed face with one pad at low speed, below the target cube’s midpoint where clearance permits. At zero gap, never wedge a finger between columns. Consider a front, rear or end-face push. Predict swept clearance, tipping margins and the motion of the loaded substack through braking and retreat. Use an independently verified staging path and partial dismantling when direct correction is too risky or a face is blocked.
3. **Account for friction and lag.** Use actual static and dynamic coefficients, the simulator's material combination behavior, mass, support load, drive stiffness, damping, fixed bias and total lag. Estimate breakaway and tipping margins for the intended interface and those below it. With slippery wood reduce speed, travel and lead, then brake earlier. With high stiction increase the probe only within a verified load envelope. Stop on unplanned motion of a support. For a planned lower-layer correction, bound the intended translation and the relative motion of every cube riding above it. Avoid accumulating commands against a stuck cube.
4. **Probe, unload, measure.** **Keep added motor jitter active throughout ungrasped nudging**, including direct lower-layer corrections. Preserve bias, delay and the native servo. Use ordinary capped joint targets. Start development with a requested pad advance no larger than `min(0.5 mm, remaining error / 4)` per probe. Actual pad travel can differ from the request. Account for encoder resolution and pending motion. Verify contact on the intended face, unload, let outstanding commands and slip settle, then measure the whole wall again. Observe contact impulse and motion at 240 Hz. React at the next 30 Hz control. Never grant the expert a faster control channel.
5. **Bound the attempt.** End the probe on acceptance, excess load, unsafe tilt, unintended displacement, growing error, harmful contact, loss of support margin or sign reversal. Recheck every affected body after settling, including neighbors displaced by correction itself. Do not push back and forth. Allow multiple correction cycles within the remaining clock. Start by testing up to three probes from one approach, changing strategy sooner after two without improvement. This local limit applies only to that approach. If needed, change contact face, regrasp, stage or rebuild, then remeasure and retry. Record diminishing returns and reserve time for remaining cells, withdrawal and dwell. Calibrate force, impulse, speed, travel and stopping-distance limits on isolated development fixtures under full randomization before attempting loaded-wall nudges. If no safe bound is available, abstain from that push and log the reason.

For each attempt distinguish a fresh placement correction, a neighboring-cube repair, a loaded lower-layer nudge and a dismantle/rebuild. Record the target body, the load above it, all affected columns, the suspected interface, planned direction, commanded and realized travel, peak loads, predicted stopping distance, before/after errors for every layer, neighbor drift and recovery choice. Demonstrate actual successful nudges on correctable cases at low, nominal and high friction. Separately verify refusal of unsafe pushes. Regrasp-only success cannot establish nudge capability.

## 8. Shared randomization recipe and source status

**Implementation.** The PILOT simulator provides the calibrated plant. The experiment’s `params.py` draws the episode record, `plant.py` applies physical settings, `environment.py` handles actuation and feedback, and `vision.py` handles cameras. The [trainer’s domain code][domain] informed the optics and surface recipe. Verify each applied value against the simulator.

**Common schedule.** Every episode from the first development case onward draws all randomizations together, including demonstrations, policy training, RL, recovery fixtures and evaluation. Keep every family active in matched cases. Draw from independent seeded streams unless coupled below. Use a private copy of PILOT per episode. Record configured and realized values and hold them through handoffs and retries. Never retune the calibrated simulator to increase expert scores.

### Motor disturbances

Use one independent fixed uniform bias per arm joint within the half-widths below, and one shared uniform integer delay per episode, inclusive, in **30 Hz controls**. Queue issued physical targets, holding the reset target until the queue fills. Add bias and current eligible jitter on arrival, clip to nominal physical limits, then apply [HomeServo][servo] once. The jaw bypasses this extra arm wrapper. Preserve native servo dynamics in all conditions.

| Tier | Bias half-width in degrees | Jitter standard deviation in degrees | Added controls |
|---|---|---|---:|
| Moderate | 5 each | 0.1 each, independent per control | 0–4 |
| Strong | [3, 10, 8, 3, 6] | [1.5, 5, 5, 3, 5] | 0–4 |
| Very large | 1.5 × strong | 1.5 × strong | 0–6 |
| Extreme | 2 × strong | 2 × strong | 0–8 |

Use one active motor tier on every episode. These are alternative severity levels of the same disturbance. The shared post-grasp rule below governs when jitter is applied. For strong and above start with stationary Gaussian noise per joint. Update `e[t] = 0.8 e[t−1] + 0.6 σ z[t]` with independent standard normal innovations. Include both bias signs, alternating signs, maximum delay, simultaneous extremes and clipping. Keep the raw noise stream advancing throughout.

**Jitter until verified grasp.** Require eight consecutive physics ticks of opposed loaded contacts from the two jaw links on the same manipulable cube, with normal impulse above `1e−8` at both pads and negative inward-normal dot product. Empty closure, a single touch, split contacts on two bodies, a nudge or contact with the reference cannot qualify. Audit transient pinches and table-pinned false triggers against hand-relative motion and lift-off.

At the next command application suppress only added time-varying arm jitter. Preserve bias, delay, clipping, queue, readouts, native dynamics and scoring. After eight consecutive ticks without opposed load resume jitter at the next application unless that released cube remains supported at the placement site through withdrawal and settling. End the exception on support loss or as soon as withdrawal and the bounded settling check finish. Re-enable jitter before any new approach or ungrasped nudge. A one-pad push never extends the release exception. Allow queued motion to settle before contact. A completed column must never suppress jitter for the rest of the episode. Each new grasp qualifies independently. Audit gate transitions around slips, regrasp, support loss, nudge, takeover and release. Use this same rule on every scored episode.

**Track the particular cube.** The simulator maintains consecutive-contact counts per supply ID for the shared jitter rule. Never combine loads across cubes or infer suppression from the existence of any stable stack. Associate withdrawal with the last verified cube and its actual support chain, including a table-supported base. Use measured clearance, support, motion and a bounded settle interval. The simulator must apply the same rule without reading an expert phase name or policy intent. Freeze the release window and clearance limits before qualification. Include a two-placement trace that shows jitter resuming between picks, a one-pad correction under jitter, and a new eight-tick qualification for the second cube. Recompute those transitions in the offline auditor.

### Contact, physics, sensing and appearance

The [older Tower stress test][stress] varies friction by ±20%. The Home recipe expands it to **±30%**, consistent with the [earlier domain recipe][domain]. Draw independent uniform multipliers from 0.70 to 1.30 for wood, jaw and table. Apply one factor to both static and dynamic friction of each material. Keep restitution fixed. These are [material inputs][materials]. Verify effective wood–wood, jaw–wood and table–wood behavior in controlled slip checks.

| Material | Static nominal → range | Dynamic nominal → range | Restitution |
|---|---|---|---:|
| Wood cubes | 0.45 → 0.315–0.585 | 0.36 → 0.252–0.468 | 0.04 |
| Jaw | 0.40 → 0.280–0.520 | 0.34 → 0.238–0.442 | 0 |
| Table | 0.45 → 0.315–0.585 | 0.36 → 0.252–0.468 | 0.02 |

**One wood draw per episode.** Every reference, loose, held, staged and placed cube uses identical static and dynamic wood coefficients, regardless of color or position. Keep them fixed through handoffs and retries. Verify equality on all actual collision hulls at reset and replay. Apply this rule in every run, including diagnostics. Keep 0.8× and 1.2× regression points and all eight low/high combinations of wood, jaw and table, especially high wood friction on a slippery table.

| Family | Draws and checks |
|---|---|
| [Transfer][transfer] | Common extra servo delay of 2–6 **physics ticks** across six channels, phone registration ±6 px per axis and common brightness 0.80–1.10×. Use the Home harness integer delay. The Tower script uses a continuous draw. |
| Joint calibration | Per joint gain `g` 0.94–1.06 and offset `c` ±6°. Convert reported `u` to physical `g u + c` at reset and execution. Intersect nominal limits `[L,H]` with `[gL+c,gH+c]` for issued physical targets. Scale expert caps by `g`. Invert calibration before adding readout noise. |
| Folded start | On every reset perturb pan ±16°, shoulder `s` from −12° to +26°, elbow ±7° minus 0.25s, wrist flex ±8° minus 0.30s, roll ±18° and jaw −2 to +9 native points. Validate feasibility. |
| Base and mass | X, Y ±5 mm each. On every reset add independent XYZ shifts up to ±(7, 7, 5.5) mm. Cube density 385–715 kg/m³ around 550. |
| Drive and sensing | Scale stiffness and damping independently 0.80–1.20× on all six driven joints in the effective servo. Preserve passive compliance. Jaw readout ±2 points, arm readout noise σ 0–0.35° with independent Gaussian samples per joint at 30 Hz. Share the reading between observation and history. |
| Cameras | Per local axis translate phone ±15 mm and wrist ±5 mm, rotation-vector components ±5° and ±10° respectively. Also draw an independent ±2.5 mm per wrist axis every episode. One focal factor 0.95–1.05 per camera. Solve the nominal phone pose before varying intrinsics. Rebuild wrist distortion. |
| Image effects | Per view exposure 0.65–1.35, channel balance 0.82–1.18, blur σ 0.25–1.25 px, noise σ 0–6 on 8-bit RGB, JPEG quality 55–95 and original highlight rolloff. Draw noise per exposure. Preserve identical corruption for repeated frames. |
| Light and surfaces | 2,800–8,000 K, ambient 0.55–1.45×, key 0.45–1.55×, tilt 0–45°, fill 0–0.5 and equivalent shadow scale 1–14. Table brightness 0.65–1.30×, channel gains 0.88–1.12, robot tint 0.85–1.15. Table/robot roughness 0.45–1/0.5–1 and specular 0–0.35/0–0.30. Cube pigment per channel 0.65–1.30×, visible faces, markings and plain, fine-grain or end-grain finishes. Preserve semantic colors and collision geometry. |

### Every episode uses simultaneous randomization

All families have a **100% enable rate**. Sample both wall sites, the wall and loose layout, joint calibration and folded start, base and mounting variation, motor bias, delay and jitter process, transfer, materials, mass, drives, sensing, camera geometry, lighting, surface appearance and image effects together. Keep every family enabled through qualification. Exact replay and fixed regression inputs preserve the originally randomized settings. Do not set aside clean or single-family episodes. Changing one variable for a matched comparison holds the other randomized values fixed.

**Severity.** Randomizing every family means drawing within its range. Individual draws need not be extreme. A sampled zero-control delay is legal. The default proposal drops the old clean motor slots and preserves the prior relative weights of the two active training tiers, five moderate episodes for every two strong episodes in expectation. Keep 1.5× and 2× strong as extra stress panels with all other randomizations active. Log the realized tier counts.

**Shared settings.** Sample a single jaw readout bias within ±2 native points per episode, covering the narrower transfer range without adding two biases. Keep the arm queue delay in control steps separate from the common transfer delay in physics ticks and the fixed native fractional servo delays. Apply phone registration once, then compose pose offsets and focal scaling without fitting the perturbation away. Apply common brightness before per-view effects. Hold image settings for the episode and draw fresh pixel noise only at a new exposure.

**Coverage.** Verify realized projections, sensor readings, contact properties, masses, stiffness and damping. Report ranges, quantiles, rejects, clipping and ineffective settings by height and motor tier. Preserve randomization during replacement draws. Never turn off a difficult family to obtain an accepted scene or a successful demonstration. Keep the direct supervision rule in §5 for all expert actions.

## 9. Independent success and failure criteria

Evaluate every physics tick, including the intermediate seven ticks of each command. Reconstruct from simulator evidence independently of expert phases and the jitter gate. Preserve all valid history across handoffs. Check the following conditions together.

- **Reference integrity.** Protect every reference body throughout. Terminate with failure if any reference center moves more than 10 mm from its settled initial pose, a reference column collapses or its original support structure changes. Detect an actual structure change from body identity, poses and support geometry. Log any arm contact and smaller movement. Never move the goal to follow a damaged model.
- **Exact copy.** Find a one-to-one mapping of distinct supply IDs to all required grid cells with correct colors and heights. Require a prior genuine grasp for each placed body, including valid prefix grasps. Confirm opposing loaded jaw contacts and hand-relative retention during transport independently from the jitter gate. Reject extras in the construction volume, spare props, duplicate assignments, wrong order, misplaced columns, gaps and bridges. Do not penalize untouched spares outside the construction volume.
- **Support.** Each base rests on the table. Every higher cube loads the upper face of its intended lower neighbor. Check top-face contact using the transformed hull, higher center, upward normal and actual contact position. Preserve the Stack checks for separation ≤0.01 mm, upward normal component ≥0.9, normal agreement with the supporting face >0.9 and distance to that face ≤1 mm. Check every horizontally adjacent pair for the zero-gap requirement in §3 independently of its center tolerance. Check all frozen alignment and stability limits from §7 at the same time.
- **Release and dwell.** Require **three consecutive seconds (720 physics ticks, equivalent to 90 controls)** with the entire replica valid, the gripper fully withdrawn and every replica cube clear of all arm links. Check withdrawal using geometric clearance from the whole wall, including fingertips, before starting the count. Each cube must remain at or below 0.01 m/s and 0.2 rad/s. Reset the count on any invalid tick. A shorter intermediate check never replaces the final dwell. Count success on the last eligible tick before timeout.
- **Behavioral audit.** Require a recorded post-placement check for every placement. Independently catch premature next picks, avoidable release of viable grasps, forced returns to completed waypoints, persistent oscillation, unsupported opening, unbounded stalls, unsafe pushes, cap violations even if clipped, privileged leaks and scorer mismatches. Report physical completion separately when an audit disqualifies it.

For each target size from one to eight including single-column regressions, verify the horizon from §4, including a takeover with exactly enough time for the final dwell and one with a single tick too little. Confirm the clock never restarts on a retry or depends on spares. Test 719 versus 720 valid ticks, takeover mid-dwell, a one-tick renewed contact, a moving lower cube under a still top, threshold equality and both sides of each boundary. Include a visually correct but unsupported stack, a correct top with a wrong middle, color duplicates and a perfectly aligned mirror image. Confirm that a reference cube can never be scored as supply.

## 10. Robustness and continued development

**Require 100% autonomous completion in every required condition for qualification.** An error recovered within the same episode may pass. A missed trigger, untested case or failed attempt prevents a full pass. A finite passed suite establishes performance on those cases only.

### Expert development work order

1. Freeze the simulator, geometry, task definition, clock and initial scoring contract. Verify units, pad geometry, jaw limits, shared wood friction, size-dependent clocks, the accepted height distribution, inventory, command continuity, deterministic restoration and scorer boundaries independently. Check serialization and readback of the shared parameters. Changing only the per-step noise seed must leave the fixed episode record unchanged. Noisy observations may differ. Verify that stage-specific inputs exclude all private fields.
2. Verify reproducibility under fully randomized resets. Check a first pick, a second pick, a one-pad nudge and the final withdrawn dwell for correct jitter transitions. Use matched loaded states under strong, 1.5× and 2× errors to compare fixed and feedback holds under the shared grasp rule. Log the longest quiet interval and each reset cause. Measure breakaway, stopping distance and support drift before tuning nudges.
3. Exercise the complete loop on small walls, then tall, wide and asymmetric ones. Include early trials of `[5,1,2]` with repeated colors, high friction plus maximum lag, and low friction plus drift. Test difficult cases before scaling up. Profile throughput and trace size. Keep artifacts in a fresh run directory with verified free space. Never overwrite another run.
4. For each failure or imperfect success, reproduce the same prefix and disturbances. Identify the first damaging decision or contact. Separate recovery from the last loaded state, alternative staging/regrasp within the remaining clock and earlier prevention. Test changed paths through ordinary actions. A successful continuation demonstrates feasibility. An impossibility claim needs a geometric or time bound covering the alternatives. Preserve unresolved cases and their original outcomes.
5. Change the controller, replay failures, check matched regressions and fresh layouts, then compare across moderate, strong and extreme stress. Keep the simulator, scorer and disturbances fixed within comparisons. Rank versions by the worst required completion rate, then recovery, lower 95th-percentile wall alignment error and matched completion time. Safety and audit violations disqualify a full pass. Generalize across nearby layouts. Never special-case seeds. Preserve the best tested fallback, its settings and trace evidence. Freeze a candidate before held-out scoring.
6. Independently validate a complete passing matrix. On interruption stop scheduling work and retain the last consistent state, completed cases, pending cases, known failures and best tested candidate. Keep student training separate from qualification.

### How to handle imperfect trajectories

Inspect mistakes even in successful episodes. Preserve the original trace and result for audit. Find the first decision that could have prevented the problem. Replay from just before it with the same remaining clock, pending commands, contact history and raw disturbances. Try alternative legal actions and test nearby layouts with fresh noise. Compare what a controller could know at decision time. A lucky alternative using hindsight about future jitter is weak evidence of a better strategy.

| Finding | Required action |
|---|---|
| Preventable expert error | Improve the controller and add a regression. Regenerate or relabel affected training segments under the corrected controller. Keep superseded mistakes out of default imitation targets. |
| Appropriate response to intrinsic difficulty | Retain the trajectory, including justified misses, retries, pauses and repairs. Keep successful recoveries eligible for imitation. Record the physical evidence, alternatives and reason the behavior was appropriate. Failed cases remain failures even if the expert acted well. |
| Mixed or unresolved | Separate the avoidable action from any valid recovery. Preserve the trace, flag uncertain segments and investigate further. A finite search alone cannot prove a mistake unavoidable. |

Keep formal qualification trajectories out of training regardless of outcome. Use independent training seeds for the same class of problem. Report preventable errors, justified recoveries and unresolved cases separately.

### Qualification matrix

Predeclare the fixed cases, development cases, separate sealed qualification seeds, layout rules, event evidence, branch points, safe next phases, numeric limits and timeouts. Pair layout and color seeds across applicable conditions. Use scripted prefixes under ordinary physics. Keep wall successes independent of historical Lift and Stack totals. Before freezing, define the reset vector, admissible supply regions for each width, staging sites, reference protection, measured alignment tolerances, retry rules, stopping limits and a reproducible trigger for each event.

| Required row | Goal |
|---|---|
| Shape regressions | Pass all of `[1,1]`, `[2,3,2,1]`, `[5,1,2]`, `[2,1,5]` and eight columns of height one. Include an all-same-color build. Run single towers separately as regressions. Preserve the complete randomized record for each fixture. |
| Shared randomized distribution | 100/100 from reset under §8 with all families active. Include matched adaptation checks and keep training seeds separate. |
| Randomized starts by severity | 100/100 each for moderate, strong, 1.5× and 2×. Pair the stratified layouts and other randomizations across tiers. |
| Stateless phase and action | Zero mismatches or query side effects across all tested controls under §6, including first queries on states reached by a student or scripted prefix. |
| Cold takeover | 100/100 per applicable phase per strong, 1.5× and 2× tier |
| Forced recovery | 100/100 confirmed recoveries per applicable fault per strong, 1.5× and 2× tier |
| Nudge robustness | 100/100 per strong, 1.5× and 2× tier. Include a fresh landing, a disturbed neighboring column, a loaded lower layer and multiple coupled displacements. Include opposing material extremes and maximum delay. Require real corrective motion on predeclared safe nudge fixtures and safe alternatives on unsafe fixtures. |
| Prior regressions | Preserve every original trace and pass each applicable regression. Include near-base supports, off-center loaded wrists, displaced blocks and missed withdrawal triggers. |

**Takeover phases.** Cover approach, descent, partial closure, loaded lift, carry, placement, release, withdrawal, alignment inspection, nudge, repair and final dwell. Use any 30 Hz control boundary. Cover early and late placements, both sides of each tolerance band, lower-layer nudges and partial dismantling. Replay a fresh expert from the same causal evidence. Check for unwarranted backtracking or stalls even on successful episodes.

**Faults.** Force missed closure, stalled approach, loss of loaded grasp, shifted support before release, stuck release, off-center landing, post-release slip, wrong-color placement, neighbor displacement after placement, a loaded lower-layer shift and nudge overshoot. Use reproducible bounded simulator-only interventions such as commanded mistakes, temporary stops or small impulses. Stop the intervention at handoff. Record intended and realized faults separately. Require physical evidence such as empty closure without opposed load, no progress over the lag window, verified loss of previously opposed load, measured shift or retention after opening.

**Eligibility and reporting.** Establish fixture eligibility before takeover. Leave time for a retry and all remaining dwell. Exclude only independently demonstrated impossibilities at fixture construction. Log missed triggers and invalid fixtures as incomplete. Count all subsequent drops, terminal losses, timeouts, safety stops and failed recoveries. Never replace a failure with a successful rerun. Any inspected formal miss becomes a regression. Use fresh held-out cases after a revision.

Compare nudging, direct loaded-layer repair and partial rebuilding on matched randomized cases. Include low-friction overshoot, high-friction sticking, support sliding first, blocked side access and a nearly complete five-high column. Include recoverable cases requiring more than one correction. Verify that the selected intervention reduces error for the wall as a whole and preserves or restores stable support. All comparisons use 30 Hz control and the same post-grasp rule.

For each row publish scheduled, attempted, passed, failed, trigger-missed, harness-invalid and untested counts, plus 95% Wilson intervals with denominators. Break down by shape, height, size, repeated colors, motor tier, friction and placement index. Log first-try completion, recovery conditional on failure, retries, stall time, slips, drops, clipping, interventions, nudge success and overshoot, peak support motion, final alignment, dwell resets, completion time and remaining budget. Archive hashes, seeds, body assignments, realized settings, commands, queues, raw and applied errors, contacts and before/after traces. Verify results offline. Simulator performance does not establish hardware performance.

[loss]: https://github.com/pakhomovee/embodied-ai-vlm/blob/7cd3fe6d5a940af77d1ce86c755b978d8606cc8c/experiments/dagger-motor-history/trainer/src/so101/policy/multitask.py#L162-L188
[branch]: https://github.com/pakhomovee/embodied-ai-vlm/blob/7cd3fe6d5a940af77d1ce86c755b978d8606cc8c/experiments/dagger-motor-history/trainer/src/so101/trainer/parallel.py#L228-L251
[main]: https://github.com/pakhomovee/embodied-ai-vlm/tree/8308d80e903afd0bba0706a15628c08888dc04ce
[scene]: https://github.com/pakhomovee/embodied-ai-vlm/blob/8308d80e903afd0bba0706a15628c08888dc04ce/src/so101/simulator/home_copy.py#L26-L63
[example]: https://github.com/pakhomovee/embodied-ai-vlm/blob/8308d80e903afd0bba0706a15628c08888dc04ce/configs/home_copy_build.json
[viewer]: https://github.com/pakhomovee/embodied-ai-vlm/blob/8308d80e903afd0bba0706a15628c08888dc04ce/scripts/home_copy_sim.py#L138-L146
[plan]: https://github.com/pakhomovee/embodied-ai-vlm/blob/8308d80e903afd0bba0706a15628c08888dc04ce/scripts/home_copy_plan.py#L7-L24
[task]: https://github.com/pakhomovee/embodied-ai-vlm/blob/8308d80e903afd0bba0706a15628c08888dc04ce/src/so101/simulator/home_copy_task.py
[phone]: https://github.com/pakhomovee/embodied-ai-vlm/blob/8308d80e903afd0bba0706a15628c08888dc04ce/src/so101/simulator/home_copy.py#L471-L506
[palette]: https://github.com/pakhomovee/embodied-ai-vlm/blob/4f22bfe1b21289571f51743ce34227536c193f0c/src/so101/policy/scripted/home_vision.py#L18-L20
[textures]: https://github.com/pakhomovee/embodied-ai-vlm/tree/8308d80e903afd0bba0706a15628c08888dc04ce/assets/home_copy
[streams]: https://github.com/pakhomovee/embodied-ai-vlm/blob/8308d80e903afd0bba0706a15628c08888dc04ce/src/so101/simulator/home_stream.py
[servo]: https://github.com/pakhomovee/embodied-ai-vlm/blob/8308d80e903afd0bba0706a15628c08888dc04ce/src/so101/simulator/home_servo.py
[stress]: https://github.com/pakhomovee/embodied-ai-vlm/blob/8308d80e903afd0bba0706a15628c08888dc04ce/scripts/home_copy_stress.py#L32-L50
[transfer]: https://github.com/pakhomovee/embodied-ai-vlm/blob/8308d80e903afd0bba0706a15628c08888dc04ce/scripts/home_copy_transfer.py#L38-L60
[domain]: https://github.com/pakhomovee/embodied-ai-vlm/blob/7cd3fe6d5a940af77d1ce86c755b978d8606cc8c/experiments/dagger-motor-history/trainer/src/so101/data/domain.py#L159-L184
[materials]: https://github.com/pakhomovee/embodied-ai-vlm/blob/8308d80e903afd0bba0706a15628c08888dc04ce/configs/home_copy_refined.json#L13-L15
