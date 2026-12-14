# Shampoo-cap Lift

Use the cap to test how well a policy trained in simulation transfers to the physical follower while the course cubes are unavailable. First measure how often the actor picks up this object in simulation. Then run the same frozen checkpoint on the physical cap at matched placements. Report the two scores separately from course Lift and Stack.

| Simulated object, closed side up | Scripted hold, seed 0 |
|---|---|
| ![Burgundy shampoo cap on the tabletop](../figures/cap-object.png) | ![The two gripper pads holding the elevated cap](../figures/cap-grasp.png) |

[Watch the scripted pickup and hold](../figures/cap-grasp.mp4) · [Experiment record and VM package instructions](../../../experiments/cap-lift.md) · [Course Lift](lift.md)

## What the simulator models

The [cap preset](../../../configs/lift_object/shampoo_cap.yaml) is opt-in on `codex/cap-lift`. The course environments keep their original objects and gripper. The recorded mass is **5.4 g**. The ruler and side views suggest **48 × 32 × 18 mm** for length, width and height, with the most uncertainty in height. The burgundy finish, friction, restitution and density distribution are estimates. The [rigid convex model](../../../src/so101/simulator/shampoo_cap.py) shares its surface between rendering, collision and underside clearance. It omits the cavity, threads and plastic flex.

The original collision shape spans the fixed fingertip and wrist camera bracket. At seed 0, step 160, it registered contact across at least 4.35 mm of visible free space. For the cap, the [station builder](../../../src/so101/simulator/station.py) separates those two shapes while preserving the visible mesh and link mass. To compare the original finger in a standalone policy evaluation, add `--env-override lift_object.split_fixed_jaw=false`. The scripted teacher requires the split finger.

The cap starts upright at a seeded position and yaw inside the right zone. For a known placement, use `'lift_object.xy_m=[0.25,0.12]'` and `lift_object.yaw_deg=0` after the preview command. XY is the footprint center in the [table frame](../station.md), in metres. Zero yaw points the long axis along X.

## Preview, train and evaluate

From the project root, preview the [scripted controller](../../../src/so101/data/cap_expert.py). It uses the settled object pose to plan a grasp across the short axis and sends bounded joint targets. The simulator scores the resulting contacts and motion. The first rollout is saved as a video.

```bash
uv run --locked python -m scripts.cap_lift --episodes 20 --video runs/cap-transfer/scripted-grasp.mp4
```

For manual practice use `uv run --locked python scripts/record_lift.py --seed 0 +lift_object=shampoo_cap`. The manual recorder stops at the 5 cm crossing and stores episodes separately in `dataset/sim/lift-cap/`.

On the cap branch, run the [official ACT recipe](../../../experiments/h0-lerobot-act.md) in a dedicated directory. Leave the cube study in its own checkout revision and finish it before switching branches.

```bash
H0_STUDY=runs/bc-cap-v1 bash scripts/run_h0_vm.sh --task lift --cap-demos 40
```

The launcher verifies `runs/bc-cap-v1/cap-demos/SHA256SUMS` if the collection is present. Otherwise it uses the curated Lift schema to generate a separate collection. Training uses only cap examples. The learned actor receives front and wrist RGB and measured right-arm joints. The Lift prompt selects the checkpoint. Only the scripted controller has access to the cap pose.

The training launcher evaluates on cap scenes automatically. For a standalone comparison, use the cap override explicitly. Repeat with `run=runs/bc-h0-v2/lift-H0-s42` for the cube-trained H0 checkpoint.

```bash
run=runs/bc-cap-v1/lift-CapACT-s42
bundle=$(python3 -c 'import json,sys; print(json.load(open(sys.argv[1]))["checkpoint"])' "$run/best.json")
PYTHONPATH="$PWD:$PWD/src" scripts/h0/.venv/bin/python -m scripts.evaluate_policy \
  --checkpoint "$run/$bundle" --device cuda --env-override +lift_object=shampoo_cap \
  --seed-start 930000 --episodes 20 --output "$run/cap-evaluation.json"
```

## Evidence from 14 December 2026

**Stable pickup** requires opposing contact with at least 2 cm of clearance for 0.5 s. A **full hold** requires 5 cm and the [Lift stability checks](lift.md#three-second-hold-for-policy-training) for three continuous seconds. The table shows local simulations on the Mac.

| Controller and scene | Seeds | Stable pickups | Full holds |
|---|---|---:|---:|
| Scripted controller on cap | 0–19 | 19/20 | 19/20 |
| Cube-trained A0 on cube | 930000–930004 | 2/5 | 0/5 |
| Same A0 on cap, original finger | 930000–930004 | 0/5 | 0/5 |
| Same A0 on cap, split finger | 930000–930004 | 0/5 | 0/5 |

The [demonstration generator](../../../scripts/cap_lift.py) kept 40 replay-verified holds from 46 augmented attempts at seeds 910000–910045. Five timed out and one was unreachable. Split seed 42 gives 32 training and eight validation episodes. The 8,884 pre-action RGB pairs at 640 × 480 and 30 Hz occupy 15.3 GiB when decoded into RAM. The teacher follows one approach strategy, so examples of recovery are scarce.

The five A0 trials per scene suggest that changing the object alone can impair acquisition. They are too few to estimate reliability. The cap ACT pipeline passed a small training run and a full-resolution optimizer step. Full GPU training and physical trials remain pending. For each matched physical trial, keep the camera setup and execution horizon fixed and score contact, pickup, height and hold from video. Label those ratings separately from simulator contact measurements.
