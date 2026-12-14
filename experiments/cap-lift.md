# Shampoo-cap Lift transfer test

**14 December 2026 · Local branch `codex/cap-lift` · Based on H0 at `0c39cc1`**

Use the same physical cap as a small transfer test before the course cubes arrive. Keep its results separate from course scoring. First test an unchanged cube checkpoint on the simulated cap. Then compare a cap-trained checkpoint between simulated and physical cap trials. A failure on the simulated cap already indicates a problem before any change in hardware.

## What is modeled

The [optional preset](../configs/lift_object/shampoo_cap.yaml) adds an upright, glossy burgundy cap with a pinched oval outline and radiused edges. In the supplied clip the top is clearest around 8.5 s, and the wall is visible around 2.3 and 6.1 s. The top spans roughly 54 × 37 mm against the ruler in the overhead frame. The top is closer to the camera than the ruler. I estimated **48 × 32 × 18 mm** for the outside dimensions using the side views as well. Height is the least certain dimension. Mass is **5.4 g**, supplied by the owner. Color, roughness, friction and restitution are estimates.

The [simulator](../src/so101/simulator/shampoo_cap.py) uses a dynamic convex outer envelope with effective density set from its volume. The bottom faces down. There is no modeled inner thread, underside cavity, flexible wall or measured mass distribution. The same vertices define the rendered surface, contact and minimum height after rotation. Seeding changes yaw and position inside the right zone. The augmented profile changes the color independently. To match a known layout, set `lift_object.xy_m=[0.25,0.12]` and `lift_object.yaw_deg=0` for the center and long-axis angle. Edit the preset before generating a new collection if the estimated dimensions need changing.

Lift's existing prompt remains the checkpoint routing key. The deployed actor sees front and wrist RGB and measured right-arm joints. The [scripted teacher](../src/so101/data/cap_expert.py) alone uses the settled pose to align the jaws across the narrow axis. It solves the arm pose from the URDF, approaches, descends, closes and raises through the normal six-target interface. Neither attachment constraints nor pose updates assist the grasp. Success still requires loaded opposing jaw contacts, 5 cm underside clearance and three continuous seconds of stable hold. The separate pickup metric requires 2 cm clearance for half a second.

### Fixed finger contact

The original URDF groups the right fixed finger and wrist camera bracket into a single mesh. Its convex hull fills free space between them. At seed 0, step 160, the original collision model registered loaded contact despite a visible gap of at least 4.35 mm at the fixed finger. For the cap preset only, [the station builder](../src/so101/simulator/station.py) splits the vertices at −39 mm along the gripper link's local Z axis and builds two convex collision shapes. The visual mesh and 87 g link mass stay unchanged. I checked the close-up and contact signals again and regenerated the demonstrations with this geometry. The cap and fingertip are still rigid approximations.

The default cube scenes retain their original physics. For an additional control with the original gripper, append `--env-override lift_object.split_fixed_jaw=false` to the standalone policy evaluation. The scripted teacher is calibrated for the split finger.

## Preview and record

From the project root with the usual SAPIEN renderer and FFmpeg installed, run the scripted teacher. Only the first trial is filmed.

```bash
uv run --locked python -m scripts.cap_lift --episodes 20 --video runs/cap-transfer/scripted-grasp.mp4
```

For manual practice or leader demonstrations, use the [Lift recorder controls](../wiki/simulation/tasks/lift.md). Manual cap recordings default to `dataset/sim/lift-cap/` and stay separate from the scripted training collection. Like the regular manual Lift recorder, this command stops at the 5 cm crossing.

```bash
uv run --locked python scripts/record_lift.py --seed 0 +lift_object=shampoo_cap
```

## Compare checkpoints on the cap

Use the H0 environment for a LeRobot checkpoint directory or a project `.pt` file. This example selects the cube H0 study checkpoint. Change `run` to `runs/bc-cap-v1/lift-CapACT-s42` to test the cap policy on the same seeds. Use separate output files for each policy.

```bash
run=runs/bc-h0-v2/lift-H0-s42
bundle=$(python3 -c 'import json,sys; print(json.load(open(sys.argv[1]))["checkpoint"])' "$run/best.json")
PYTHONPATH="$PWD:$PWD/src" scripts/h0/.venv/bin/python -m scripts.evaluate_policy \
  --checkpoint "$run/$bundle" --device cuda --env-override +lift_object=shampoo_cap \
  --seed-start 930000 --episodes 20 --output "$run/cap-evaluation.json"
```

Standalone evaluation requires the cap override. Training with the flag below automatically selects cap scenes for all rollout checks. Keep the model, camera mapping, action adapter and execution horizon fixed across the simulated and physical comparisons.

## Train a separate official ACT policy

On the GPU VM with this branch checked out, run

```bash
bash scripts/run_h0_vm.sh --task lift --cap-demos 40
```

This creates `runs/bc-cap-v1/`. The launcher verifies and reuses an existing `cap-demos/` directory there. To reuse the local ZIP, extract it into the study directory so `runs/bc-cap-v1/cap-demos/SHA256SUMS` exists. With no cap archive it verifies the usual simulation release, downloading it from S3 if necessary, and uses the Lift schema to generate new examples. Generation requires FFmpeg and ffprobe. The study never trains on the cube images or actions.

For an existing H0 checkout containing commit `0c39cc1`, the local handoff package `cap-lift-vm.zip` contains an incremental Git bundle and the verified demonstrations. After the current H0 job finishes, put the ZIP at `/workspace/cap-lift-vm.zip`. Use this once from a clean H0 checkout with the default study paths.

```bash
cd /workspace/embodied-ai-vlm && \
  unzip -n /workspace/cap-lift-vm.zip -d runs/bc-cap-v1 && \
  git fetch ./runs/bc-cap-v1/cap-lift.bundle refs/heads/codex/cap-lift:refs/heads/codex/cap-lift && \
  git switch codex/cap-lift && \
  H0_STUDY=runs/bc-cap-v1 bash scripts/run_h0_vm.sh --task lift --cap-demos 40
```

For resume, run just the last line from this branch. This path avoids S3. The usual H0 prerequisites and cached ImageNet weights still apply. The live view is available with `python3 scripts/plot_training.py runs/bc-cap-v1 --serve 8080` after the first evaluation.

The generator starts at seed 910000 and records attempts in `cap-demos/manifest.json`. It keeps successful three-second holds after replay from reset. Each retained example has pre-action images and joints, issued commands, diagnostic labels, controller identity and hashes. The LeRobot v3 collection under `cap-demos/sim/lift/` uses 640 × 480 front and wrist frames at 30 Hz. Seed 42 assigns 32 episodes to training and eight to validation. A 40-episode cache needs about 15.3 GiB of host RAM. The teacher follows one motion pattern, so recovery coverage is limited.

The [H0 recipe](h0-lerobot-act.md) trains a new ACT policy for 100,000 updates. It keeps the standard 100-action horizon, six selection evaluations and one development evaluation. The exported checkpoints, dashboard and ZIP live in this separate cap study. Repeat the same command at the same revision to resume. To check the pipeline cheaply, use `bash scripts/run_h0_vm.sh --task lift --cap-demos 3 --smoke --device cpu` in a separate smoke study.

## Local checks and interpretation

| Test | Result | Interpretation |
|---|---|---|
| Scripted teacher, seeds 0–19 | 19/20 full holds, 71.5–73.8 mm peak clearance on successes | Seed 14 reached opposing contact but failed to raise the cap |
| Augmented collection, seeds 910000–910045 | 40 holds, five timeouts and one unreachable pose | Only the 40 holds enter the release. All attempts are recorded in the manifest |
| Archived demonstrations | 7,108 training and 1,776 validation image pairs | All 40 reproduced their commands exactly, measured joints within 0.0001 and a successful hold on this Mac |
| Official ACT smoke test | Three verified holds, 666 image pairs, two updates, selection and development rollouts of three steps each, export and offline restart | Software check only. A separate 640 × 480 CPU optimizer update at batch size two also passed |

The standalone `shampoo-cap-40.zip` has SHA-256 `ed8cbb9c9d82a651261f47b838ceef62801c8993397645121f54af2b07260557`. The VM package wraps the same files plus the code bundle. Its outer checksum differs.

### Unchanged cube policy on three simulated setups

I ran the same cube-trained A0 checkpoint from epoch 20 with CPU inference on the Mac at seeds 930000–930004. It executed five of 30 predicted commands. The checkpoint SHA-256 is `8e2c4203af057d7bfcb1a83ab96b1316918e37773b965702df216218aba91e4e`.

| Scene | Contact | Grasp | Stable pickup | Full hold |
|---|---:|---:|---:|---:|
| Course cube, original gripper | 4/5 | 2/5 | 2/5 | 0/5 |
| Cap, original gripper | 1/5 | 0/5 | 0/5 | 0/5 |
| Cap, split fixed finger | 0/5 | 0/5 | 0/5 | 0/5 |

These are exploratory counts. The same seeds give identical cap placements across gripper variants, while the cube uses its own spawn distribution. The cube checkpoint struggled with the cap even with the original gripper and no hardware change. An unsuccessful physical trial with this checkpoint would tell us little about the simulation-to-hardware gap. First verify autonomous pickup on the simulated cap with a cap-trained checkpoint. No full cap ACT run or physical follower evaluation has been completed.

For the physical comparison, preselect several reproducible cap positions and long-axis angles, measure them relative to the station boundaries and reproduce them in simulation. Keep the closed face up. Use the same frozen checkpoint for each pair and record misses, jaw contact, pickup, height and hold separately. Keep video-based physical ratings distinct from simulation's impulse-based measurements. Report cap results on their own. They cannot establish course cube or Stack performance.
