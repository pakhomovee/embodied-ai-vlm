# Hydra configuration

For the [TA replay profile](../simulation/ta-refined.md) use `compose_run("sort_env", ["setup=ta_refined"])`, substituting `stack_env` or `lift_env` for the other tasks. [`ta_refined`](../../configs/setup/ta_refined.yaml) inherits [`ta_fixed`](../../configs/setup/ta_fixed.yaml). Each task loads its [session settings](../../configs/ta_session/) using the task defaults. Lift Hold inherits the Lift camera fit. Compose a task environment to include its session settings. Set `setup.cameras.front_edge_radius_px=null` to compare with the original course remap while keeping the other [camera settings](../simulation/camera-validation.md). The default `track1` and the older `ta` preset remain available.

Compose `gallery` or `render_lift` from the repository’s [configs directory](../../configs). Both select `setup: track1` and then apply the [appearance group](../simulation/appearance.md). Its defaults place the object catalogue under `setup.objects`, follower settings under `setup.arm`, lighting and physics under `setup.scene`, and camera hardware under `setup.cameras.rig`. The two commands share measurements, geometry and calibration. Portrait composition and Lift reset settings belong to their respective commands.

```sh
uv run --locked python scripts/render_lift.py seed=3 setup.arm.right_open_pct=30
uv run --locked python scripts/gallery.py 'setup.objects.catalog.red_cube.size_cm=[4,4,4]'
```

Hydra overrides apply to one invocation. Quote shell arguments containing brackets. Relative render outputs resolve from the working directory. Legacy command flags such as `--output` take precedence. Edit a value in its source YAML to change the default for all consumers. The [simulation index](../simulation/README.md) links each group to its parameter reference and drawing.

The [review preset](../../configs/review_lift.yaml) inherits the reconstruction config, selects the contact phase, and adds free-camera and preview settings. Its controls and overrides are documented in [Interactive review](../simulation/interactive-review.md).

Drawings are orthographic, with arrows terminating on the measured faces or datums. Each sheet gives the Hydra prefix. Units follow the key suffix. Unit conversion, quaternion algebra, index arithmetic and the measured expectations in geometry tests stay in code. The bundled URDF, calibration evidence and console are course inputs.

## Rendering and training devices

The high-fidelity presets inherit `renderer.backend: auto` from the [path-tracing config](../../configs/renderer/path_traced.yaml). Omit the override to let gallery, collection, reconstruction and review use the first working CUDA, Metal or LLVM variant. To reproduce a hardware-specific run, pass an explicit backend such as `renderer.backend=mitsuba_metal`. The [renderer guide](../simulation/gallery.md#which-device-renders-the-images) lists the settings and verification results. The [training compute config](../../configs/compute.yaml) controls the PyTorch device independently.

BC rollout evaluation and PPO use the low-fidelity raster appearance with SAPIEN physics. The task presets are `lift_hold_env` and `stack_env`. Set the learner device with `--device cuda` on the training server. If omitted, the selector tries CUDA, MPS and CPU in that order. SAPIEN's Vulkan renderer is configured independently. Run both the CUDA and rendering checks before training. [GPU preflight](../training/runbook.md#1-prepare-the-gpu-server)

The [GPU launcher](../../scripts/run_chunk_bc.sh) overrides the general BC defaults with batch size 32, two workers and 20 validation episodes every five epochs plus epoch one. The `chunk` group defines history stride, prediction horizon, execution length, previous-command conditioning and decoder shape. `bc.architecture=single` selects the legacy actor. `bc.phase_balance` and `bc.include_corrections` control sampling and Stack curation. The `bc_release` group in [download settings](../../configs/download_dataset.yaml) pins the curated LeRobot release. Both the simulation download shortcut and the training launcher check its checksum list. The launcher also verifies every selected local file before training.

Model size, joint limits, BC settings and PPO settings live in `configs/training.yaml`. For a single invocation, pass learner overrides such as `bc.workers=0` or `ppo.updates=10` after the flags. Pass task overrides with repeated `--env-override key=value` flags. Keep the same task overrides across BC validation, PPO and final evaluation for a comparable result. The trainers save resolved settings in `run.json`. The standalone evaluator uses its task defaults and supplied overrides, so repeat any nondefault settings from the chosen run. [Training settings](../../configs/training.yaml) · [Evaluation CLI](../../scripts/evaluate_policy.py)
