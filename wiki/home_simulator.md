# Home simulator for MT-01

**16 December 2026** · One right SO-101 follower, the overhead iPhone shifted left on the shelf, and the USB camera mounted on the **left side of the gripper**. The [offline launcher](../scripts/home_simulator.py) renders both cameras in SAPIEN. It needs no connected devices, policy weights or recorded episode.

## Run from the repository root

Use Python 3.12 and a Vulkan-capable GPU. On macOS, install MoltenVK once with `brew install molten-vk`. Both calibrations are included. From a fresh checkout, install the locked dependencies and render Lift and Stack.

```sh
uv sync --locked
.venv/bin/python -m scripts.home_simulator
.venv/bin/python -m scripts.home_simulator --task stack --layout 5 --out output/home-simulator/stack
```

Each preview command settles the scene, writes four PNGs and exits. Choose `--layout 1` through `5` from the [placement list](../scripts/mt01_home_scene.py). The default output directory is `output/home-simulator`. Use a separate `--out` directory to keep previous results. SAPIEN needs GPU access even without a window.

| Default Lift output | What to check |
|---|---|
| `phone.png` | 1280 × 720 pinhole view from the relocated shelf phone, before reprojection |
| `front.png` | 640 × 480 course view. The red cube is near pixel (115, 248) on the left of the frame. |
| `wrist_native.png` | 640 × 480 rectified left-mount view. The fixed finger is on the left, the moving finger on the right, and the red cube above them to the right. |
| `wrist.png` | 640 × 480 wrist view after the corrected home projection |

## Camera geometry

The table origin is on the chair edge at the base centerline. **X** points away from the chair, **Y** to the seated operator’s left and **Z** up. The [home scene](../configs/mt01_home.yaml) uses 29 mm cubes and a 166 mm wide × 164 mm deep tape opening centered at (250, 2) mm. Lighting and table appearance are approximate.

- **Top camera** — Use [home-side-20261215](../configs/mt01_home_front.json). The fitted optical center is (330.4, 216.0, 654.8) mm in table coordinates. The phone looks nearly straight down with a rotated landscape image. The fit holds the original shelf height fixed. [The renderer](../scripts/home_simulator.py) accounts for the phone orientation and lens model, then maps the image to the course view at cube-center height (14.5 mm). The preview uses nominal feed zoom 1.0. Objects above that plane can shift through parallax.
- **Wrist camera** — The [measured transform](../configs/mt01_home_wrist.json) locates the optical center at (−1.71, +66.76, −8.14) mm in the moving gripper frame. Use the full rotation and translation in `gripper_from_opencv_camera_mm`. Keep the native image unmirrored. The [wrist remap](../scripts/home_simulator.py) projects onto gripper Z = −110 mm using `home_plane_mm`, matching the corrected home console.

## Evaluate a policy

Call `reset_with_home_cameras` at the start of **every** episode. The standard `env.reset()` builds the course station. Use `STARTS[env.task][layout - 1]` from `scripts.home_simulator` for repeatable placements. Use `StackEnv()` for red-on-green Stack.

- Read `obs["images"]["front"]` and `obs["images"]["wrist"]` as RGB uint8 arrays. Apply your policy’s resizing, normalization and history handling. Do not mirror or reproject either image again.
- Read `obs["state"]["right_arm"]` and send six absolute targets in the same order. Shoulder pan, shoulder lift, elbow flex, wrist flex and wrist roll use degrees. Gripper opening runs from 0 to 100 percent. Simulated joints already use the model frame. Skip the physical arm’s +2° pan correction.
- Step at 30 Hz until `terminated or truncated`. Record `info["reason"]` and count `"success"` as a win. The default limits are 300 steps for Lift and 390 for Stack. Set `env.config.max_steps` explicitly when matching a different evaluation budget.

## Step the simulator

This example holds the starting pose for one control step. The two RGB arrays are available on every observation before policy resizing. The preview and this check exercise camera geometry and physics only. Neither runs the learned grasp policy.

```sh
.venv/bin/python - <<'PY'
from scripts.home_simulator import LiftEnv, reset_with_home_cameras

env = LiftEnv()
try:
    reset_with_home_cameras(env, {"red": [250, 2]})
    obs = env.observe()
    obs, reward, terminated, truncated, info = env.step(obs["state"]["right_arm"])
    print(info["physics_ticks"], {k: v.shape for k, v in obs["images"].items()})
finally:
    env.close()
PY
```

Expected output is `8 {'front': (480, 640, 3), 'wrist': (480, 640, 3)}`.

To exercise both camera streams and one hold action on all ten placements, run `.venv/bin/python -m unittest tests.test_home_simulator`.
