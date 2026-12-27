# Home simulator for MT-01

For the newer single-arm cube copying task, use [Home Copy](home-copy-simulator.md). This page covers the December 16 Lift and Stack setup.

**16 December 2026** · One right SO-101 follower, the overhead iPhone shifted left on the shelf, and the USB camera mounted on the **left side of the gripper**. The [offline launcher](../scripts/home_simulator.py) renders both cameras in SAPIEN. It needs no connected devices, policy weights or recorded episode.

## Run from the repository root

On the configured home Mac, use the existing environment. For a fresh Python 3.12 environment, follow the [renderer setup](../README.md) (on macOS, `brew install molten-vk`) and run `uv sync --locked --extra policy`. The shared wrist renderer imports PyTorch. Check that the [USB lens calibration](../output/mt01-wrist/wrist.json) is present when copying the project to another machine.

```sh
.venv/bin/python -m scripts.home_simulator
.venv/bin/python -m scripts.home_simulator --task stack --layout 5 --out output/home-simulator/stack
```

Each command settles the scene, writes four PNGs and exits. Choose `--layout 1` through `5` from the [placement list](../scripts/mt01_home_scene.py). Use a separate `--out` directory to keep previous results. SAPIEN needs GPU access even without a window.

| Default Lift output | What to check |
|---|---|
| [phone.png](../output/home-simulator/phone.png) | 1280 × 720 pinhole view from the relocated shelf phone, before reprojection |
| [front.png](../output/home-simulator/front.png) | 640 × 480 course view. The red cube is near pixel (115, 248) on the left of the frame. |
| [wrist_native.png](../output/home-simulator/wrist_native.png) | 640 × 480 rectified left-mount view. The fixed finger is on the left, the moving finger on the right, and the red cube above them to the right. |
| [wrist.png](../output/home-simulator/wrist.png) | 640 × 480 wrist view after the corrected home projection |

## Camera geometry

The table origin is on the chair edge at the base centerline. **X** points away from the chair, **Y** to the seated operator’s left and **Z** up. The [home scene](../configs/mt01_home.yaml) uses 29 mm cubes and a 166 mm wide × 164 mm deep tape opening centered at (250, 2) mm. Lighting and table appearance are approximate.

- **Top camera** — The active [home-side-20261216](../configs/mt01_home_front.json) profile places the fitted optical center at (330.2, 218.4, 654.8) mm in table coordinates. The [previous profile](../configs/mt01_home_front_20261215.json) preserves the 15 December placement. The phone looks nearly straight down with a rotated landscape image. The fit holds the original shelf height fixed. [The replay renderer](../scripts/mt01_grasp_study.py) accounts for the phone orientation and lens model, then maps the image to the course view at cube-center height (14.5 mm). The preview uses nominal feed zoom 1.0. Objects above that plane can shift through parallax.
- **Wrist camera** — The [measured transform](../configs/mt01_home_wrist.json) locates the optical center at (−1.71, +66.76, −8.14) mm in the moving gripper frame. Use the full rotation and translation in `gripper_from_opencv_camera_mm`. Keep the native image unmirrored. The [wrist remap](../scripts/mt01_wrist_projection.py) projects onto gripper Z = −110 mm using `home_plane_mm`, matching the corrected home console. The older −100 mm value remains available for historical runs.

The YAML still contains the original centered phone crop. Calling `reset_home` alone also selects the course wrist mount. Use `reset_with_home_cameras` for each home episode to replace both views. The [additional +2° pan correction](../experiments/mt01-grasp-alignment.md#horizontal-calibration-on-16-december) converts physical joint readings to the simulator frame. Simulated joint angles already use that frame.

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
