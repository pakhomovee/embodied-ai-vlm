# TA RGB camera calibration

The opt-in `ta-rgb-v1` profile calibrates the cameras for station 8490 and the existing physical drive. The original renderer remains the default. Both modes take the same 30 Hz commands and 240 Hz physics steps. This feature is for simulation evaluation only. Keep simulated observations, state, rewards and mixed-training checkpoints out of project policy training.

## Use

In the normal project Python environment with SAPIEN and the trusted local policy package, run from the repository root.

```bash
python -m scripts.run_ta_policy /path/to/dummy_eval.py --validation --visual-profile ta-rgb-v1
```

Omit `--visual-profile` for the original renderer. For manual setup set `env.station.cameras.visual_profile = "ta-rgb-v1"` after `prepare_station(env)` and before the first reset. Use a fresh environment when switching profiles.

## Reproduce the camera comparison

This requires the local TA LeRobot v3 recordings, the archived start scenes and the project's calibration assets. The CSV destination must be new. No policy is involved.

```bash
python -m scripts.compare_ta_rgb --split dev --output runs/ta-rgb-dev.csv
```

Use `--split val` or `--split test` with a different destination for the historical project splits. To divide the work, specify a shard count with `--count N` and a zero-based index with `--shard I`. Use separate outputs. The command reads the starting pose and plays the TA's absolute targets. It continues after early task completion for coverage. It checks the entire simulated joint and cube pose trajectory for equality across profiles. No subsequent measured pose is forced.

## What changed

- Overhead lens and projection residuals fitted to tape and elevated edges. Each wrist has its own mount, lens and depth-dependent defocus correction.
- Light direction, shadow softness, highlights, exposure, color response and chroma blur estimated from real camera measurements. The image processing stage operates on rendered color, depth and albedo.
- Visual meshes for cube markings, wrist circuit boards and wiring. Collision geometry, drive parameters, task criteria, controller and recorded start states are unchanged.

## Protocol

Sort the project's 200 training recordings by episode within task. The fitting set has 160 recordings. Hold out every fifth recording starting at index 2 for visual development (40). Use only those sets to choose camera parameters. Freeze them before policy evaluation or comparison on the historical 24 validation and 24 test starts. These earlier project splits have been used in previous experiments.

Sample the existing camera benchmark times, including reset, grasp and end. Include every view and missed grasp. Report RGB mean absolute error at native resolution (0–255), luminance SSIM and edge F1 at half resolution. Average times within view, views within episode, episodes within task and tasks equally. Cube visibility, centers and colors come from a fixed color detector. Report its coverage separately, since pose and occlusion affect these metrics.

The 40 development recordings cover 896 frames. Mean RGB error moved from 26.55 to 20.43 and SSIM from 0.777 to 0.825. The color detector's visibility disagreement increased from 2.68% to 3.23%. Differences in object motion, occlusion, lighting, camera timing and letter orientation can persist. Pixel agreement alone cannot establish physical realism, and simulated success does not establish a lower bound on hardware performance.
