# Track 1 manual calibration

From the repository root, open the launcher.

```sh
uv run --locked --project final python final/app.py
```

Choose **Simulator**, **Manual calibration**, the arm, and the `default` profile. Click **Open calibration**, then select a pose. Use **J** for the free view, **K** for the front camera, and **L** for the selected wrist camera.

## Joint reference poses

Directions are relative to the selected arm’s base. Upper-arm and forearm directions follow the long edges of their housings. The gripper opening stays fixed.

| Pose | Expected geometry |
| --- | --- |
| **Front** | Upper arm and forearm housings are level. The gripper points straight ahead. |
| **Left 90°** | Base turns 90° left. The upper arm is upright, the forearm is level, and the gripper points down. |
| **Right 90°** | Base turns 90° right. The arm has the same curled shape as Left 90°, with opposite wrist roll. |
| **Vertical** | Upper arm, forearm, and gripper point straight up. Pan and roll are centered. |
| **Square** | Same curled shape as Left and Right 90°, facing straight ahead with pan and roll centered. The upper arm is upright, the forearm is level, and the gripper points down. |
| **Folded ↑** | Upper arm angles back 15° above horizontal, forearm points forward and stays level, and the gripper points up. |

The **Front line (X)** and **Middle line (Y)** buttons check base alignment against the table tape. Each aims the fixed jaw’s inner face at the selected tape point, 10 mm above the table.

## Offsets and saving

Keep the loaded joint offsets when checking geometry with `default`. Its right-arm offsets cancel the simulator’s injected encoder bias. The simulated left arm uses zero offsets because it has no injected bias.

**Offset** and **Base offset** changes save immediately to the selected profile in `final/calibration/profiles/sim/` or `final/calibration/profiles/real/`. Use **Save as…** first to preserve the baseline. **Position (link)** edits only move the arm.

## Verification

The previous presets aligned the lines between joint centers. In **Front**, that tilted the upper-arm housing up by about 14° and the forearm housing down by about 2.2°. The presets now align the housing axes. To judge level by eye, orbit to a side view with the camera looking horizontally.

The `aligned` profile currently contains zero offsets. On the simulated right arm, this leaves the upper arm 2° and forearm 5° above horizontal in **Front**. Use `default` to check the reference geometry on either arm.

Forward kinematics confirmed all six housing and gripper inclinations within 0.001°. In headless articulation tests of 42 transitions per arm, the largest settled joint error was under 0.001°. The panel reports **At target** when it sends the final command, so allow the arm to settle before checking. The full tabletop scene and physical hardware were outside this verification.
