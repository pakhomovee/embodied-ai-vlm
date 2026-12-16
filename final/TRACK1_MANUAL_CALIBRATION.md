# Track 1 manual calibration

From the repository root, open the launcher.

```sh
uv run --locked --project final python final/app.py
```

Choose **Simulator**, **Manual calibration**, the arm, and the `default` profile. Click **Open calibration**, then select a pose. Use **J** for the free view, **K** for the front camera, and **L** for the selected wrist camera.

## Joint reference poses

Directions are relative to the selected arm’s base. The gripper opening stays fixed.

| Pose | Expected geometry |
| --- | --- |
| **Front** | Upper arm and forearm form a straight, level line. The gripper points straight ahead. |
| **Left 90°** | Base turns 90° left. The upper arm is upright, the forearm is level, and the gripper points down. |
| **Right 90°** | Base turns 90° right. The arm has the same curled shape as Left 90°, with opposite wrist roll. |
| **Vertical** | Upper arm, forearm, and gripper point straight up in one line. Pan and roll are centered. |
| **Square** | Same curled shape as Left and Right 90°, facing straight ahead with pan and roll centered. The upper arm is upright, the forearm is level, and the gripper points down. |
| **Folded ↑** | Upper arm angles back 15° above horizontal, forearm points forward and stays level, and the gripper points up. The 15° slope keeps the fold within joint travel. |

The **Front line (X)** and **Middle line (Y)** buttons check base alignment against the table tape. Each aims the fixed jaw’s inner face at the selected tape point, 10 mm above the table.

## Offsets and saving

Keep the loaded joint offsets when checking geometry with `default`. Its right-arm offsets cancel the simulator’s injected encoder bias. The simulated left arm uses zero offsets because it has no injected bias.

**Offset** and **Base offset** changes save immediately to the selected profile in `final/calibration/profiles/sim/` or `final/calibration/profiles/real/`. Use **Save as…** first to preserve the baseline. **Position (link)** edits only move the arm.

## Verification

All six poses matched the expected link and gripper directions on both simulated arms with `default`. The largest settled joint error rounded to 0.001°. Physical hardware remains untested.
