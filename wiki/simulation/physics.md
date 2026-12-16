# Scene physics and lighting

The [TA replay profiles](ta-refined.md) keep the 240 Hz physics clock. A 30 Hz recording interval spans eight ticks. Stack and Sort check their support, release and stability conditions on each tick for a continuous 120-tick dwell. The [refined Stack session](../../configs/ta_session/ta_refined_stack.yaml) also changes arm stiffness and damping. Sort and Lift keep their baseline gains.

The shared [tabletop settings](../../configs/simulation/tabletop.yaml) are applied before either scene is built. Lift settling durations are specified in [physics steps](tasks/lift.md).

| Hydra key | Meaning |
|---|---|
| `setup.scene.physics_hz` | Physics steps per simulated second. The step duration is its reciprocal. |
| `setup.scene.ambient_rgb` | Scene-wide ambient illumination per RGB channel. |
| `setup.scene.light_direction` | World-space direction of the directional light’s rays. |
| `setup.scene.light_rgb` | Directional light intensity per red, green and blue channel. |
| `setup.scene.shadows` | Enable shadow casting by the directional light. |
