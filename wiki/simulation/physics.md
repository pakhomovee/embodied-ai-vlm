# Scene physics and lighting

The shared [tabletop settings](../../configs/simulation/tabletop.yaml) are applied before either scene is built. Lift settling durations are specified in [physics steps](tasks/lift.md).

| Hydra key | Meaning |
|---|---|
| `setup.scene.physics_hz` | Physics steps per simulated second. The step duration is its reciprocal. |
| `setup.scene.ambient_rgb` | Scene-wide ambient illumination per RGB channel. |
| `setup.scene.light_direction` | World-space direction of the directional light’s rays. |
| `setup.scene.light_rgb` | Directional light intensity per red, green and blue channel. |
| `setup.scene.shadows` | Enable shadow casting by the directional light. |
