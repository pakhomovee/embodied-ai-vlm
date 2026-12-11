# Console adapters

The deployable policy receives RGB frames (`uint8`, shape `(480, 640, 3)`), a task prompt, and joint state. Lift and Stack use `front` and `wrist` with `right_arm` state. Sort uses `front`, `left_wrist`, and `right_wrist` with both arm states. The console also exposes `arm` as an alias for the right arm. Use the actual console contract when the dummy Gym example differs. [Console interface](../../guidance/track1_robot_console/README.md)

The console constructs `DummyPolicyConfig` and `DummyPolicy`, supports an optional `reset()`, and accepts `get_action()` or `get_actions()`. It consumes one target or a sequence of targets, in order, before requesting a fresh prediction. The action horizon therefore affects how soon the policy can react to a slipping cube. The console uses a nominal 30 Hz control rate. [Policy adapter](../../guidance/track1_robot_console/scripts/policy_adapter.py) · [Control loop](../../guidance/track1_robot_console/scripts/lift_loop.py)

The course adapter is in guidance. A project-owned deployment adapter is planned.
