# Home DAgger 061 · teacher for the round 30 policy

These three Python modules contain the stateless Lift and Stack teacher. Use them to compare nominal requests at matched physical states. The trained vision policy has different inputs and can produce different commands.

## Offline comparison

Use Python 3.10 or later with NumPy. From this directory run `sha256sum -c SHA256SUMS` to verify the archived training files. Put this directory first on the Python import path so that the two local imports in `expert.py` resolve correctly.

```python
import numpy as np
from expert import Expert
from observation import Contact, View

def predict(state):
    # One full physical state, with fields matching observation.View
    values = {key: np.asarray(value, dtype=float) if isinstance(value, list) else value
              for key, value in state.items()}
    values["contact"] = Contact(**values["contact"])
    action = Expert().act(View(**values))
    if action.stop:
        raise ValueError(action.stop)
    return action.arm.tolist(), action.close, action.phase
```

Use one call per reconstructed 30 Hz control tick. Compare the five absolute arm targets in physical follower degrees and the Boolean close request with the commands issued at that tick, before motor delay and native limiting. Measured joint positions at the same timestamp are feedback. A 30-step branch requires updating the physical state between calls.

## Input conventions

- Set `task` to `lift` or `stack`. Lift uses `None` for the green block fields.
- Supply `q` and `dq` in degrees and degrees per second, jaw opening and speed in native percent and percent per second, and passive finger flex in mm.
- Block and link poses are 4 × 4 world transforms with translations in mm. Linear velocities are in mm/s and angular velocities are in rad/s. The hand, finger and pad frames correspond to `gripper_frame_link`, `gripper_link` and `moving_jaw_so101_v1_link`.
- Include the corresponding contact evidence, gravity compensation, joint bounds and geometry. The full field list is in [observation.py](observation.py). When real logs omit physical quantities, record assumptions and flag reconstructed states separately. Joint targets and RGB frames alone cannot reproduce exact teacher outputs.

This snapshot is for offline analysis. It does not include the robot controller, a state estimator, the branch rollout environment or the training data.
