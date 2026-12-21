"""MT-01 Lift execution. Keep the four paired observations separate from plan length."""

import numpy as np


def history_steps(step, spacing):
    """Zero-based indices of the four paired observations, padded with the initial pose."""
    return tuple(max(0, step - n * spacing) for n in (3, 2, 1, 0))


class LiftChunks:
    """Emit one decoded target per call. The checkpoint retains its original stride."""

    def __init__(self, source, length, *, spacing=None):
        self.source = source
        self.stride = length
        self.spacing = source.stride if spacing is None else spacing
        self.sample_slots = {(-n * self.spacing) % length for n in range(4)}
        self.history = {}
        self.close = False
        self.step = self.plans = self.close_count = 0
        self.previous = None
        self.min_open_after_25 = 100.

    @property
    def model(self):
        return self.source.model

    def needs_frame(self):
        # For a 21-action chunk these are offsets 0, 6, 11 and 16.
        return self.step % self.stride in self.sample_slots

    def get_action(self, observation):
        import torch
        from scripts.mt01_wrist_rollout import resized

        model = self.source
        q = np.asarray(observation["state"]["right_arm"], dtype=float)
        if observation["prompt"] != "lift the cube":
            raise ValueError("This executor is for MT-01 Lift only")
        if q.shape != (6,) or not np.isfinite(q).all() or not 0 <= q[5] <= 100:
            raise ValueError("Expected five finite angles and gripper opening in percent")
        i = self.step
        if self.needs_frame():
            frames = [observation["images"][view] for view in ("front", "wrist")]
            if any(f.dtype != np.uint8 or f.shape != (480, 640, 3) for f in frames):
                raise ValueError("Expected two 640 by 480 uint8 RGB frames")
            pair = np.stack([resized(frame) for frame in frames])
            self.history[i] = pair, np.array([*q, self.close], dtype=np.float32)
        slot = i % self.stride
        if slot == 0:
            indices = history_steps(i, self.spacing)
            images, states = zip(*(self.history[j] for j in indices))
            task = torch.tensor([model.tasks.index("lift")])
            with torch.inference_mode():
                pred = model.model(torch.from_numpy(np.stack(images)[None]),
                                   torch.from_numpy(np.stack(states)[None, :, None]), task)[0]
                if pred.shape != (1, 30, 1, 6) or not torch.isfinite(pred).all():
                    raise ValueError("Unexpected MT-01 plan")
                self.plan = pred[0, :, 0].numpy()
            self.plans += 1
            cutoff = max(0, i + self.stride - 3 * self.spacing)
            self.history = {j: v for j, v in self.history.items() if j >= cutoff}

        # Same per-command feedback and limiting as DummyPolicy.get_action.
        prev = q if self.previous is None else self.previous
        action = self.plan[slot].astype(float)
        self.close = bool(action[5] > 0)
        self.close_count += int(self.close)
        action[5] = model.grip.target(prev[5], q[5], close=self.close, step=i)
        lo, hi, slew = model.bounds
        target = np.clip(np.clip(action, prev - slew, prev + slew), lo, hi)
        if np.any(np.abs(target - prev) > slew + 1e-5):
            raise ValueError("Initial pose too far outside checkpoint limits")
        self.previous = target.astype(np.float32)
        if i >= 25:
            self.min_open_after_25 = min(self.min_open_after_25, float(q[5]))
        self.step += 1
        return self.previous.copy()
