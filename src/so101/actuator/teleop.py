"""Simulated follower targets from desktop jog controls or a calibrated leader."""
import cv2
import numpy as np


class Operator:
    def __init__(self, drive, leader=None, *, left_drive=None, first_arm="right"):
        self.drives = {"right": drive} if left_drive is None else {"left": left_drive, "right": drive}
        if first_arm not in self.drives:
            raise ValueError(f"No {first_arm} follower in this task")
        self.side = first_arm
        self.targets = {side: np.clip(d.read(), *d.limits.T) for side, d in self.drives.items()}
        self.leader = leader
        self.reference = None
        self.engaged = False
        self.selected = 0
        self.fine = False
        self.drag_x = None

    @property
    def names(self):
        return self.drives[self.side].names

    @property
    def limits(self):
        return self.drives[self.side].limits

    @property
    def target(self):
        return self.targets[self.side]

    def toggle(self):
        self.engaged = not self.engaged
        self.reference = None
        self.drag_x = None

    def jog(self, amount):
        if self.engaged and self.leader is None:
            i = self.selected
            self.target[i] = np.clip(self.target[i] + amount, *self.limits[i])

    def mouse(self, event, x, y, flags, userdata):
        if event == cv2.EVENT_LBUTTONDOWN:
            self.drag_x = x
        elif event == cv2.EVENT_MOUSEMOVE and self.drag_x is not None:
            fine = self.fine or flags & cv2.EVENT_FLAG_SHIFTKEY
            self.jog((x - self.drag_x) * (0.05 if fine else 0.3))
            self.drag_x = x
        elif event == cv2.EVENT_LBUTTONUP:
            self.drag_x = None

    def key(self, key):
        if ord("1") <= key <= ord("6"):
            self.selected = key - ord("1")
        elif key == 9 and len(self.drives) == 2:
            if self.engaged:
                self.toggle()
            self.side = "left" if self.side == "right" else "right"
        elif key == ord(" "):
            self.toggle()
        elif key == ord("f"):
            self.fine = not self.fine
        elif key in (ord("a"), 63234, 65361, 2424832):
            self.jog(-0.25 if self.fine else -2)
        elif key in (ord("d"), 63235, 65363, 2555904):
            self.jog(0.25 if self.fine else 2)

    def action(self):
        if self.leader is not None and self.engaged:
            raw = self.leader.get_action()
            current = np.array([raw[name + ".pos"] for name in self.names], dtype=float)
            if not np.isfinite(current).all():
                raise ValueError("Leader returned a non-finite joint reading")
            if self.reference is None:
                self.reference = current
            delta = current - self.reference
            # The wrist encoder can cross its zero while the operator is moving.
            delta[:5] = (delta[:5] + 180) % 360 - 180
            self.targets[self.side] = np.clip(self.target + delta, *self.limits.T)
            self.reference = current
        return np.concatenate(list(self.targets.values()))
