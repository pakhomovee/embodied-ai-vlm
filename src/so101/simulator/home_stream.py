"""Causal sample-and-hold stream for the home cameras."""

from collections import deque


class CameraStream:
    """Capture the current scene at 30 Hz. Publish frames only after the delay."""

    def __init__(self, hz, lag_s, view):
        self.view = view
        if hz % 30 or lag_s < 0:
            raise ValueError(
                "Camera timing requires a multiple of 30 Hz and a nonnegative lag"
            )
        self.hz = hz
        self.period = hz // 30
        self.delay = round(lag_s * hz)
        self.pending = deque()
        self.latest = None
        self.next_capture = 0

    def reset(self, tick, render):
        self.pending.clear()
        self.latest = None
        self.next_capture = tick
        self.advance(tick, render)

    def advance(self, tick, render):
        if tick == self.next_capture:
            self.pending.append((tick, render(self.view)))
            self.next_capture += self.period
        while self.pending and self.pending[0][0] + self.delay <= tick:
            self.latest = self.pending.popleft()

    def read(self):
        """Return a private RGB copy and its exposure time, or a pair of Nones."""
        if self.latest is None:
            return None, None
        tick, image = self.latest
        return image.copy(), tick / self.hz


class WristStream(CameraStream):
    """The original wrist-only stream."""

    def __init__(self, hz, lag_s):
        super().__init__(hz, lag_s, "wrist")
