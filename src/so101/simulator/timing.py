"""Virtual host time for the December console. Integer microseconds throughout."""

from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path

import numpy as np

SECOND = 1_000_000


@dataclass(frozen=True)
class Schedule:
    views: tuple[str, ...]
    # Columns: input poll, joint measurement, then command writes in arm order.
    clock: np.ndarray
    sources: np.ndarray
    run: int | None

    def __post_init__(self):
        if self.clock.shape != (
            len(self.sources),
            len(self.views) + 1,
        ) or self.sources.shape[1] != len(self.views):
            raise ValueError("Timing stream dimensions disagree")
        if (
            self.clock[0, 1] != 0
            or np.any(np.diff(self.clock, axis=1) < 0)
            or np.any(self.clock[1:, 0] < self.clock[:-1, -1])
            or np.any(np.diff(self.sources, axis=0) < 0)
        ):
            raise ValueError("Non-monotone observation or command times")
        ages = self.clock[:, :1] - self.sources
        if np.any(ages < 0) or np.any(ages > 400000):
            raise ValueError("Missing or stale camera input")
        self.clock.flags.writeable = False
        self.sources.flags.writeable = False


@lru_cache(maxsize=3)
def recorded_runs(task):
    views = (
        ("front", "left_wrist", "right_wrist") if task == "sort" else ("front", "wrist")
    )
    schedules = {}
    with np.load(Path(__file__).with_name("ta_timing.npz"), allow_pickle=False) as data:
        for key in data.files:
            if key.count("_") != 1 or not key.startswith(task + "_"):
                continue
            clock = data[key]
            cameras = []
            for view in views:
                events = data[key + "_" + view]
                indices = np.searchsorted(events, clock[:, 0], side="right") - 1
                if np.any(indices < 0):
                    raise ValueError("Missing initial camera frame")
                cameras.append(events[indices])
            run = int(key.split("_")[1])
            schedules[run] = Schedule(views, clock, np.column_stack(cameras), run)
    if not schedules:
        raise ValueError(f"No TA schedule for {task}")
    return schedules


def bootstrap(runs, seed, length, block_steps=120):
    """Resample contiguous blocks of joint stream timings, never individual cameras."""
    rng = np.random.default_rng(seed)
    options = list(runs.values())
    if not options or length < 2 or block_steps < 2:
        raise ValueError("Need a timing source and at least two samples")
    weights = np.array([len(r.clock) - 1 for r in options], float)
    clocks = []
    sources = []
    remaining = length
    while remaining:
        r = rng.choice(len(options), p=weights / weights.sum())
        trace = options[r]
        # At a join the first observation overlaps the last sample of the
        # previous block. Retain the old frame until a new event arrives.
        join = int(bool(clocks))
        n = min(remaining + join, block_steps + join, len(trace.clock))
        start = int(rng.integers(len(trace.clock) - n + 1))
        times = trace.clock[start : start + n].copy()
        frames = trace.sources[start : start + n].copy()
        offset = (clocks[-1][-1, 1] if join else 0) - times[0, 1]
        times += offset
        frames += offset
        if join:
            # Preserve the measured gap between command and next poll, even
            # when the previous block ends with an unusually slow inference.
            gap = max(0, clocks[-1][-1, -1] - times[0, -1])
            times[1:] += gap
            fresh = frames > times[0, 1]
            frames[fresh] += gap
            # A frame read before the splice may still be reused by this block.
            for j in range(frames.shape[1]):
                old = ~fresh[:, j]
                frames[old, j] = sources[-1][-1, j]
            if np.any(times[1:, :1] - frames[1:] > 400000):
                # A long inference before a splice cannot retain a stale frame.
                # Select another source block with a fresh arrival instead.
                continue
        clocks.append(times[join:])
        sources.append(frames[join:])
        remaining -= n - join
    return Schedule(options[0].views, np.vstack(clocks), np.vstack(sources), None)


def demo_proxy(task, views, seed, length):
    """Jointly sample demo similarity flags. Source exposure times are unknown."""
    rng = np.random.default_rng(seed)
    with np.load(
        Path(__file__).with_name("demo_holds.npz"), allow_pickle=False
    ) as data:
        episodes = np.split(data[task], np.cumsum(data[task + "_lengths"])[:-1])
    times = (np.arange(length) * SECOND + 29) // 30
    sources = np.broadcast_to(times[:, None], (length, len(views))).copy()
    i = 1
    while i < length:
        episode = episodes[rng.integers(len(episodes))]
        for flags in episode[: length - i]:
            reuse = flags & (times[i] - sources[i - 1] <= 400000)
            sources[i, reuse] = sources[i - 1, reuse]
            i += 1
    clock = np.repeat(times[:, None], len(views) + 1, axis=1)
    return Schedule(views, clock, sources, None)


def stress(trace, seed, drop):
    """Drop selected fresh events, retaining the console's freshness limit."""
    if not 0 <= drop <= 1:
        raise ValueError("drop_probability must be between zero and one")
    rng = np.random.default_rng(seed)
    sources = trace.sources.copy()
    last_poll = np.broadcast_to(trace.clock[:, :1], sources.shape).copy()
    for i in range(len(sources) - 2, -1, -1):
        repeat = trace.sources[i] == trace.sources[i + 1]
        last_poll[i, repeat] = last_poll[i + 1, repeat]
    for i in range(1, len(sources)):
        dropped = (rng.random(len(trace.views)) < drop) | (
            trace.sources[i] == trace.sources[i - 1]
        )
        hold = dropped & (last_poll[i] - sources[i - 1] <= 400000)
        sources[i, hold] = sources[i - 1, hold]
    return Schedule(trace.views, trace.clock, sources, None)


def schedule_for(config, task, seed):
    options = config.get("camera_timing", {})
    profile = options.get("profile", "synchronized")
    if profile == "synchronized":
        return None
    if config.control_hz != 30:
        raise ValueError("TA timing requires a nominal 30 Hz control rate")
    runs = recorded_runs(task)
    run = options.get("run")
    if profile == "ta_recorded":
        if run is None:
            run = max(runs, key=lambda k: len(runs[k].clock))
        if run not in runs:
            raise ValueError(f"{task} requires one of the recorded runs {list(runs)}")
        return runs[run]
    if run is not None:
        raise ValueError("Only ta_recorded accepts a run ID")
    if profile == "demo_estimated":
        return demo_proxy(
            task, next(iter(runs.values())).views, seed, config.max_steps + 1
        )
    if profile in ("ta_statistical", "stress_test"):
        trace = bootstrap(
            runs, seed, config.max_steps + 1, options.get("block_steps", 120)
        )
        if profile == "stress_test":
            return stress(trace, seed + 1, options.get("drop_probability", 0.15))
        return trace
    raise ValueError(f"Unknown camera timing profile: {profile}")


class CameraBuffer:
    """Render at historical physics ticks. Publish only the latest frame at the input poll."""

    def __init__(self, schedule, hz, delay_ms=0.0):
        if not np.isfinite(delay_ms) or delay_ms < 0:
            raise ValueError("Exposure lead must be nonnegative and finite")
        self.schedule = schedule
        self.hz = hz
        self.measure_ticks = schedule.clock[:, 1] * hz // SECOND
        self.send_ticks = schedule.clock[:, 2:] * hz // SECOND
        self.render_ticks = np.maximum(
            0, (schedule.sources - round(delay_ms * 1000)) * hz // SECOND
        )
        self.events = {}
        self.pending = {}
        self.current = {}
        self.index = -1
        self.ids = np.zeros_like(schedule.sources)
        self.ids[1:] = np.cumsum(np.diff(schedule.sources, axis=0) != 0, axis=0)
        for i, j in zip(
            *np.nonzero(
                np.vstack(
                    (np.ones(len(schedule.views), bool), np.diff(self.ids, axis=0) != 0)
                )
            ),
            strict=True,
        ):
            tick = int(self.render_ticks[i, j])
            self.events.setdefault(tick, []).append(
                (schedule.views[j], int(self.ids[i, j]))
            )

    def capture(self, tick, render):
        events = self.events.get(tick)
        if events:
            images = render(tuple(dict.fromkeys(view for view, _ in events)))
            for key in events:
                self.pending[key] = images[key[0]].copy()

    def select(self, index):
        if index != self.index + 1:
            raise ValueError("Select observations in order")
        for j, view in enumerate(self.schedule.views):
            if index == 0 or self.ids[index, j] != self.ids[index - 1, j]:
                self.current[view] = self.pending.pop((view, int(self.ids[index, j])))
        self.index = index

    def images(self):
        return {k: v.copy() for k, v in self.current.items()}

    def metadata(self):
        i = self.index
        poll, measurement, *writes = self.schedule.clock[i].tolist()
        return {
            "run": self.schedule.run,
            "index": i,
            "poll_us": poll,
            "measurement_us": measurement,
            "send_us": writes,
            "views": {
                v: {
                    "id": int(self.ids[i, j]),
                    "arrival_us": int(self.schedule.sources[i, j]),
                    "age_us": int(measurement - self.schedule.sources[i, j]),
                    "render_tick": int(self.render_ticks[i, j]),
                    "reused": bool(i and self.ids[i, j] == self.ids[i - 1, j]),
                }
                for j, v in enumerate(self.schedule.views)
            },
        }
