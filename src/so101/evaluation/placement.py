"""Stack diagnostics, independent of the environment's success predicate."""
import numpy as np

MIN_OFF_CENTER_FRAMES = 3
RELAXED_TOLERANCE_M = .010


def released_stack(info):
    """Same support, motion and contact checks as Stack, before applying centering."""
    centers = info["object_centers_m"]
    return (info["had_red_grasp"] and info["released"] and info["red_supported_by_green"]
            and info["green_supported_by_table"] and info["stable"]
            and centers["red"][2] > centers["green"][2])


class RelaxedPlacement:
    """Did the rollout ever complete a continuous dwell within 10 mm?"""
    def __init__(self, required_ticks):
        self.required_ticks = required_ticks
        self.ticks = 0
        self.reached = False

    def observe(self, info, tick):
        if self.reached:
            return
        if released_stack(info) and info["center_offset_m"] <= RELAXED_TOLERANCE_M:
            self.ticks += 1
            self.reached = self.ticks >= self.required_ticks
        else:
            self.ticks = 0


def spans(mask):
    """Half-open runs of true values in a per-command predicate."""
    edges = np.flatnonzero(np.diff(np.r_[False, mask, False].astype(int)))
    return [(int(a), int(b)) for a, b in edges.reshape(-1, 2)]


def placement_flags(row, tolerance):
    off = (row["red_supported_by_green"] and row["green_supported_by_table"]
           and row["center_offset_m"] > tolerance)
    return off, off and row["released"]


def misplacements(flags):
    """Sustained supported misses and their hands-off subset after pickup."""
    def sustained(index):
        return [(a, b) for a, b in spans([f[index] for f in flags]) if b-a >= MIN_OFF_CENTER_FRAMES]
    return sustained(0), sustained(1)


def placement_summary(episodes):
    missed = [e for e in episodes if e["off_center_support"]]
    recovered = sum(e["reason"] == "success" for e in missed)
    return dict(off_center_episodes=len(missed),
                off_center_releases=sum(e["off_center_release"] for e in missed),
                successes_after_off_center=recovered,
                success_given_off_center=recovered / len(missed) if missed else None)
