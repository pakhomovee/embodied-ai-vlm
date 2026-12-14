"""Command-level Stack diagnostics, independent of the physics-tick success predicate."""
import numpy as np

MIN_OFF_CENTER_FRAMES = 3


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
