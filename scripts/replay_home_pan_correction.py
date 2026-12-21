"""Estimate a pan-only Lift approach correction from a registered home log, offline."""

import argparse
import csv
import sys
from pathlib import Path

import numpy as np

from console.mt06_b.home_arm import single_front_points
from scripts.lift_reset_path import heights
from scripts.mt01_grasp_alignment import fingertip_line
from scripts.mt01_grasp_study import read_session


def errors(pose, center):
    mid, normal = fingertip_line(pose)
    delta = center - mid
    return float(normal @ delta), float(np.linalg.norm(delta))


def replay(session, rate):
    if session.front_destination != "ta_single" or session.targets is None:
        raise ValueError("Expected registered TA single front coordinates and sent targets")
    # Four camera observations, all available before the correction starts.
    regions = [f for f, _ in session.regions[:4]]
    if any(not f or f["pixels"] < 50 for f in regions) or len(regions) < 4:
        raise ValueError("Need four clear initial cube observations")
    pixels = np.array([f["xy"] for f in regions]) * [640, 480] - .5
    center = np.median(single_front_points(pixels)[:, :2], axis=0)
    logits = session.logits[:, :session.stride].ravel()[:len(session.targets)]
    close = np.flatnonzero(logits > 0)
    if not close.size:
        raise ValueError("No CLOSE in log")
    bias = 0.
    started = False
    rows = []
    # Keep the last correction through the first 0.75 seconds of closure.
    # After contact, distances refer to the initial cube location only.
    end = np.searchsorted(session.times[:, 1], session.times[close[0], 1] + .75)
    for i in range(end):
        target = session.targets[i] + session.offset
        lateral, distance = errors(target, center)
        if 3 * session.stride <= i < close[0] and distance <= 50:
            started = True
        if started and i < close[0]:
            # Numerical local sensitivity in mm per degree at the last applied bias.
            pose = target.copy()
            pose[0] += bias
            residual = errors(pose, center)[0]
            pose[0] += .1
            slope = (errors(pose, center)[0] - residual) / .1
            if abs(slope) >= 1:
                dt = session.times[i, 1] - session.times[i - 1, 1]
                bias += np.clip(-residual / slope, -rate * dt, rate * dt)
                bias = float(np.clip(bias, -10., 10.))
        corrected = target.copy()
        corrected[0] += bias
        corrected_lateral, corrected_distance = errors(corrected, center)
        rows.append(dict(step=i + 1, close_seen=i >= close[0], engaged=started, bias_deg=bias,
                         lateral_mm=lateral, corrected_lateral_mm=corrected_lateral,
                         distance_mm=distance, corrected_distance_mm=corrected_distance,
                         corrected_min_height_mm=min(heights(corrected))))
    return rows


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("log", type=Path)
    parser.add_argument("--degrees-per-second", type=float, default=20.)
    args = parser.parse_args()
    if not np.isfinite(args.degrees_per_second) or args.degrees_per_second <= 0:
        parser.error("Choose a positive finite correction rate")
    rows = replay(read_session(args.log), args.degrees_per_second)
    writer = csv.DictWriter(sys.stdout, fieldnames=rows[0])
    writer.writeheader()
    writer.writerows(rows)
