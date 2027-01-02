"""Check lateral corrections from the actual samples in a pose trace."""

import argparse
import json
import os
from collections import Counter
from pathlib import Path

import numpy as np

from evidence import dumps, sha256
from params import EpisodeParams
from scoring import TABLE_BIT


def check_slide(z, event):
    p = EpisodeParams.loads(str(z["params"]))
    a, b = event["start"], event["stop"]
    i, j = event["held"], event["body"]
    pts = z["poses"][a : b + 1, :, :3].astype(float) * 1000
    ticks = z["ticks"][8 * a : 8 * b]
    pairs = z["lateral_contacts"]
    pair = (pairs["a"] == min(i, j)) & (pairs["b"] == max(i, j))
    subset = pairs[pair & (pairs["tick"] > a * 8) & (pairs["tick"] <= b * 8)]
    k = int(np.argmin(np.linalg.norm(p.sites() - pts[0, j], axis=1)))
    ref = p.sites()[k]
    delta = pts[:, j] - ref
    shift = delta[-1] - delta[0]
    unit = np.asarray(event["axis"])
    actual = shift[:2] @ unit
    initial = float(np.linalg.norm(delta[0, :2]))
    final = float(np.linalg.norm(delta[-1, :2]))
    roll = np.asarray(event.get("riders", []), dtype=int)
    side_contact = len(subset) > 0
    held = bool(len(ticks) and (ticks["grip"] == i).all())
    clear = bool(not np.any(ticks["hit"] & (1 << j)))
    floor = bool(len(ticks) and ((ticks["on"][:, j] & TABLE_BIT) != 0).all())
    parent = event.get("parent", 16)
    parent_drift = 0.0
    foundation = floor
    if parent != 16:
        # Require the original qualified parent at every tick, not just
        # any object underneath. Verify it did not slide with the top.
        parent_drift = float(np.max(np.linalg.norm(pts[:, parent] - pts[0, parent], axis=1)))
        foundation = bool(
            p.cells[k][1] > 0
            and np.linalg.norm(pts[0, parent] - p.sites()[k - 1]) < 3.5
            and np.all(ticks["on"][:, j] & (1 << parent))
            and parent_drift <= 0.8
            and not np.any(ticks["hit"] & (1 << parent))
        )
    seated = bool(len(ticks) and ((ticks["on"][:, i] & TABLE_BIT) != 0).all())
    if len(roll):
        ride = pts[:, roll] - pts[:, [j]]
        drift = np.linalg.norm(ride - ride[0], axis=2).max()
        # Each rider rests on the next body down, not directly on the base.
        parents = [j] + roll[:-1].tolist()
        if len(set([j, *roll])) != len(roll) + 1:
            raise ValueError("duplicate rider")
        supported = all(
            bool(np.all(ticks["on"][:, child] & (1 << parent))) for child, parent in zip(roll, parents)
        )
        clear &= not np.any(ticks["hit"] & sum(1 << int(r) for r in roll))
        rider_motion = ((pts[-1, roll, :2] - pts[0, roll, :2]) @ unit).tolist()
    else:
        drift = 0.0
        supported = True
        rider_motion = []
    if abs(actual - event["travel"]) > 0.002:
        raise ValueError("inconsistent measured shift")
    if event["max_step"] > 0.500001:
        raise ValueError("commanded advance too large")
    improvement = initial - final
    confirmed = bool(
        side_contact
        and held
        and clear
        and foundation
        and actual > 0.5
        and improvement > 0.5
        and supported
        and drift < 1.5
        and all(s > 0.45 for s in rider_motion)
    )
    return dict(
        start=a,
        stop=b,
        i=i,
        j=j,
        confirmed=confirmed,
        held=held,
        clear=clear,
        floor=floor,
        foundation=foundation,
        parent=parent,
        parent_drift_mm=parent_drift,
        incoming_seated=seated,
        supported=supported,
        rider_motion=rider_motion,
        relative_drift_mm=float(drift),
        contacts=len(subset),
        peak_N=float(max(subset["impulse"], default=0.0) * 240),
        impulse_Ns=float(np.sum(subset["impulse"])),
        before=initial,
        after=final,
        actual=float(actual),
        improvement=improvement,
        reason=event["reason"],
    )


def confirmed_correction(z, r):
    evidence = r.get("proof", {})
    if r["case"]["event"] not in ("inward", "inward_loaded"):
        return False
    for slide in r.get("slides", []):
        if slide["body"] != evidence.get("neighbor") or slide["start"] < r["handoff"]:
            continue
        if r["case"]["event"] == "inward_loaded":
            # Runtime telemetry uses a tuple. JSON round trips turn it into a list.
            # Require exactly the same nonempty sequence of supported body IDs.
            carried = tuple(slide.get("riders") or ())
            if not carried or carried != tuple(evidence.get("riders") or ()):
                continue
        if check_slide(z, slide)["confirmed"]:
            return True
    return False


def require_correction(folder, r):
    """Apply the same additional physical criteria in replays and sealed rows."""
    if r["status"] != "pass":
        return
    if r["case"]["event"] in ("inward", "inward_loaded"):
        with np.load(folder / r["trace"], allow_pickle=False) as z:
            if not confirmed_correction(z, r):
                r["issues"]["missing physical correction"] = r["handoff"]
    elif r["pushes"]:
        r["issues"]["uncalibrated bare-pad push"] = r["handoff"]
    if r["issues"]:
        r.update(passed=False, status="fail")


def review(folder):
    outcomes = []
    for s in (folder / "results.jsonl").read_text().splitlines():
        row = json.loads(s)
        info = dict(
            idx=row["idx"],
            seed=row["case"]["seed"],
            tier=row["case"]["tier"],
            status=row["status"],
            result=row["end"],
            attempts=[],
            confirmed=False,
        )
        if row.get("slides"):
            path = folder / row["trace"]
            assert sha256(path) == row["sha256"]
            with np.load(path, allow_pickle=False) as z:
                info["attempts"] = [check_slide(z, r) for r in row["slides"]]
                info["confirmed"] = any(t["confirmed"] for t in info["attempts"])
        outcomes.append(info)
    return sorted(outcomes, key=lambda x: x["idx"])


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("panel")
    args = parser.parse_args()
    folder = Path(os.environ["WALL_RUN"]) / "panel" / args.panel
    data = review(folder)
    (folder / "slides.jsonl").write_text("".join(dumps(item) + "\n" for item in data))
    for name in sorted({str(r["tier"]) for r in data}):
        rs = [r for r in data if str(r["tier"]) == name]
        print(
            name,
            len(rs),
            dict(Counter(r["status"] for r in rs)),
            "confirmed",
            sum(r["confirmed"] for r in rs),
            "confirmed and passed",
            sum(r["confirmed"] and r["status"] == "pass" for r in rs),
            "attempts",
            sum(len(r["attempts"]) for r in rs),
        )


if __name__ == "__main__":
    main()
