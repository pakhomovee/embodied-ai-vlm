"""Export diagnostic episode and grouped results from an immutable wall matrix.

This is a read-only analysis of recorded outcomes. The campaign's own
frozen qualification.py remains the authoritative trace verifier.
"""

import argparse
import csv
import json
import os
from collections import Counter, defaultdict
from contextlib import contextmanager
from pathlib import Path

from assessment import wilson
from evidence import sha256
from load_audit import measured

TIERS = {0.1: "moderate", 5.0: "strong", 7.5: "large", 10.0: "extreme"}


def dimensions(r):
    h = r["shape"]
    m = r["motor"]
    yield "Shape", "×".join(map(str, h))
    yield "Maximum height", max(h)
    yield "Number of cells", sum(h)
    yield "Columns", len(h)
    yield "Motor delay", m["delay"]
    yield "Additional servo ticks", m["servo_delay"]
    yield "Motor tier", TIERS[max(m["sigma"])]
    needs = r["inventory"]["required"]
    yield "Distinct required colors", len(needs)
    yield "Most frequent color count", max(needs.values())
    yield "Repeated colors", "yes" if max(needs.values()) > 1 else "no"
    for material, u in zip(("Wood", "Jaw", "Table"), m["mu"]):
        yield f"{material} friction", "low" if u < 0.9 else "high" if u > 1.1 else "middle"
    yield "Event", r["case"]["event"]


def first_pass(r):
    """A conservative no-retry indicator, defined only for ordinary starts."""
    if r["case"]["event"] != "reset":
        return None
    n = sum(r["shape"])
    if (
        not r["passed"]
        or r["failures"]
        or r["stalls"]
        or r["dropped"]
        or r["pushes"]
        or r["slides"]
        or len(r["checks"]) != n
        or r["deliveries"] != n
    ):
        return False
    return all(
        c["count"] == k + 1 and not c["issue"][c["k"]] for k, c in enumerate(r["checks"])
    ) and not any(
        q[2] in ("stage", "recover", "repinch", "reseat", "nudge", "base_repair", "column_slide")
        for q in r["events"]
    )


def episode(i, label, case, r, interrupted):
    result = dict(
        index=i,
        row=label,
        seed=case["seed"],
        event=case["event"],
        status="interrupted" if interrupted else "pending",
    )
    if not r:
        return result
    result.update(
        status=r["status"],
        version=r["version"],
        end=r["end"],
        triggered=r.get("triggered"),
        physical=r.get("physical_success"),
        passed=r["passed"],
        trace_sha256=r.get("sha256"),
        parameters_sha256=r.get("params_sha"),
    )
    if "shape" not in r:
        return result
    h = r["shape"]
    m = r["motor"]
    required = r["inventory"]["required"]
    p = r["final"]

    def maxima(k):
        return round(max(map(abs, p[k]), default=0.0), 5)

    w, j, t = m["mu"]
    slides = r["slides"]
    events = Counter(e[2] for e in r["events"])
    moves = [s["travel"] - s["distance"] for s in slides if "travel" in s and "distance" in s]
    result.update(
        profile="×".join(map(str, h)),
        n=sum(h),
        width=len(h),
        max_height=max(h),
        motor=TIERS[max(m["sigma"])],
        arm_delay=m["delay"],
        servo_ticks=m["servo_delay"],
        wood=w,
        jaw=j,
        table=t,
        unique_colors=len(required),
        max_color_count=max(required.values()),
        **{f"need_{k}": required.get(k, 0) for k in ("blue", "green", "red", "yellow")},
        checked_stock=sum(r["inventory"]["available"].values()),
        handoff_control=r["handoff"],
        total_controls=r["controls"],
        elapsed_ticks=r["ticks"],
        budget_ticks=r["budget"],
        seconds=round(r["ticks"] / 240, 6),
        seconds_unused=round((r["budget"] - r["ticks"]) / 240, 6),
        no_retry_success=first_pass(r),
        retries=r["failures"],
        stages=events["stage"],
        stall_flags=r["stalls"],
        longest_phase_controls=r["longest_phase"],
        lost_grip_flags=r["dropped"],
        clipped_joints=r["clips"],
        checks=len(r["checks"]),
        delivery_openings=r["deliveries"],
        final_valid=p["count"],
        final_max_grid_mm=maxima("grid"),
        final_max_layer_mm=maxima("layer"),
        final_max_face_gap_mm=maxima("gap"),
        final_max_row_mm=maxima("row"),
        final_max_tilt_deg=maxima("tilt"),
        final_max_yaw_deg=maxima("yaw"),
        reference_peak_mm=round(r["ref_shift"], 6),
        jaw_peak_N=round(r["peak_force"], 6),
        dwell_best_ticks=r["dwell"],
        dwell_resets=r["reset_count"],
        actuator_jitter_exempt_controls=r["audit"]["suppressed"],
        pad_attempts=len(r["pushes"]),
        held_slides=len(slides),
        largest_slide_overshoot_mm=round(max(0.0, max(moves)), 5) if moves else None,
        last_phase=r["phase"],
        flags=" | ".join(r["issues"]),
        review=" | ".join(r["warnings"]),
        missed_reason=r["missed_reason"],
    )
    return result


@contextmanager
def output(path):
    temp = path.with_suffix(path.suffix + ".partial")
    with temp.open("w", newline="") as f:
        yield f
    temp.replace(path)


def collect(folder, interrupted, snapshot=None, load_index=None):
    plan = json.loads((folder / "matrix.json").read_text())
    info = json.loads((folder / "run.json").read_text())
    if (
        sha256(folder / "run.json") != plan["source_manifest"]
        or sha256(folder / "cases.jsonl") != info["manifest"]
    ):
        raise ValueError("changed campaign manifest")
    cases = list(map(json.loads, (folder / "cases.jsonl").read_text().splitlines()))
    labels = {i: row for row, (a, b) in plan["ranges"].items() for i in range(a, b)}
    if sorted(labels) != list(range(len(cases))) or plan["n"] != len(cases):
        raise ValueError("inconsistent row assignments")
    # Unfinished worker tickets may still be live. Only designate an interruption
    # when the caller has separately established the corresponding job stopped.
    completed = {int(f.stem): f for f in (folder / "completed").glob("*.json")}
    claims = {int(f.stem) for f in (folder / "started").glob("*.json")}
    if snapshot is not None:
        # Match the exact set of records in a simultaneous human-readable report.
        completed = {idx: completed[idx] for idx in snapshot}
    if not interrupted <= (claims - completed.keys()) or not set(completed) <= claims:
        raise ValueError("attempts and interruption list disagree")
    rows = []
    summary = defaultdict(Counter)
    checks = defaultdict(Counter)
    for i, case in enumerate(cases):
        label = labels[i]
        r = json.loads(completed[i].read_text()) if i in completed else None
        if r and (
            r["idx"] != i
            or r["case"] != case
            or r["version"] != info["version"]
            or r["row"] != label
            or (r["status"] == "pass") != r["passed"]
        ):
            raise ValueError(f"mismatched record {i}")
        detail = episode(i, label, case, r, i in interrupted)
        if r and r.get("trace"):
            loads = (load_index or {}).get(r["sha256"])
            if loads is None:
                loads = measured(folder, r)
            elif loads["idx"] != i:
                raise ValueError("peak cache mismatch")
            detail.update(
                jaw_peak_N=round(loads["peak_force"], 6),
                jaw_peak_tick=loads["peak_tick"],
                setup_peak_N=round(loads["prefix_peak"], 6),
                evaluated_peak_N=None
                if loads["evaluated_peak"] is None
                else round(loads["evaluated_peak"], 6),
                last_control_peak_N=round(loads["last_peak"], 6),
                above_guard=loads["peak_force"] > 250.0,
            )
        rows.append(detail)
        if detail.get("passed") and (
            detail["dwell_best_ticks"] < 720 or detail["elapsed_ticks"] > detail["budget_ticks"]
        ):
            raise ValueError(f"terminal clock mismatch {i}")
        if detail["status"] == "pending":
            continue
        summary[label, "All attempts", "all"][detail["status"]] += 1
        if not r or "shape" not in r:
            continue
        for field, level in dimensions(r):
            summary[label, field, level][r["status"]] += 1
        count = Counter()
        for item in r["checks"]:
            k = item["k"]
            if k is None or k < 0 or k >= len(item["issue"]):
                continue
            count[k] += 1
            if count[k] > 1:
                continue
            high = r["shape"]
            j = k
            col = 0
            while j >= high[col]:
                j -= high[col]
                col += 1
            for name, idx in [("column", col + 1), ("level", j + 1), ("slot", k + 1)]:
                v = checks[label, name, idx]
                v["seen"] += 1
                v["local"] += not item["issue"][k] and item["ids"][k] == item["i"]
                v["full"] += r["passed"]
    return rows, summary, checks


def export(folder, prefix, interrupted=(), snapshot=None, load_index=None):
    rows, summary, checks = collect(folder, set(interrupted), snapshot, load_index)
    fields = list(dict.fromkeys(k for r in rows for k in r))
    with output(prefix.with_name(prefix.name + "-episodes.csv")) as f:
        writer = csv.DictWriter(f, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)
    with output(prefix.with_name(prefix.name + "-groups.csv")) as f:
        w = csv.writer(f)
        w.writerow(
            [
                "row",
                "group",
                "value",
                "cases",
                "passed",
                "failed",
                "incomplete",
                "invalid",
                "interrupted",
                "ci_low",
                "ci_high",
            ]
        )
        for (row, key, level), c in sorted(summary.items()):
            n = sum(c.values())
            w.writerow(
                [
                    row,
                    key,
                    level,
                    n,
                    c["pass"],
                    c["fail"],
                    c["incomplete"],
                    c["invalid"],
                    c["interrupted"],
                    *wilson(c["pass"], n),
                ]
            )
    with output(prefix.with_name(prefix.name + "-placements.csv")) as f:
        w = csv.writer(f)
        w.writerow(
            [
                "row",
                "dimension",
                "one_based",
                "first_checks",
                "aligned_checked_body",
                "eventual_wall_passes",
                "local_low",
                "local_high",
            ]
        )
        for (row, key, level), c in sorted(checks.items()):
            w.writerow(
                [row, key, level, c["seen"], c["local"], c["full"], *wilson(c["local"], c["seen"])]
            )
    print(folder.name, len(rows), Counter(r["status"] for r in rows))
    for label in ["distribution", "reset-moderate", "reset-strong", "reset-large", "reset-extreme"]:
        q = [r for r in rows if r["row"] == label and r.get("retries") is not None]
        retries = [r for r in q if r["retries"]]
        print(
            label,
            len(q),
            "direct",
            sum(bool(r["no_retry_success"]) for r in q),
            "passed",
            sum(r["passed"] for r in q),
            "recovered after retry",
            sum(r["passed"] for r in retries),
            "of",
            len(retries),
        )
    return rows


if __name__ == "__main__":
    args = argparse.ArgumentParser()
    args.add_argument("name")
    args.add_argument("prefix", type=Path)
    args.add_argument("--interrupted", type=Path)
    opt = args.parse_args()
    folder = Path(os.environ["WALL_RUN"]) / "matrix" / opt.name
    export(folder, opt.prefix, json.loads(opt.interrupted.read_text()) if opt.interrupted else ())
