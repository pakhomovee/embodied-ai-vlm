"""Inspect panel denominators, audit outcomes and label eligibility.

No simulation, training or deletion. The review never infers physical
impossibility from an unsuccessful controller.
"""

import argparse
import json
import os
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np

from assessment import wilson
from audit_contact import confirmed_correction
from evidence import dumps, sha256, verify
from query_check import verify_pairs


def rate(k, n):
    if not n:
        return "—"
    low, high = wilson(k, n)
    return f"{k}/{n} ({100 * k / n:.1f}%, 95% CI {100 * low:.1f}–{100 * high:.1f}%)"


def tier(r):
    condition = r["case"]["tier"]
    if condition:
        return condition
    if "motor" not in r:
        return "unknown"
    return "strong" if max(r["motor"]["sigma"]) > 1 else "moderate"


def inspect_failure(r):
    if r["status"] == "invalid":
        return dict(category="harness error", why=r.get("error", "")[-220:])
    if not r.get("triggered", False):
        return dict(category="fixture incomplete", why=r["missed_reason"] or "prefix " + r["end"])
    if r["issues"]:
        issue = min(r["issues"], key=r["issues"].get)
        return dict(category="controller correction required", why=issue, first=r["issues"][issue])
    if not r["passed"] and r["end"] in ("reference moved", "reference structure"):
        return dict(category="investigate damage", why=r["end"], first=r["controls"] - 1)
    if not r["passed"]:
        return dict(category="unresolved", why=r["end"] + " at " + r["phase"])
    if (
        r["failures"]
        or r["dropped"]
        or r["pushes"]
        or r.get("slides")
        or any(
            r.get(k) for k in ("contact_repairs", "level_attempts", "top_rechecks", "spacing_repairs")
        )
        or len(r["checks"]) > sum(r["shape"])
        or r["warnings"]
    ):
        return dict(category="review recovery", why="inspect retries and corrective contacts")
    if r["case"]["event"] != "reset":
        return dict(category="takeover", why="intervention prefix excluded")
    return dict(category="clean candidate", why="no detected recovery or audit failure")


def first_symptom(r):
    events = []
    for e in r.get("events", []):
        if e[2] in (
            "stage",
            "recover",
            "wait",
            "unwedge",
            "reseat",
            "nudge",
            "repinch",
            "probe_stack",
            "column_slide",
            "level_base",
            "check_stack",
        ):
            events.append((e[0], e[3], e[-1], e[-2]))
    for c in r.get("checks", []):
        for k, b in enumerate(c["issue"]):
            if b and b[0] != "empty":
                events.append((c["t"], ",".join(b), c["ids"][k], k))
    return min(events, default=None)


def summarize(rows):
    valid = [r for r in rows if r["status"] != "invalid"]
    passed = [r for r in valid if r["passed"]]
    successes = [r for r in valid if r["physical_success"]]

    def quant(sample):
        return [round(float(q), 4) for q in np.quantile(sample, [0.5, 0.95, 1])] if sample else None

    result = dict(
        total=len(rows),
        physical=len(successes),
        passed=len(passed),
        status=Counter(r["status"] for r in rows),
        reasons=Counter(r["end"] for r in rows),
        checks=Counter(k for r in valid for k in r["issues"]),
        all_recorded_passed=bool(rows) and len(rows) == len(passed),
        qualifies=False,
        passed_ci=wilson(len(passed), len(rows)),
        reviews=Counter(inspect_failure(r)["category"] for r in rows),
        conditional_completion_s=quant([r["ticks"] / 240 for r in passed]),
        worst_grid_mm=quant([max(r["final"]["grid"]) for r in passed]),
        worst_layer_mm=quant([max(r["final"]["layer"]) for r in passed if max(r["shape"]) > 1]),
        worst_gap_mm=quant([max(map(abs, r["final"]["gap"])) for r in passed]),
        first_attempt=sum(
            r["passed"]
            and not r["failures"]
            and not r["dropped"]
            and not r["pushes"]
            and not r.get("slides")
            and not any(
                r.get(k)
                for k in ("contact_repairs", "level_attempts", "top_rechecks", "spacing_repairs")
            )
            and len(r["checks"]) == sum(r["shape"])
            for r in valid
            if r["case"]["event"] == "reset"
        ),
        timeouts=sum(r["end"] == "timeout" for r in valid),
        blocked=sum(r["end"] == "safety stop" for r in valid),
        clips=sum(r["clips"] for r in valid),
        retries=sum(r["failures"] for r in valid),
        nudge_kinds=Counter(p["kind"] for r in valid for p in r["pushes"]),
        held_slide_reasons=Counter(p["reason"] for r in valid for p in r.get("slides", [])),
        nudge_reasons=Counter(p["reason"] for r in valid for p in r["pushes"]),
        stalls=sum(r["stalls"] for r in valid),
        drops=sum(r["dropped"] for r in valid),
    )
    return result


def panel_report(folder, verify_files=False):
    info = json.loads((folder / "run.json").read_text())
    if sha256(folder / "cases.jsonl") != info["manifest"]:
        raise ValueError("case manifest changed")
    for fn, h in info["source"].items():
        if sha256(folder / "src" / fn) != h:
            raise ValueError("source mismatch " + fn)
    cases = list(map(json.loads, (folder / "cases.jsonl").read_text().splitlines()))
    rows = list(map(json.loads, (folder / "results.jsonl").read_text().splitlines()))
    seen = set()
    review = []
    buckets = defaultdict(list)
    n_traces = 0
    for r in rows:
        i = r["idx"]
        if i in seen or r["case"] != cases[i]:
            raise ValueError("case manifest alignment failed")
        seen.add(i)
        if "trace" in r:
            if verify_files:
                path = folder / r["trace"]
                assert sha256(path) == r["sha256"]
                with np.load(path, allow_pickle=False) as z:
                    verify_pairs(r, z["controls"])
                    if r["case"]["suite"] == "nudge-replay" and r["passed"]:
                        if r["case"]["event"] in ("inward", "inward_loaded"):
                            if not confirmed_correction(z, r):
                                raise ValueError("unconfirmed physical correction")
                        elif r["pushes"]:
                            raise ValueError("uncalibrated bare-pad push")
                    v = verify(z)
                    assert v == r["audit"]
            n_traces += 1
        label = inspect_failure(r)
        review.append(
            dict(
                idx=i,
                case=cases[i],
                **label,
                symptom=first_symptom(r),
                trace=r.get("trace"),
                training=False,
            )
        )
        buckets[(r["case"]["event"], tier(r))].append(r)
    summary = summarize(rows)
    summary.update(
        version=info["version"],
        traces=n_traces,
        scheduled=len(cases),
        not_run=sorted(set(range(len(cases))) - seen),
    )
    # A passing development panel (or a subgroup) must never be
    # mistaken for a sealed, fully verified qualification block.
    summary["complete_panel_pass"] = summary["all_recorded_passed"] and len(cases) == len(rows)
    summary["breakdown"] = [
        dict(event=e, tier=k, **summarize(g)) for (e, k), g in sorted(buckets.items())
    ]
    lines = [
        "# " + folder.name,
        "",
        f"Controller {info['version']}. {len(rows)} of {len(cases)} scheduled cases have results. This panel describes simulation only.",
        "",
        "| Event | Motor tier | Physical completions | Audited passes | Failed | Incomplete | Invalid |",
        "|---|---|---:|---|---:|---:|---:|",
    ]
    for r in summary["breakdown"]:
        c = r["status"]
        lines.append(
            f"| {r['event']} | {r['tier']} | {r['physical']}/{r['total']} | {rate(r['passed'], r['total'])} | {c['fail']} | {c['incomplete']} | {c['invalid']} |"
        )
    lines += [
        "",
        "Wilson intervals count every attempted case in the row. Reused layouts across rows are paired and should not be treated as independent evidence. Only the separate verified qualification matrix can qualify a controller. Review flags identify where to investigate. Simulator evidence cannot demonstrate hardware performance.",
        "",
    ]
    return summary, review, "\n".join(lines)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("names", nargs="+")
    p.add_argument("--verify", action="store_true")
    args = p.parse_args()
    for name in args.names:
        folder = Path(os.environ["WALL_RUN"]) / "panel" / name
        report, review, md = panel_report(folder, args.verify)
        (folder / "summary.json").write_text(dumps(report) + "\n")
        (folder / "report.md").write_text(md)
        (folder / "review.jsonl").write_text("".join(dumps(x) + "\n" for x in review))
        print(name, report["status"], report["reviews"], report["traces"])


if __name__ == "__main__":
    main()
