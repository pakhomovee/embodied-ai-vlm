"""Reproduce individual examples or named, previously inspected development panels."""

import argparse
import os
from dataclasses import replace
from pathlib import Path

from assessment import Case, panel
from evidence import dumps
from protocol import build
from qualification import identity
from review import panel_report
from revision import VERSION

# A published regression panel is never a new qualification attempt.
PANELS = ("distribution", "reset-moderate", "reset-strong", "nudge-strong")


def examples(name):
    if name == "wall44":
        return [Case(1016122, "strong", (4, 4))]
    source = "nudge-strong" if name == "repair" else name
    if source not in PANELS:
        raise ValueError(name)
    cases = next(row.cases for row in build(block=2) if row.name == source)
    if name == "repair":
        cases = [cases[5]]
    suite = "nudge-replay" if source == "nudge-strong" else "inspected-development"
    return [replace(case, suite=suite) for case in cases]


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("label", help="Unused directory name below WALL_RUN/panel")
    cli.add_argument("--suite", choices=("wall44", "repair", *PANELS), default="wall44")
    cli.add_argument("-j", "--workers", type=int, default=1)
    args = cli.parse_args()
    if args.label in ("", ".", "..") or Path(args.label).name != args.label:
        cli.error("provide a single, unused evaluation name")
    if not 1 <= args.workers <= 32:
        cli.error("use 1 to 32 workers")
    folder = Path(os.environ["WALL_RUN"]) / "panel" / args.label
    if folder.exists():
        cli.error(f"output already exists at {folder}, choose a new label")
    cases = examples(args.suite)
    pin = identity()
    print(f"{VERSION} | {args.suite} | {len(cases)} cases | {pin['files']} simulator files verified")
    results = panel(folder, cases, min(len(cases), args.workers), save="poses")
    report, flags, markdown = panel_report(folder, verify_files=True)
    report["suite"] = args.suite
    report["simulator"] = pin
    report["compared_decisions"] = sum(
        r.get("queries", {}).get("fresh_comparisons", 0) for r in results
    )
    report["issued_commands"] = sum(r.get("queries", {}).get("executed", 0) for r in results)
    (folder / "summary.json").write_text(dumps(report) + "\n")
    (folder / "review.jsonl").write_text("".join(dumps(f) + "\n" for f in flags))
    (folder / "report.md").write_text(markdown)
    if len(cases) == 1:
        row = results[0]
        print(
            dumps(
                {
                    k: row.get(k)
                    for k in (
                        "status",
                        "end",
                        "shape",
                        "handoff",
                        "ticks",
                        "controls",
                        "checked",
                        "dwell",
                        "issues",
                        "queries",
                    )
                }
            )
        )
    print(
        f"{report['passed']}/{report['scheduled']} audited passes | {report['compared_decisions']} comparisons | {folder}"
    )
    return 0 if report["complete_panel_pass"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
