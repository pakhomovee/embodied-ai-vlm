# Reading the wall evaluation

These diagnostics summarize the immutable records of one simulator campaign. A later development run cannot replace a qualification outcome. For the complete protocol see [QUALIFICATION.md](QUALIFICATION.md).

## Episodes

The episodes file has one row per scheduled case. Use the matrix index to locate the physical trace. A seed may appear at several noise levels. The two SHA-256 fields identify the complete fixed episode parameters and the retained trace. The analyst can use these identifiers to reproduce a failure. The controller receives no seed or future actuator samples.

- A pass requires the event to occur, physical success and the required audits. A missed event remains incomplete even if the wall eventually stood. Each known interruption earns zero credit. Pending covers unstarted cases and live workers. The exporter identifies an interruption only from a separate list of closed worker tickets.
- The profile lists column heights in reference order. The stock count is the number of physically available bodies at reset. Friction values are multipliers on the corresponding simulator materials. Motor delay uses 30 Hz control intervals. Servo delay uses additional 240 Hz ticks.
- A direct build has one audited delivery and one valid check per cell, with no logged retry, staging, drop, stall, push, slide or repair phase. The indicator is defined for reset episodes only. A failed direct build does not imply that the controller retried. A successful nudge can complete a wall without a retry.
- The elapsed clock includes any setup prefix and handoff. Retries, checks and phase counts describe the evaluated actor. The longest phase counts consecutive controls. A stall flag marks a phase reaching 120 controls outside final dwell. A lost-grip flag is the auditor's observation of a previously airborne load losing opposed contact while closure is requested. The cube may be recovered. Clipping counts individual arm-joint values on arrival.
- The final error columns are maximum absolute errors among measured occupied cells or interfaces. Empty or inapplicable entries contribute zero. Read the valid-cell count and the outcome first. A small maximum on an unfinished wall does not imply success.
- The dwell column gives the longest uninterrupted valid interval in physics ticks. A pass requires 720. Peak jaw load uses the measured per-pad impulse multiplied by 240. The full peak covers every tick, including the last partial interval. The setup peak stops at handoff. The evaluated peak starts with the first action of the new controller and stays blank for a missed handoff. The separate final-control peak helps reproduce stops. The reported tick is one-based. Simulator impulses should not be used as real-world safety limits.
- A logged push or slide is an attempt. For a recorded held slide, overshoot is the positive part of measured travel minus requested correction in mm, with the largest value reported when several occurred. A logged approach does not establish a verified push. The separate [contact audit](audit_contact.py) checks the actual motion.

## Group and placement tables

Each group is a different view of the same cases. Avoid summing across dimensions. Low friction means a multiplier below 0.9, middle includes 0.9 through 1.1, and high means above 1.1. The all-attempts row includes known interruptions. Other groups need recorded parameters and outcomes. Intervals are two-sided 95% Wilson bounds, expressed as fractions.

The placement file counts the first recorded check for a particular target cell after a handoff or reset. A check succeeds locally when the intended physical body is present at that cell and has no issue there. A later correction does not replace this measurement. Columns and levels start at one. Slot order runs bottom to top within each column before moving to the next column. This is a target index, independent of build order. Omitted cells had no check and are excluded from this conditional diagnostic. A single episode contributes several correlated checks. The placement intervals are descriptive.

## Reproducing the export

Run the separate frozen verifier for the original campaign first. From this directory, substitute the actual campaign name and a new output prefix.

```bash
WALL_SOFTWARE=1 ./run matrix_details.py my-pilot /tmp/wall-report
```

The optional `--interrupted` argument takes the path of a JSON array of confirmed interrupted case indices. The script validates case identity, ticket existence, version, case list, run manifest and terminal time for passes. It never modifies the campaign. Its summary checks complement the frozen verifier's inspection of individual traces.
