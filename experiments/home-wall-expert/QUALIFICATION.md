# Wall qualification protocol

A block freezes one controller, simulator and evaluation script. The 100% objective applies separately to every row. All activity is simulation only. This is a finite-sample test. A successful run cannot guarantee performance on all realizations of Gaussian disturbances or on real hardware.

## Case allocation

| Family | Rows | Episodes |
|---|---:|---:|
| Fixed profiles and single-color walls at four severities | 4 | 48 |
| Single towers, one through five levels at four severities | 4 | 20 |
| Known problem layouts and recovery events | 1 | 12 |
| Shared random distribution | 1 | 100 |
| Matched random starts, four severities | 4 | 400 |
| 13 cold phases at strong, 1.5× and 2× | 39 | 3,900 |
| 12 physical faults at the same three severities | 36 | 3,600 |
| Nudge and recovery tests at those three severities | 3 | 300 |
| **Total** | **92** | **8,380** |

The 8,300 randomized cases use a reserved block. The fixed examples and known regressions have separate roles. The general reset rows use two to eight columns and the 40/40/20 split for maxima four, five and shorter. Seeds and strata are declared by `protocol.py` before the first controller action. Motor scale, fixed bias range and delay vary by severity. The other draws, including cube colors, are paired. All families remain active.

The manifest includes source and case hashes. Each start is written to disk first. Completed records are never replaced. The next batch selects only cases without a start ticket or a result. If a worker is interrupted, its ticket remains. The report counts it without assigning credit. A missed intervention, invalid case, safety stop, incomplete row or audited failure prevents qualification. An original result is never retroactively changed by a later success. Keep the data out of training and use a fresh reserved block after any controller revision.

## Timing and feasibility

Use 240 Hz physics and 30 Hz control. An episode lasts 15 plus 30 seconds per target cube. The real prefix, retries, staging and final uninterrupted three seconds all consume that clock. A scripted takeover must leave the complete dwell and at least 120 control opportunities for a retry. This four-second reserve is a fixture eligibility check only. A takeover during the final dwell needs the remaining valid dwell time. Eligibility does not promise a successful recovery. The score never waives time or adds a retry budget.

Reset includes the physical inventory and a sampled route with distinct bodies and clearance. The sweep is nominal kinematics and cannot establish collision-free motion under noise. If no tested route works, report unresolved geometry without replacing the failed attempt. Settled target bodies and their support identity are protected throughout. The copy uses 29 mm cubes at 29 mm pitch.

## Events and evidence

Cold phases cover approach, descent, partial closure, loaded lift, transfer, lowering, final alignment, opening, withdrawal, inspection, a correction in progress, staging and final dwell. The evaluator varies how many cells are present before the handoff and the point within a phase. A fresh controller receives current privileged state and ordinary command history. The hardware state, delay queue, old disturbances, contacts and prior grasp evidence continue uninterrupted.

Faults cover empty closure, stalled reach, loss of a genuine grasp, a shifted support, stuck opening, off-center delivery, later slide, a wrong color, a disturbed neighbor, two directions of loaded-base displacement and commanded overtravel during a real correction. A commanded fault is distinct from evidence of its occurrence. Interventions stop before takeover. A failed prefix stays in the report as incomplete.

Each nudge row contains 25 trials of each of four types. An inward neighbor or a shifted two-high base requires actual corrective motion through the face of the incoming, genuinely gripped cube. The other trials test safe alternatives after a top or neighbor has shifted. The first 32 use all eight combinations of 0.7× and 1.3× wood, jaw and table friction at maximum transfer and command delay. The rest use continuous material draws. Additional bare-pad diagnostics run separately. An ungrasped push is never allowed to suppress jitter.

The held-slide audit uses independent body positions, side impulses, retained grip and arm contact masks. It requires a supported neighbor, a displacement and reduction in error each greater than 0.5 mm, and no direct arm strike on the corrected body. A rider must stay supported, move at least 0.45 mm in the intended direction and drift less than 1.5 mm relative to the base. The full wall must also pass. Regrasp alone does not prove a slide.

## Scoring and interpretation

The independent sensor and motor reconstruction checks timing, commanded slew, arrival, noise, clipping and the shared per-grasp rule. The terminal interval is checked from all 720 raw samples. The main thresholds are 3 mm grid error, 2 mm between layers, 3 mm row vector error, 2 mm vertical error, 0.65 mm numerical face tolerance, 3° tilt, 5° yaw and 2 mm center-of-mass margin. Each replica must be clear of the arm, with at least 40 mm to the monitored finger landmarks. Maximum linear speed is 10 mm/s and maximum angular speed is 0.2 rad/s. A renewed invalid tick resets the dwell.

The evidence report gives attempted, interrupted, untested, missed, invalid, failed, physically successful and audited pass counts. Wilson intervals use all attempted cases in the row. Subgroups share layouts across severity. Do not treat their outcomes as independent samples when comparing controllers. The 100% objective is never reduced in response to a difficult case.

## Stateless teacher audit

For the revised controller each executed teacher command must match an independently constructed expert queried on the same simulator snapshot. The harness checks the selected phase, body and cell, five issued arm angles, close intent and any stop decision. It computes a running digest over the verified commands and the associated phase and IDs. The offline verification recomputes it from the saved control records beginning at the handoff. Deliberate fixture commands are outside the evaluated suffix. All teacher actions, including recovery and retries, are inside it.

The separate restart tests reconstruct the simulator from actual executed commands and physical interventions. They create a new teacher at each remaining decision and compare the resulting suffix with an uninterrupted rollout. See [invariance.py](invariance.py) and [test_stateless.py](test_stateless.py). Prior stateful evaluations remain historical. A physical success cannot compensate for a query mismatch.
