# Refined teacher benchmark

These values come from the original TA-refined DAgger training notes. The controller used nominal per-joint step limits and a 45-second horizon with a three-second Lift hold. Uniform arm perturbations were applied before travel and step limits. The gripper bit was unchanged. The evaluation in [this experiment](../spec.md#evaluation-protocol) uses different horizons, starts and a learned student.

| Check | Lift | Stack | Sort |
|---|---:|---:|---:|
| Fresh mixed, clean | 120/120 | 120/120 | 120/120 |
| Fresh mixed, ±3° | 104/120 | 120/120 | 120/120 |
| Extreme, ±2° regression | 40/40 | 40/40 | 40/40 |
| Descent with a 10° pan offset, otherwise clean | 40/40 | 40/40 | 40/40 |
| Descent with a 7° pan offset and ±3° noise | 37/40 | 40/40 | 40/40 |
| Lowering with a 7° pan offset and ±3° noise | — | 40/40 | 40/40 |
| Saved student disagreement handoffs with ±3° noise | 3/3 | 1/1 | 1/1 |
