# Angular correction estimates in degrees

See the [study](reliability.md) for the camera assumptions, sampling design and limits of these estimates. Intervals show the central 95% of episode resamples. Zero tests show the change in median validation error after fixing only that angle at zero and refitting the others. Positive values mean worse agreement.

## Right arm

### Fixed camera center

| Joint | Refit | Median | Resample interval | Zero Δ mm | Zero Δ px |
|---|---|---|---|---|---|
| Pan | −1.51 | −1.47 | −1.88 to −1.07 | +0.51 | +0.15 |
| Shoulder lift | +1.92 | +2.00 | +1.22 to +2.61 | +0.68 | −0.16 |
| Elbow | −10.89 | −11.11 | −12.00 to −9.69 | +3.79 | +2.46 |
| Wrist flex | −2.38 | −2.22 | −3.43 to −1.19 | +0.27 | +0.65 |
| Wrist roll | +0.58 | +0.74 | −1.75 to +2.63 | +0.00 | +0.06 |

Elbow correlations with shoulder lift and wrist flex were −0.91 and −0.95. 50 of 500 elbow estimates reached the −12° bound.

| Fixed elbow | Refitted lift | Refitted flex | Pinch mm | Wrist px |
|---|---|---|---|---|
| −12.00 | +2.55 | −1.42 | 7.03 | 12.20 |
| −10.00 | +1.41 | −3.16 | 7.31 | 11.67 |
| −8.00 | +0.27 | −4.93 | 7.66 | 11.80 |
| −6.00 | −0.87 | −6.78 | 8.03 | 12.28 |
| −4.00 | −1.91 | −8.58 | 8.67 | 12.47 |
| −2.00 | −3.06 | −10.00 | 9.69 | 13.09 |
| +0.00 | −5.01 | −10.00 | 10.74 | 14.19 |

### Movable camera center

| Joint | Refit | Median | Resample interval | Zero Δ mm | Zero Δ px |
|---|---|---|---|---|---|
| Pan | −2.13 | −2.11 | −2.45 to −1.72 | +0.35 | −0.47 |
| Shoulder lift | +0.25 | +0.34 | −0.55 to +1.22 | −0.06 | +0.20 |
| Elbow | −7.89 | −8.02 | −9.57 to −6.59 | +1.24 | +1.59 |
| Wrist flex | −5.00 | −4.87 | −6.47 to −3.44 | +0.26 | +1.04 |
| Wrist roll | +3.89 | +4.18 | +2.02 to +5.98 | +0.07 | +0.17 |

Elbow correlations with shoulder lift and wrist flex were −0.94 and −0.91. 0 of 500 elbow estimates reached the −12° bound.

| Fixed elbow | Refitted lift | Refitted flex | Pinch mm | Wrist px |
|---|---|---|---|---|
| −12.00 | +2.56 | −1.14 | 7.14 | 12.78 |
| −10.00 | +1.44 | −3.01 | 6.86 | 12.14 |
| −8.00 | +0.31 | −4.89 | 7.01 | 11.93 |
| −6.00 | −0.79 | −6.93 | 6.83 | 12.04 |
| −4.00 | −1.75 | −8.94 | 6.85 | 12.55 |
| −2.00 | −2.83 | −10.00 | 7.01 | 12.73 |
| +0.00 | −4.53 | −10.00 | 8.21 | 13.51 |

### Separate fits

| Group | Episodes | Wrist frames | Pan | Shoulder lift | Elbow | Wrist flex | Wrist roll |
|---|---|---|---|---|---|---|---|
| lift | 48 | 505 | −2.35 | −1.68 | −5.44 | −7.07 | −0.10 |
| sort | 98 | 62 | −3.76 | +1.00 | −9.20 | −1.22 | +1.28 |
| stack | 99 | 1220 | −1.71 | −0.13 | −7.57 | −5.19 | +1.91 |

| Fitted on | Evaluated on | Pinch mm | Wrist px |
|---|---|---|---|
| lift | sort | 7.04 | 11.31 |
| lift | stack | 6.46 | 11.23 |
| sort | lift | 11.68 | 37.08 |
| sort | stack | 11.10 | 38.11 |
| stack | lift | 4.37 | 10.11 |
| stack | sort | 7.65 | 10.02 |

| Assumption | Pan | Shoulder lift | Elbow | Wrist flex | Wrist roll | Pinch mm | Wrist px |
|---|---|---|---|---|---|---|---|
| Fixed | −1.51 | +1.92 | −10.89 | −2.38 | +0.58 | 6.95 | 11.73 |
| Movable | −2.13 | +0.25 | −7.89 | −5.00 | +3.89 | 6.97 | 11.92 |
| No fingertip labels | −2.51 | −0.27 | −6.78 | −6.78 | +0.21 | 6.24 | 11.62 |
| Wider bounds | −1.51 | +1.92 | −10.89 | −2.38 | +0.58 | 6.95 | 11.73 |

## Left arm

### Fixed camera center

| Joint | Refit | Median | Resample interval | Zero Δ mm | Zero Δ px |
|---|---|---|---|---|---|
| Pan | −2.93 | −2.94 | −3.75 to −2.21 | +0.15 | +7.87 |
| Shoulder lift | −0.80 | −0.85 | −2.10 to +0.20 | +0.11 | −0.72 |
| Elbow | −5.56 | −5.47 | −7.05 to −3.34 | −0.27 | +2.94 |
| Wrist flex | +0.23 | +0.21 | −1.70 to +2.06 | +0.01 | −0.31 |
| Wrist roll | −0.13 | −0.16 | −2.51 to +2.56 | +0.01 | +0.07 |

Elbow correlations with shoulder lift and wrist flex were −0.98 and −0.46. 0 of 500 elbow estimates reached the −12° bound.

| Fixed elbow | Refitted lift | Refitted flex | Pinch mm | Wrist px |
|---|---|---|---|---|
| −12.00 | +2.39 | +5.01 | 11.15 | 22.38 |
| −10.00 | +1.51 | +3.38 | 10.95 | 20.50 |
| −8.00 | +0.53 | +1.83 | 10.80 | 19.98 |
| −6.00 | −0.55 | +0.52 | 10.61 | 21.00 |
| −4.00 | −1.66 | −0.87 | 10.48 | 21.76 |
| −2.00 | −2.78 | −2.18 | 10.37 | 23.19 |
| +0.00 | −3.90 | −3.57 | 10.30 | 24.07 |

### Movable camera center

| Joint | Refit | Median | Resample interval | Zero Δ mm | Zero Δ px |
|---|---|---|---|---|---|
| Pan | −3.06 | −3.08 | −3.92 to −2.29 | −0.20 | +6.01 |
| Shoulder lift | −0.73 | −0.82 | −2.09 to +0.08 | +0.16 | −0.10 |
| Elbow | −5.34 | −5.14 | −6.77 to −2.99 | −0.14 | +1.63 |
| Wrist flex | −2.21 | −2.22 | −4.53 to −0.18 | −0.09 | +1.76 |
| Wrist roll | +4.47 | +4.45 | +0.80 to +7.00 | −0.06 | +0.43 |

Elbow correlations with shoulder lift and wrist flex were −0.98 and −0.68. 0 of 500 elbow estimates reached the −12° bound.

| Fixed elbow | Refitted lift | Refitted flex | Pinch mm | Wrist px |
|---|---|---|---|---|
| −12.00 | +2.69 | +2.27 | 10.31 | 20.13 |
| −10.00 | +1.76 | +0.78 | 10.46 | 19.26 |
| −8.00 | +0.72 | −0.50 | 10.54 | 17.71 |
| −6.00 | −0.37 | −1.79 | 10.28 | 17.54 |
| −4.00 | −1.46 | −3.25 | 10.14 | 17.54 |
| −2.00 | −2.57 | −4.65 | 9.97 | 19.19 |
| +0.00 | −3.69 | −6.05 | 10.06 | 19.24 |

### Separate fits

| Group | Episodes | Wrist frames | Pan | Shoulder lift | Elbow | Wrist flex | Wrist roll |
|---|---|---|---|---|---|---|---|
| left_A | 42 | 169 | −2.47 | −0.69 | −4.65 | −3.28 | −0.38 |
| left_B | 50 | 132 | −2.20 | −1.31 | −4.22 | −2.50 | +4.68 |

| Fitted on | Evaluated on | Pinch mm | Wrist px |
|---|---|---|---|
| left_A | left_B | 9.57 | 24.03 |
| left_B | left_A | 8.86 | 23.14 |

| Assumption | Pan | Shoulder lift | Elbow | Wrist flex | Wrist roll | Pinch mm | Wrist px |
|---|---|---|---|---|---|---|---|
| Fixed | −2.93 | −0.80 | −5.56 | +0.23 | −0.13 | 10.57 | 21.13 |
| Movable | −3.06 | −0.73 | −5.34 | −2.21 | +4.47 | 10.20 | 17.61 |
| No fingertip labels | −2.85 | −1.01 | −4.48 | −3.14 | +2.21 | 8.11 | 24.86 |
| Wider bounds | −2.93 | −0.79 | −5.56 | +0.23 | −0.13 | 10.57 | 21.13 |
