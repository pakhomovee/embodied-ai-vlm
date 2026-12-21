# TA walkthrough reconstructions

[Station geometry, measured camera views and remaining calibration work](station-audit.md) · [Interactive demo comparison](station-views.html)

The two phone recordings now have separate metric, textured 3D scans and articulated SAPIEN profiles. Use the scan to inspect the photographed instant from a different viewpoint. Use the articulated profile for camera simulation, free motion and demonstration replay. The stationary CAD fit records effective root and joint poses for each arm. The recorded-demo path uses the archived calibration and starting state.

| Physical station | Navigable model | Turntable | Held-out phone comparison | Fitted CAD |
| --- | --- | --- | --- | --- |
| IMG_8490 | [Metric USDZ](../../runs/walkthroughs/station_8490/metric-scan.usdz) | [Scan](../../runs/walkthroughs/station_8490/scan-orbit.mp4) · [Simulator](../../runs/walkthroughs/station_8490/sim-orbit.mp4) | [Frame 637](../../runs/walkthroughs/station_8490/phone-637-comparison.jpg) · [Frame 665](../../runs/walkthroughs/station_8490/phone-665-comparison.jpg) | [Walkthrough pose](../../runs/walkthroughs/station_8490/fitted-cad.png) |
| IMG_8491 | [Metric USDZ](../../runs/walkthroughs/station_8491/metric-scan.usdz) | [Scan](../../runs/walkthroughs/station_8491/scan-orbit.mp4) · [Simulator](../../runs/walkthroughs/station_8491/sim-orbit.mp4) | [Frame 517](../../runs/walkthroughs/station_8491/phone-517-comparison.jpg) · [Frame 545](../../runs/walkthroughs/station_8491/phone-545-comparison.jpg) | [Walkthrough pose](../../runs/walkthroughs/station_8491/fitted-cad.png) |

The two profiles can each replay either archived Sort camera session. The association between physical stations and archive sessions is unknown. Both the raw scans and the simulator's station-specific meshes and textures can be viewed using the project environment. The packaged USDZ and audit outputs are generated under `runs/walkthroughs`. The assets used by the viewer are stored under `assets/stations`.

```sh
uv run --locked python -m scripts.view_ta --setup station_8490 --scan
uv run --locked --extra raytrace python -m scripts.view_ta --setup station_8491 --walkthrough-pose --lighting walkthrough --path-traced
uv run --locked --extra lerobot-data python -m scripts.view_ta --setup station_8490 --task sort --episode 23
```

With `--path-traced`, free and mounted views switch to Mitsuba after 0.4 seconds at rest. Navigation and replay use SAPIEN. The side preset uses side area lights and the other presets use overhead area lighting for the refined view. Add `--snapshot preview.png` to save a path-traced still. [8490 preview](../../runs/walkthroughs/station_8490/path-traced.png) · [8491 preview](../../runs/walkthroughs/station_8491/path-traced.png)

WASD translates the free camera, Q/E changes its height and Shift-drag orbits. In an articulated scene, number keys select the free, front and wrist cameras. Space plays a recording. The archive, walkthrough and side-light options can be selected independently of the station. Test lighting has no calibrated reference.

## Geometry and surface evidence

Both clips were decoded upright at 720 × 1280. Each quarter-second contributes its sharpest frame by grayscale Laplacian variance. The 21–23 s interval of IMG_8490 and 17–19 s interval of IMG_8491 were excluded before feature matching, meshing, texture baking and pose fitting. The source hashes and split intervals are in the [capture manifest](../../configs/reconstruction/walkthroughs.json).

COLMAP sequential and exhaustive matching followed by bundle adjustment registered 74 of 137 fitting views for 8490 and 96 of 106 for 8491. The sparse models have 4,482 and 6,608 points. This Mac's COLMAP lacks GPU stereo. Apple Object Capture produced the dense meshes and color, normal and ambient-occlusion maps. Each mesh has 49,999 triangles and a 4096 × 4096 color atlas. Camera-center registration puts both meshes in the simulator's table coordinate frame. The median discrepancy between the two independent camera solutions was 4.4 mm and 9.3 mm respectively. Absolute scale inherits the handout geometry.

Held-out cameras were localized from descriptor correspondences to the frozen sparse model. The verifier excludes a 65 px radius around scored landmarks when estimating each camera pose. It projects nominal tape intersections and independently triangulated wrist-board corners into two held-out frames per station. The overlay displays the dense surface at that recovered viewpoint. These are internal checks on known stations. Landmark identities were hand-annotated during the reconstruction study.

| Station | Table median / P90 | Board median / P90 | Multi-view surface support |
| --- | --- | --- | --- |
| 8490 | 7.0 / 18.2 px, 8 marks | 10.0 / 18.3 px, 8 marks | 32.8% of reconstructed triangle area |
| 8491 | 12.9 / 20.6 px, 8 marks | 8.8 / 12.3 px, 4 marks | 75.5% of reconstructed triangle area |

The target is 5.4 px median and 14.4 px P90 in each group. Both stations miss it. The nominal 32 mm board gives reconstructed edges from 24.9 to 29.8 mm across the two stations. Misregistration, picking an inset board edge and reconstruction error can all contribute. This check provides no independent submillimetre scale guarantee.

The coverage meshes color triangle area green when at least three registered cameras see the surface with at least six degrees of angular separation from the first supporting view. Amber denotes single or narrow-angle support. Red denotes unverified surfaces. The test uses positive front-facing normals and a 6 mm depth-buffer tolerance at half resolution. It measures support for reconstructed surfaces; omitted surfaces have no triangles to count. The boom, loose cables and below-table regions have visible holes or stretches. [8490 coverage](../../runs/walkthroughs/station_8490/surface-coverage.ply) · [8491 coverage](../../runs/walkthroughs/station_8491/surface-coverage.ply)

## Articulated geometry and textures

The articulated viewer uses the CAD tabletop and excludes torn scan fragments around its edges. The full surroundings are visible in the raw scan view. The camera barrels, board components, clamp and boom hardware are visual estimates from the close-ups. The cable runs attach to their respective links and meet at joint axes. They approximate routing and slack visually, without cable tension or contact forces. [Clamp](../../runs/walkthroughs/station_8491/hardware-clamp.png) · [Wrist board](../../runs/walkthroughs/station_8491/pcb.png) · [Wrist lens](../../runs/walkthroughs/station_8491/hardware-barrel.png) The robot, jaws and board mounts articulate with the existing CAD. Each scan has a separate cropped point set for each follower. The frozen walkthrough pose minimizes a robust nearest-surface error for the six joints, planar root translation and base yaw, with bases seated and both jaws above the table. The right arm also uses the triangulated wrist-board center as a fit anchor. The held-out board projections give the independent check. Colored cube points initialize the photographed placement. These estimates are inspection poses and have no hardware-command role.

The 1920 × 960 tabletop atlas rectifies annotated clear surfaces and tape from multiple fitting views. The nominal tape layout defines the strip edges. Color and brightness masks exclude cubes and strong shadows, and grain is interpolated separately within tape and laminate. Local normalization retains laminate grain, while unobserved table regions use the parametric geometry and estimated materials. Coverage intensity records the number of supporting samples. The articulated stations now use the shared close-up with perspective-corrected mesh coordinates. Cube atlases use photographed G/7 and B/C ink, edges and grain, with catalogue artwork on the opposite face. Diffuse chromaticity is anchored to the calibrated course pigment. An initial direct exposure normalization made station 8491 green disappear from all 1,190 left-wrist color detections. The smoke test now checks the corrected cube through the native camera during a carry. Fine text beyond the recorded resolution remains unresolved. [8490 tabletop coverage](../../assets/stations/station_8490/table-coverage.png) · [8491 tabletop coverage](../../assets/stations/station_8491/table-coverage.png)

The effective table and tape reflectances use neutral-atlas render/recording ratios on episode IDs divisible by ten. Final evaluation uses disjoint IDs congruent to three modulo five. SAPIEN and Mitsuba read the same posed mesh and texture assets. The two 128-sample area-light renders freeze Sort 23 at frame 232. Free cables, ambient occlusion and illumination baked into the static scan remain limitations for arbitrary relighting. [Overhead front](../../runs/walkthroughs/station_8491/mitsuba-overhead-front.png) · [Side-lit front](../../runs/walkthroughs/station_8491/mitsuba-side-front.png) · [Overhead left wrist](../../runs/walkthroughs/station_8491/mitsuba-overhead-left-wrist.png) · [Side-lit left wrist](../../runs/walkthroughs/station_8491/mitsuba-side-left-wrist.png)

### Measured appearance in reserved robot views

These archived measurements and paired recordings predate the tabletop, wrist and lighting corrections. The fitted CAD snapshots and simulator orbits show the updated scene.

| Metric | Station 8490 | Station 8491 | Gate |
| --- | ---: | ---: | --- |
| Interior tape center, median px | 1.75 | 1.50 | <2, both pass |
| Outer tape center, median px | 4.88 | 4.13 | <3, both miss |
| Tape width, median absolute error px | 1.50 | 0.50 | <2, both pass |
| Largest absolute median RGB channel error on tape / table | 8.5 / 2.5 | 6 / 2 | ≤10, both pass |
| Front reset silhouette area ratio, red / green | 0.94 / 1.04 | 0.94 / 1.04 | 0.9–1.1 on eligible contours |
| Largest absolute median RGB channel error on red / green paint | 25 / 21 | 26 / 17 | ≤10, both miss |
| Left wrist at pickup, median green center error in archive A / B, px | 69.8 / 47.6 | 69.7 / 47.0 | 10% reduction from 69.0 / 46.0, both miss |

Only 30 outer-rail samples per station had two measurable edges. The paired tables contain all 600 attempted scanlines per station. The stationary cube check screens for size, border clearance and contour solidity. Usable pairs were 49 red and 33 green on 8490, and 47 red and 33 green on 8491. The contact sheets show each crop next to its render. [8490 swatches](../../runs/walkthroughs/station_8490/cube-materials.jpg) · [8491 swatches](../../runs/walkthroughs/station_8491/cube-materials.jpg)

The reserved reset jaw-edge median is 11 px on both stations. A bounded image-plane trial fitted focal scale, principal point, roll and radial correction to paired green detections on the fitting episodes. It improved the session A median by about 3 px and worsened session B. The archive optical fits remain active. Wrist edge strength across streams also misses the ±20% gate. A paired detection measures the visible patch centroid; a partially hidden cube can move that centroid without moving its center in space.

## Manipulation and regression evidence

Both stations matched the parent’s 50/50 Lift, 85/100 Stack and 78/100 Sort outcomes. All 250 recorded trajectories were replayed on each station using 240 Hz physics, original 30 Hz motion, frozen starting poses and the parent scorer. Each audit compares 5,550 synchronized images and 350 contact histories. The full translation grid adds 1,300 Sort trajectories per station, including the nominal starts. Each station reproduced the parent grid with 75, 73 and 70 trajectories passing every direction at 0.5, 1 and 2 mm. Across nominal and every perturbation, 67/100 trajectories passed. See the [scorecard](../../experiments/records/walkthrough-scorecard.json) for camera metrics, disagreement counts, approximate timing evidence and unresolved gates.

| Diagnostic replay | Station 8490 | Station 8491 |
| --- | --- | --- |
| Sort 23, frozen start | [Paired video](../../runs/walkthroughs/station_8490/sort-23.mp4) | [Paired video](../../runs/walkthroughs/station_8491/sort-23.mp4) |
| Sort 28, frozen start | [Paired video](../../runs/walkthroughs/station_8490/sort-28.mp4) | [Paired video](../../runs/walkthroughs/station_8491/sort-28.mp4) |
| Stack 13 | [Paired video](../../runs/walkthroughs/station_8490/stack-13.mp4) | [Paired video](../../runs/walkthroughs/station_8491/stack-13.mp4) |
| Lift 0 | [Paired video](../../runs/walkthroughs/station_8490/lift-0.mp4) | [Paired video](../../runs/walkthroughs/station_8491/lift-0.mp4) |

[8490 per-episode verdicts](../../runs/walkthroughs/station_8490/paired-verdicts.csv) · [8491 per-episode verdicts](../../runs/walkthroughs/station_8491/paired-verdicts.csv)

The original Sort 23 stays a miss. In real video, green travels with the left arm by frame 244 and begins separating between frames 276 and 280. Sort 28 retains the carry and begins separating between 403 and 407. The silhouette-derived alternative initial placement recovers 23. Its roughly 0.8 mm change in the starting center is large enough to alter contact. That option is available through `--refit-green` and is excluded from the frozen-start verdicts. The archive-wide jaw plateau remains a timing proxy. [Recorded events](../../configs/reconstruction/visible_events.csv) · [Refitted-start Sort 23](../../runs/walkthroughs/station_8491/sort-23-refit.mp4) · [Placement study](ta-placement.md)

Three left-drive settings were compared on 20 prescribed fitting episodes and 20 reserved Sort episodes, shared across the two profiles. On the reserved subset, median loaded joint RMS fell from 1.37° to 0.84° or 0.61°. Median visible-transfer ground-projection error fell from 22.12 mm to 20.16 mm or 20.62 mm. The target is a 20% reduction. The measured quantity is image-ray separation projected onto the table; real cube height during occluded carry has no independent ground truth. Matching the green cube's physical collider to the catalogue's 0.45 mm visual bevel gave 21.92 mm median and a slightly worse P90. All four settings achieved 14/20 task outcomes, missed the frozen-start Sort 23 pickup and carried green in Sort 28. The production profiles therefore inherit the parent contact model. [Drive measurements](../../runs/walkthroughs/drive-validation.csv) · [Bevel measurements](../../runs/walkthroughs/bevel-validation.csv)

## Reproduction

The bundled simulator assets run without the video reconstruction toolchain. Rebuilding the dense meshes on this host requires COLMAP 4.2, Apple's USD command-line tools, a Metal-capable Mac with Object Capture and the original movie files in Downloads. The manifest checks each input checksum. From the repository root, repeat the following for each station.

```sh
station=station_8490
out="runs/walkthroughs/$station"
uv run --locked python -m scripts.reconstruct_station "$station"
uv run --locked python -m scripts.validate_station_scan "$station"
swift scripts/mesh_walkthrough.swift "$out/fit" "$out/dense.usdz"
uv run --locked python -m scripts.register_station_mesh "$station" "$out/dense.usdz"
uv run --locked python -m scripts.bake_station_table "$station"
uv run --locked python -m scripts.bake_station_cubes "$station"
uv run --locked python -m scripts.fit_walkthrough_pose "$station"
uv run --locked python -m scripts.scan_coverage "$station"
uv run --locked --extra lerobot-data python -m scripts.verify_walkthrough_replays "$station"
uv run --locked --extra lerobot-data python -m scripts.ta_robustness --setup "$station" --out runs/walkthroughs/grid
uv run --locked --extra lerobot-data python -m scripts.measure_station_materials "$station"
uv run --locked --extra lerobot-data python -m scripts.measure_station_cubes "$station"
uv run --locked --extra lerobot-data --extra raytrace python -m scripts.render_station_evidence "$station" --relight
```

For a new material fit, bake the neutral table with `--neutral`, run the material measurements with `--fit`, then pass the resulting `tape-fit.csv` to `bake_station_table --fit-reflectance` before validating. Generate `ta_contact` baseline metrics with the standard camera verifier. Pass that CSV to `python -m scripts.report_walkthroughs --baseline <csv>` after both station audits. The command writes the machine-readable scorecard under `runs/walkthroughs`. The repository includes the measured scorecard from this implementation.
