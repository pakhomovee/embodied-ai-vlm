# Scene appearance

Select the Hydra config group `appearance` in Gallery or Lift. The default `low_fidelity` uses the existing Track 1 scene. The `photorealistic` profile overlays estimated tabletop and tape colors, raster lighting, and the natural-wood finishes for the A/0 cube, H/7 cube and arch. Both profiles use the catalogue face masks. The examples below rasterize the photorealistic materials; add `--raytraced` to the gallery command for the Mitsuba path tracer and its area-light rig. See [render modes and files](gallery.md#render-modes-and-files).

```sh
uv run --locked python scripts/gallery.py --view appearance=photorealistic
uv run --locked python scripts/render_lift.py appearance=photorealistic seed=3 output=runs/lift/photo-seed-3
```

[Appearance presets](../../configs/appearance/) · [Material parameter definitions](station.md) · [Light parameter definitions](physics.md)

Inspect all four area-light arrangements on the same frozen scene in the [interactive reconstruction viewer](interactive-review.md).

## Real-image evidence

| Source | What it establishes |
|---|---|
| [Real-world handout, Figures 1–3](../../guidance/track1_details/track1_realworld_details.pdf) | The follower shells and wrist brackets are pale, the boards and cabling are dark, and a black boom hangs above the table. The blocks have painted faces, with letters and numerals or operators on opposite faces. The black leader arms serve the teleoperator. |
| [Paired Lift recordings](../../guidance/track1_robot_console/data/eai/lift/videos/) | One 191-frame sequence per camera at 640 × 480 and 30 fps. At 0 and 2 s the front view shows a fixed rectangular shadow, bright tabletop patches and slight reflections along dark tape. At 4 and 6 s the moving gripper occludes the cube. At close range the wrist view shows pale fingertips, a large white 1 on the red cube, soft edges, and shadows across the table. |
| [Five checkerboard photos](../../guidance/track1_details/track1_reference_scripts/calibration/images/) | Native front-image examples with the board at different orientations, colored blocks, and tape visible toward the image edges. Useful for testing projection and edge curvature. |
| [Course example images](../../guidance/track1_details/track1_reference_scripts/examples/) | Separate native, rectified/cropped and synthetic images illustrate the effects of projection. Compare raw video against simulated output after applying the supplied distortion once. [Course distortion code](../../guidance/track1_details/track1_reference_scripts/scripts/distort.py) |

The handout describes 250 trajectories across Lift, Stack and Sort. This checkout supplies the paired Lift videos without synchronized joint or action tables. A frame index gives a paired visual reference. A matched wrist pose must be estimated or recovered from additional data.

## Image-derived assets

The red cube uses the white **1** on the second block of the top row in Figure 3’s reverse-face panel. The source is the native 2012 × 646 catalogue image embedded on page 2 of the [real-world handout](../../guidance/track1_details/track1_realworld_details.pdf). Its approximately 95 × 80 pixel red face was rectified to a square. The green and blue channels separate white ink from red paint. The [512 × 512 coverage mask](../../assets/blocks/red_cube/numeral-mask.png) preserves the catalogue proportions and margins, with an antialiased edge. This mask occupies the reverse-symbol half of the [B/1 texture](../../assets/blocks/collection/B.png). The opposite face carries B. Both appearance profiles share the [printed collection](objects.md#printed-collection). The earlier video-derived mask inherited motion blur and specular highlights from the wrist footage.

For further reconstruction, register the fixed front camera to the measured table, track the moving wrist using static landmarks, and mask the moving gripper, cube and shadows when estimating the background. Accumulate surface samples only where the estimated camera pose, visibility and viewing angle support them. Fit geometry and UV textures separately for rigid objects and use the URDF joint frames for moving links. Keep a coverage map identifying observed, inferred and unobserved surface regions. Use new views or existing CAD as priors for missing coverage. Evaluate a reconstructed asset on withheld views and under changed light before admitting it to the training scene.

## Plan for ray-traced training scenes

**Objective.** A policy should lift the same cube when a shadow moves across it, when the main light comes from the opposite side, or when warm and cool sources illuminate different faces. Course imagery anchors the camera, asset appearance and plausible scene brightness. Exact shadow position is free to vary. The outcome we will measure is successful manipulation across lighting conditions.

The [first reference capture](reconstruction.md) implements camera registration, ray-traced front and wrist capture, and four fixed light rigs. Randomized episode sampling, successful trajectory collection and policy evaluation remain planned.

### 1. Establish a repeatable reference scene

- Freeze several Lift states covering an empty grasp approach, contact, and a raised cube. Save both arm poses, cube pose, and camera transforms so every lighting experiment can replay the same states. Start with seed 3 for the reset. A full reference grasp requires a scripted or recorded successful trajectory.
- Use Figure 2 and native front calibration to place the camera. Overlay tape intersections on raw front frames at the center and periphery. Apply course distortion once after rendering. Use the checkerboards to check projected line curvature. For the wrist, estimate a pose from the visible fingers and cube and record its uncertainty.
- Use Figure 1 for the boom, board, jaw and cable silhouettes. Use Figure 3 and the close wrist frames for cube markings, edge bevels and paint. Give tabletop, tape, painted wood, printed arm shells and dark hardware separate visual materials. Preserve measured dimensions and existing collision shapes.
- Inspect tabletop highlight width, tape sheen, cube color, numeral legibility and fingertip coverage across several frames. Fit exposure and white balance separately for each camera under a neutral reference rig. Material roughness, emitter power and exposure can explain similar pixel changes. Fix exposure while tuning materials, then verify the result under a second rig.

**Deliverable:** a paired real/rendered reference sheet with frame IDs, pose assumptions, tape landmark errors in pixels and a list of remaining differences. A held-out segment of the same recording is a visual regression check. Independent real episodes are needed for generalization evidence.

### 2. Verify ray-traced capture on the target machine

- The high-fidelity presets now use the shared Mitsuba renderer group. The M4 has rendered the full gallery with both Metal and LLVM. Validate CUDA on the NVIDIA capture machine and measure synchronized front/wrist throughput there. [Backend selection and verification](gallery.md#which-device-renders-the-images)
- Capture the same front and wrist poses using rasterization, low-sample ray tracing and a high-sample ray-traced reference. Start the pilot at 4 and 32 samples per pixel and compare denoising on and off where supported. Test a diffuse surface beside a glossy one and a finite-area light over the gripper. Confirm the selected shader path and inspect shadow softness, reflected light and the visibility of the cube marking. [SAPIEN rendering example](https://github.com/haosulab/SAPIEN-tutorial/blob/master/rendering/2_ray_tracing_renderer.ipynb)
- Measure capture time per synchronized image pair and inspect a moving sequence for noise or denoiser flicker. Select the least expensive settings that preserve tape edges, fingertips and glyphs against the higher-sample reference. Save the effective renderer, device, sampling and denoising settings with the run. Fail a high-fidelity capture explicitly if ray tracing cannot initialize.

**Deliverable:** a reproducible ray-traced image pair, a quality comparison and a throughput estimate before sizing a dataset.

### 3. Build a physically plausible distribution of lights

Use the following as **proposed pilot families**. Their ranges and sampling weights are experiment settings, not measured properties of the course room.

| Lighting family | Sampled arrangement | What it exercises |
|---|---|---|
| Diffuse overhead | One broad source above the active table; vary lateral offset, height and emitting area | Ordinary indoor light and soft contact shadows |
| Side lighting | A dominant source to the left or right, with weaker overhead fill | Shadows crossing the cube, tape and fingers from either side |
| Mixed color | A warm side source and a cooler overhead or opposing source; sample their power ratio | Different apparent colors on the two faces of one cube |
| Backlight | A source beyond the far edge and a weaker source on the follower side | Gripper silhouette, tape reflections and bright tabletop patches |

Sample positions in table coordinates relative to the workspace center. Aim each light at a sampled point on the work surface. Vary emitting area, height and incident angle to change shadow softness and direction. Draw a total scene intensity first and distribute it across active lights so adding a source does not automatically brighten the whole scene. Start with one to three sources and predominantly neutral-to-warm/cool whites. Use stronger tints as a separately reported stress case. Keep emitters outside camera housings and arm travel.

Sample one rig **per episode** and share it between the front and wrist cameras. This gives shadows consistent world positions as the wrist moves. Use separate random seeds for task reset, lights and sensor effects. Choose light parameters independently of cube location, task label and desired action. Inspect both views for clipping, crushed dark regions and target visibility in representative poses. Use pilot images to set quality limits and document excluded scenes.

**Deliverable:** a contact sheet with the same grasp under each family, plus tests that the same seeds reproduce the rig and changing only the lighting seed preserves physics and camera poses.

### 4. Wire it into Hydra and collect demonstrations

Keep the existing `appearance=low_fidelity|photorealistic` selector for asset appearance. Proposed groups are `renderer=raster|ray_traced` and `lighting=reference|randomized|held_out`. Gallery and ordinary Lift support the appearance selector. The offline reconstruction command also composes a renderer group and named fixed rigs. Document each implemented key, its units and coordinate frame on the owning wiki page.

- Store light family weights, source count, position bounds, emitter dimensions, color and power distributions in lighting YAML. Save the resolved configuration **and actual sampled emitters** alongside each episode, with seeds, asset version, camera calibration, renderer settings and state trajectory.
- Re-render successful state/action trajectories under multiple independently sampled rigs. Capture both RGB streams at each stored state and retain timestamps, proprioception, prompt and action alignment. Split by underlying trajectory **before** making lighting variants so a held-out grasp cannot appear in training under another color.
- Start with a small balanced pilot and review approach, contact and lift from both cameras. Scale collection only after the replay and RGB/action synchronization checks pass. Use the measured pair throughput and number of trajectory frames to budget GPU time.

### 5. Evaluate whether the policy learned lighting robustness

Train matched baselines on low fidelity, ray-traced reference lighting, and ray-traced randomized lighting. Hold policy architecture, training updates, task distribution and example count fixed. Evaluate closed loop from identical reset seeds across policies. Replay is suitable for collecting paired examples; closed-loop evaluation lets each policy’s mistakes affect subsequent observations.

Report Lift success as successes/trials with uncertainty, broken down by lighting family and by the worst-performing family. Keep a reference-light score to catch regressions. Reserve entire combinations before training, such as a cool far-side key with a warm near-side fill and unusually low overhead intensity. Fresh seeds from a familiar family and unseen combinations answer different questions; report both. Set the acceptable reference-score loss and desired held-out improvement before comparing policies, using pilot variance to size the evaluation.

The bundled videos support visual comparison. Demonstrating real-world robustness requires independent real rollouts under several lighting conditions. When hardware is available, repeat matched starts under ordinary room light, added side light and mixed warm/cool light, and report real success rates separately.
