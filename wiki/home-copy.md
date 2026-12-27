# Home copy station

For offline work, [launch the Home Copy simulator](home-copy-simulator.md). The instructions below are for reproducing the physical scene.

Start [Home Copy Setup.command](../Home%20Copy%20Setup.command) on the Mac. To rehearse without devices, run `.venv/bin/python -m scripts.home_copy_setup --demo` and press **A**, **Return**, **2**. The guide opens only the regular iPhone video stream in live mode. It never connects to motors or uploads images. Keep the arm powered off during setup.

![Synthetic preview from the chair, with supply footprints in green](simulation/figures/home-copy.png)

## Rebuild from an empty table

1. **Start with a bare table.** Keep the chair edge on the left of the raw landscape feed, as in the original shelf mount. The guide rotates the preview so the chair is at the bottom. Keep the phone level, about 600 mm above the table. Clear the laptop and expose both long edges. Turn the phone as indicated, looking from above. Confirm both cyan lines follow the actual edges.
2. Measure the table front to back. If it differs from 600 mm, type the actual depth in mm and press Return. The guide estimates scale from this depth and assumes a level camera. Slide the phone sideways to put the cyan base outline at the intended clamp position. Keep at least 22 cm clear on each side. Press **Space** to hold targets steady. Press **R** if the phone moves.
3. Fit five 20 × 20 mm matte black squares into the numbered orange targets. Arrows indicate small corrections. Green means close to the estimated target. Check with a ruler, especially if the lens distorts straight lines. Measure centers from the chair edge and the centerline through the base outline.

| Click | Depth from chair edge | From centerline |
|---|---:|---:|
| 1 near left | 90 | 200 left |
| 2 far left | 410 | 200 left |
| 3 far right | 410 | 200 right |
| 4 near right | 90 | 200 right |
| 5 middle left | 250 | 200 left |

Start at 1×. The label is metadata only. Disable mirroring and reframing. Use `--list` and `--device` for alternative device names.

4. Review switches back to the full raw sideways view. **A** freezes the proposed fit. Verify numbers against the table above. **F** instead freezes for manual clicks in that order. Right click undoes. **R** restarts after moving the camera. **Return** resumes live with the plane locked. Fit checks use a 24 px border, up to 10% opposite-side length difference and a 4 mm independent midpoint tolerance. Under 28 px per cube is a detail warning. These are starting heuristics. The fifth mark only tests one location. Confirm distances on the table with a ruler.
5. Press **1** and lay two 130 × 20 mm strips across the table inside the orange outlines, centered on the centerline at depths 270 and 405 mm. Press **2** for cube footprints. **3** hides the overlays. If marks disappear or move over 6 px, saving pauses. Remove hands and shadows, improve contrast or refit. Even manually selected marks must remain detectable for drift checks.
6. Press **S** to save an unannotated frame and `layout.json` in a new local `runs/home-copy/<timestamp>/` folder. **Q** closes the feed. Refit after any change of camera, lens, crop or stream. This is a table-plane mapping. Elevated cube tops shift in the image. Never use it to recover stack height or as a robot calibration.

## Pilot and filming

The copy center is at depth 235 mm. The model is at 370 mm, facing the chair. Both sit 35 mm in front of their tape centers. The eight supply centers are at depths 185 and 255 mm, 95 and 155 mm to either side. Use the ruler for positions under actual cubes. These are proposed fixtures. Check wrist visibility, gripper clearance, cable routing and reach in simulation before powered trials. Inspect the reference **before** building so the copy cannot obscure it. Try a software mask over the overhead reference first. Check that the entire elevated model is hidden, including its sides. A physical hood needs its own clearance test.

Close the curtains and switch on the intended lights. Save empty, taped, four-color and staged views under the same lighting. Include a ruler and an optional checkerboard flat on the work surface in separate frames. Measure lens height and offsets, table dimensions, cube edge, and tape centers. Keep one clean frame without the ruler. Save a stationary, unmirrored wrist view of a known pole separately. Keep the installed top camera fixed while filming with a second device if available. Otherwise film close-ups before mounting the phone.

For the home texture, record a slow orbit from several elevations with pauses on the base, each link, both jaw faces, pads, wrist bracket, camera and cables. Include the clamp, shelf, light direction and a wide view connecting them. Keep focus and exposure stable and include a neutral white or gray reference. Preserve original files. The guide saves stills only. Full lens calibration needs multiple tilted board views for the same feed. Keep the [old home profile](../configs/mt01_home_front.json) separate.

## Wrist observation and copy contract

Use a known chair-left marker to orient the wrist image. Ask the vision model to return only JSON with adjacent columns ordered from chair-left to chair-right, each listed bottom to top. Require `uncertain: true` for ambiguity or occlusion. No gaps, overhangs or motor commands. For example, with illustrative color names:

```sh
echo '{"columns":[["red","blue","green","yellow"]],"uncertain":false}' |
  .venv/bin/python -m scripts.home_copy_plan red blue green yellow
```

The [validator](../scripts/home_copy_plan.py) emits zero-based symbolic placements by level, left to right. Center the row on the copy site at 29 mm pitch. Match the palette arguments to the real colors. With a physical model, use at most two of each color and stage the matching loose cubes. With a photo and all cubes free, `--photo` allows four per color. The eight supply spots would need replenishment for a 16-cube run. The validator assumes the inventory is present. A controller still has to verify actual supply, plan grasps, check stability after release and stop on discrepancies.

Score exact sequence matches and abstentions on varied four-cube poles, including repeats and reversed pairs. Test the same images several times. Separately test physical stacking from known plans, starting with two cubes. Advance to four, five and six (116, 145 and 174 mm tall), then asymmetric adjacent columns. Record exact final matches and the first failed level separately from recognition errors.
