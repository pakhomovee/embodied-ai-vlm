# Cameras

[Full-frame top and wrist rendering results](sensor-render.md)

[Policy camera update](policy-cameras.md) · [Station geometry, measured camera views and remaining calibration work](station-audit.md) · [Interactive demo comparison](station-views.html)

For the [calibrated TA replay](ta-refined.md#cameras), `ta_refined` uses a continuous outer lens map, task-specific wrist calibration and depth-dependent focus. See [measurements and remaining discrepancies](camera-validation.md). Sort uses front pose A through episode 48 and B from episode 49 onward. The [viewer](interactive-review.md) selects the correct pose for a recording. The free camera is independent of the robot observations. The drawings below describe the original station geometry.

![Plan and elevation of the overhead optical center](figures/front-mount.svg)

![Image plane and boom side elevation](figures/rig.svg)

![Wrist housing elevation and optical section](figures/wrist.svg)

The [camera reference sheet](figures/camera-reference.jpg) pairs crops from Figure 1 of the [real-world handout](../../guidance/track1_details/track1_realworld_details.pdf) with synchronized frames at 2 seconds from the [Lift recordings](../../guidance/track1_robot_console/data/eai/lift/videos/) and the simulated front view. The hardware photos show two white follower arms, a small dark board on a light-colored wrist bracket, and a separate elongated black overhead housing on a jointed desk boom. The example videos show what the cameras see during a grasp. The two dark leader arms in the wide photo are used for teleoperation.

The gallery mounts the wrist sensors on the URDF camera links. The overhead optical center is 40.7 cm above the table. Its image orientation places the grippers along the top edge and the outer divider on the left, as in the recording. The simulated front view uses the supplied camera matrix and distortion coefficients to reproduce the bowed tape lines. Housing dimensions, lens shape, bracket details and boom proportions are estimates. The available photos establish the mount arrangement but do not identify the camera make or model. Finger pose, shadows, and tape alignment still differ between the recording and the simulation.

The course example uses a 50° vertical wrist field of view. The fitted walkthrough cameras span 22.29° to 23.83° vertically. The front-camera example renders at 117.12° horizontal and 73.63° vertical. The real front lens has substantial distortion. The handout gives its measured intrinsics and five distortion coefficients. Undistorting and cropping reduces the field of view. The reference scripts show how to distort a simulated image or undistort a real one. [Camera scripts](../../guidance/track1_details/track1_reference_scripts/scripts/)

[Native calibration](../../configs/setup/track1.yaml) · [Rig and projection settings](../../configs/camera_rig/course.yaml)

| Hydra key | Meaning |
|---|---|
| `setup.cameras.width_px` | Number of image columns for both RGB streams. Intrinsics must match this resolution. |
| `setup.cameras.height_px` | Number of image rows for both streams. |
| `setup.cameras.wrist_fovy_deg` | Full vertical field of view of the pinhole wrist camera, degrees. |
| `setup.cameras.front_from_near_m` | Near table edge to the optical center’s vertical projection, along +x. |
| `setup.cameras.front_from_left_m` | Left edge of the working area to the optical center’s projection, toward the divider. |
| `setup.cameras.front_height_m` | Tabletop to the optical center along +z. |
| `setup.cameras.front_orientation_wxyz` | Unit quaternion rotating the front optical frame into world coordinates, scalar first. The default points local +x down and local +z toward the followers. |
| `setup.cameras.fx_px` | Front native horizontal focal length in pixel units. |
| `setup.cameras.fy_px` | Front native vertical focal length in pixel units. |
| `setup.cameras.cx_px` | Native principal-point column measured from the left image edge. |
| `setup.cameras.cy_px` | Native principal-point row measured from the top image edge. |
| `setup.cameras.distortion` | Native OpenCV coefficients in order k1, k2, p1, p2, k3. The first, second and fifth are radial and the others tangential. Used to construct the front RGB sampling map. |


| Hydra key | Meaning |
|---|---|
| `setup.cameras.rig.near_m` | Near clipping plane along the viewing direction for front and wrist cameras. |
| `setup.cameras.rig.far_m` | Far clipping plane for both observation cameras. |
| `setup.cameras.rig.projection_alpha` | OpenCV optimal-new-camera-matrix free scaling parameter. The resulting focal lengths set the ideal render projection before remapping. |
| `setup.cameras.rig.wrist_link` | URDF link defining the wrist optical origin and axes. |
| `setup.cameras.rig.bracket_x_m` | Signed bracket center along the local wrist viewing axis, relative to the lens. |
| `setup.cameras.rig.bracket_half_m` | Bracket half-extents in wrist-local x, y, z. |
| `setup.cameras.rig.bracket_rgb` | Wrist bracket visual color. |
| `setup.cameras.rig.board_x_m` | Signed wrist circuit-board center along the local viewing axis. |
| `setup.cameras.rig.board_half_m` | Circuit-board half-extents in local x, y, z. |
| `setup.cameras.rig.board_rgb` | Wrist circuit-board visual color. |
| `setup.cameras.rig.wrist_lens_radius_m` | Outer radius of the visible wrist lens barrel. |
| `setup.cameras.rig.wrist_lens_half_length_m` | Half the barrel’s axial length. Its front face meets the wrist optical origin. |
| `setup.cameras.rig.wrist_lens_rgb` | Wrist barrel visual color. |
| `setup.cameras.rig.boom_rgb` | Shared RGB material for the foot, rails and overhead housing. |
| `setup.cameras.rig.foot_half_m` | Boom foot half-extents in world x, y, z. The foot rests on the table and the first pivot sits on top. |
| `setup.cameras.rig.elbow_xz_m` | World x and z of the middle boom pivot. All center pivots share the optical center’s y. |
| `setup.cameras.rig.tip_above_lens_m` | Vertical separation between the last boom pivot and the optical center. |
| `setup.cameras.rig.bar_offset_m` | Lateral distance from the boom centerline to each parallel rail center. |
| `setup.cameras.rig.bar_half_yz_m` | Local cross-section half-width and half-height for each boom rail. |
| `setup.cameras.rig.housing_above_lens_m` | Vertical distance from the overhead optical center to the housing center. |
| `setup.cameras.rig.housing_half_m` | Overhead housing half-extents in world x, y, z. |
| `setup.cameras.rig.front_lens_radius_m` | Radius of the overhead lens barrel in the horizontal plane. |
| `setup.cameras.rig.front_lens_half_length_m` | Half-height of the vertical overhead barrel with its bottom face at the optical datum. |
| `setup.cameras.rig.front_lens_rgb` | Overhead barrel RGB material. |
