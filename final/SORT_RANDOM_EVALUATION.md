# Sort random-scene evaluation

The sort task uses randomized cube positions and orientations. Select Simulator, Sort, Random, the desired right-zone color, and a random seed in the launcher. The seed is reusable; an empty field generates one. Run from the repository root:

```sh
uv run --locked --project final python final/app.py
```

The policy aims for the center of each destination zone. After both first attempts it checks the destination zones and retries each unconfirmed cube once from the middle zone. Placement waypoints get up to three attempts to settle; persistent stalls still stop execution.

On 2026-12-17, automated red-right seeds 0 and 1 timed out during SAPIEN Vulkan renderer initialization, before rollout; these are not task failures. A process sample showed macOS waiting in GLFW/AppKit window initialization. An interactive seed 2 run reported a placement waypoint stall before the waypoint retry was added. The revised policy has not yet been validated in a completed simulator rollout. A mocked check verified the retry order and destination centers.

## Simulator replay

Red-right seeds 2 and 75 (the default), using the default calibration and automatic grasp selection, reset successfully after pre-initializing macOS AppKit. Both runs stopped at physics tick 0 when SAPIEN's first front-camera capture raised `IndexError: unordered_map::at: key not found` in `camera.take_picture()`. The default and minimal camera shaders produced the same result.

A bare SAPIEN scene with one camera reproduced the exception, as did all three Sort cameras. LLDB traced the missing lookup to `svulkan2::renderer::Renderer::prepareFramebuffers`. This isolates the replay failure to camera framebuffer setup in this launch environment. The placement retries still need a completed rollout to determine whether they resolve the earlier waypoint stall.

Raw logs are in [the seed and shader replay](/private/tmp/sort_renderer_probe.log), [the camera isolation test](/private/tmp/sort_camera_probe.log), and [the native stack trace](/private/tmp/sort_camera_native.log).

## Interactive wrist confirmation failure

An interactive red-right run reached the policy. The front camera localized red near XY `(0.277, 0.243) m`, but all four side views and four overhead views were rejected on each attempt. Green obtained four wrist fits and reached the placement commands. The retry then stopped at `Wrist could not confirm red` before the simulator could report its score. The original log does not distinguish a failed image fit from a valid fit outside the tracking radius.

Wrist refinement now tries the existing prior-seeded silhouette fit when the unconstrained fit fails acquisition, with the same acceptance thresholds. The side-first scan also tries a closer overhead view if the wide scan yields too few fits. Sort logs its seed and reports the simulator score after an exhausted localization or planning retry. Mocked checks verified the fallback scan, fit gating, and failure reporting. The original interactive scene still needs an end-to-end replay.
