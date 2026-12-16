# Sort

Explore the calibrated two-arm scene with `uv run --locked python -m scripts.view_ta --task sort`. The [TA regression](../ta-refined.md#sort) passes 77/100 replays. [Viewer controls and episode playback](../interactive-review.md)

Use both followers to move the red and green 3 cm cubes out of the middle zone. The default destinations are **red to the right** and **green to the left**, viewed from the followers. This follows the final panel of Figure 6. The figure's legend gives the opposite assignment, and the course text refers to the designated areas without naming the colors. The simulator stores the chosen mapping in each reset manifest. To use the legend's convention, append both `destinations.red=left destinations.green=right` to the launch command. [Course handout, §2.3](../../../guidance/track1_details/track1_realworld_details.pdf)

## Operate with one leader

```sh
uv run --locked --extra leader python scripts/record_sort.py --input leader \
  --port /path/to/leader-port --calibration /path/to/calibration.json --seed 1
```

1. **Space** engages the selected follower. Carry one cube into its destination, release it and withdraw the jaws.
2. **Tab** switches to the other follower and pauses the simulation. Reposition the physical leader comfortably and press **Space**. The first reading sets a fresh reference while both simulated targets hold.
3. Move the second cube into its destination and release it. Both placements must be correct at the same time. You can switch back to adjust either cube.

The right follower starts selected. Use `--first-arm left` for the other order. The jaw view follows the selected follower. The other three views show the synchronized front, left-wrist and right-wrist policy images. An input read error pauses the trial. **N** skips the current trial and **Esc** saves and exits. For keyboard and mouse controls, run `uv run --locked python scripts/record_sort.py --seed 1`. Select a joint with **1–6** and use **A/D**, the arrows or a horizontal drag to jog it.

## Reset, actions and scoring

The course preset samples one red and one green catalogue cube with random stable faces, yaw and XY. Their full footprints start inside the clear middle rectangle, with at least 5 mm of separation. Both settle on the table before the first observation. For the default station, the three zones span x = 0.168–0.332 m. Their y ranges are 0.038–0.204 m (right), 0.222–0.378 m (middle), and 0.396–0.562 m (left). Positive x points away from the followers and positive y points left. `reset_profile=augmented` also randomizes the markings, paint and finish. [Station geometry](../station.md)

Each action has 12 values, the left follower's six targets followed by the right follower's six. Each half contains five angles in degrees and a gripper opening in percent. Both arms and cubes share one physics clock, including while only one follower is being commanded. The [Sort preset](../../../configs/sort_env.yaml) allows **1,350 actions at 30 Hz (45 seconds)**. Manual collection defaults to 1,800 actions. Pauses consume zero simulation steps.

The [scorer](../../../src/so101/simulator/sort_env.py) follows [Stanley’s placement rule](https://github.com/pakhomovee/embodied-ai-vlm/blob/888a77f74f8f17d6348ad1500aa9b56198a8dc0f/src/so101/simulator/sort_env.py#L68-L122). Both cubes must be released, supported by the tabletop and wholly inside the assigned clear rectangles. Linear speeds must remain at or below 0.01 m/s and angular speeds at or below 0.2 rad/s for 120 consecutive physics ticks (0.5 s). If either cube ceases to qualify, the timer resets. A fall ends the episode.

The simulator still reports whether each follower carried a different cube at least 10 mm horizontally from a grasp in the middle zone. This statistic is diagnostic. In episode 98, both placements pass even though the red pickup started outside the middle zone. Earlier experiments used a 360-action horizon and required both carry flags. Preserve those settings when interpreting historical numbers.

## Reference and replay

```sh
uv run --locked python scripts/record_sort.py --input reference
uv run --locked python scripts/record_sort.py --replay /path/to/saved/sort-episode
```

The fixed seed-37 reference moves one arm at a time through the standard action API. It selects the cube for each arm from the configured destinations and supports both arm orders. Recordings in `dataset/sim/sort/` contain the full applied targets, measured states, three RGB streams, both cube trajectories, per-arm carry history and the final observation. Manual recordings also include the active follower on every transition and the arm-selection, clutch and input-loss events. Replay checks both arms, both cubes and the terminal outcome. [Reference waypoints](../../../configs/sort_reference.yaml)
