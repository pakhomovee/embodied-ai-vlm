# Track 1 random-scene benchmark

## Setup

On 2026-12-17, ran the default simulator profile with automatic grasp selection, standard cubes, and seeds 0–9 for each task and Sort mapping. Each trial runs in a fresh process with a 120-second timeout. The scorer checks the simulated physical outcome after settling. Runs used an Apple M1 Pro and MoltenVK; no real hardware was tested. The sample is small and the seeds are not a statistical guarantee of performance.

```sh
uv run --locked --project final python final/benchmark_track1.py
```

Results and individual error messages are in `final/track1_benchmark.csv`. Errors count as unsuccessful attempts. The script overwrites this file.

## Results

| Task | Successful | Errors |
| --- | ---: | ---: |
| Lift | 10/10 | 0 |
| Stack | 8/10 | 2 |
| Sort, red right | 0/10 | 10 |
| Sort, green right | 0/10 | 10 |

Stack failed on seeds 4 (placement stalled) and 9 (approach did not settle). For each Sort mapping, nine seeds failed to find a reachable grasp and placement path, and seed 3 failed to detect the assigned cube. No Vulkan resource errors occurred in this isolated-process rerun.

The Sort reference seed 75 previously passed both mappings, but this sample shows poor robustness to randomized scenes. Prioritize reach and placement planning, then detection.

## Placement investigation

The original Sort placement only turns the shoulder while preserving the pickup radius. When that radius misses the destination zone, it rejects the grasp even if a different radius is reachable. A Cartesian placement fallback was added in `final/tasks.py`. On seed 0 it found paths for both arms, but the right arm missed its pickup and the trial failed. This change has not been benchmarked across the seed set and is not a complete Sort fix. The previous benchmark CSV was overwritten by an interrupted rerun and contains only partial results; the table above records the earlier completed run.
