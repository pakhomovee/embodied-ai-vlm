# Dataset releases

The handout describes 250 LeRobot trajectories (50 Lift, 100 Stack, 100 Sort). The local package contains the paired Lift videos linked in the [asset inventory](../simulation/README.md), without corresponding state or action tables. The [console simulation](../../guidance/track1_robot_console/scripts/console_simulation.py) loops the recording while updating virtual joint positions. It can exercise the policy interface, but the cubes in the video cannot respond to commands. Physics-based episodes are needed to measure manipulation success. The console's submission file is empty and the [reference policy](../../guidance/track1_details/track1_reference_scripts/scripts/dummy_eval.py) generates random targets.

The [download command](../../scripts/download_dataset.py) reads `dataset/manifests/<task>/<version>.json`. Its top-level `files` array contains entries with an S3 object `key`, relative local `path`, byte `size`, and lowercase hex `sha256`. Downloads use boto3's credential chain and default to Yandex Object Storage. Once a release manifest and bucket are available, run:

```sh
uv run --locked --extra data python scripts/download_dataset.py --task lift --version v1 --bucket BUCKET_NAME
```

The command verifies each file before publishing it under `dataset/real/<task>/<version>/` and reuses matching local files. Collected episodes go under `dataset/sim/`. The manifests are versioned in Git and both data directories are local to each checkout.

[Storage configuration](../../configs/download_dataset.yaml)

| Hydra key | Meaning |
|---|---|
| `root` | Dataset directory relative to the repository root, containing manifests and downloaded releases. |
| `endpoint` | S3-compatible service URL. The --endpoint option overrides it. |
| `region` | Region passed to the boto3 S3 client. |
| `tasks` | Task names accepted by the release downloader. |
| `bucket` | Source bucket. Set with --bucket or a Hydra override. Credentials come from boto3’s credential chain. |
