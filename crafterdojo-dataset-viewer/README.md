# CrafterDojo dataset viewer

Inspect CrafterPlay gameplay and the matching CrafterCaption annotations. The official CC0 sample contains five Survival and five Gatherer episodes with all 50 original files (about 187 MB). It is intended for inspection.

From this directory, with [uv](https://docs.astral.sh/uv/) and FFmpeg installed:

```sh
uv run download.py
uv run viewer.py
```

Open [the viewer](http://127.0.0.1:8765). Choose an expert episode, search captions or filter by rule, and select a caption to load its frame range. Play the clip or step through it one frame at a time. The episode slider previews up to six frames starting at the chosen frame. Playback is slowed to eight frames per second for inspection.

The downloader preserves the Dataverse directory layout under `data/` and checks each file against the upstream SHA-256 manifest. Run it again to recover missing files. Keep the existing `crafterdojo/upstream` checkout beside this experiment for access to the manifest.

The full [Survival and Gatherer releases](https://github.com/frechele/CrafterDojo#datasets) are about 437 GB compressed and 815 GB extracted. To open downloaded shards, extract them into one directory and run `uv run viewer.py --data /path/to/episodes`. The directory can contain the policy folders directly or under `raw/`.
