# CrafterDojo dataset viewer

Inspect CrafterPlay gameplay and the matching CrafterCaption annotations. The official CC0 sample contains five Survival and five Gatherer episodes with all 50 original files (about 187 MB). It is intended for inspection.

From the repository root, with [uv](https://docs.astral.sh/uv/) and FFmpeg installed:

```sh
(cd crafterdojo-dataset-viewer && uv run download.py)
(cd crafterdojo-dataset-viewer && uv run viewer.py)
```

Open [the viewer](http://127.0.0.1:8765). Use the episode slider and Play to watch gameplay continuously. Search captions or filter by rule, then select a caption to switch to clip playback. Play advances through the matching captions, and the frame buttons cross clip boundaries in either direction. Playback runs at eight frames per second for inspection.

The downloader preserves the Dataverse directory layout under `data/` and checks each file against the upstream SHA-256 manifest. Run it again to recover missing files. Keep the existing `crafterdojo/upstream` checkout beside this experiment for access to the manifest.

The full [Survival and Gatherer releases](https://github.com/frechele/CrafterDojo#datasets) are about 437 GB compressed and 815 GB extracted. To open downloaded shards, extract them into one directory and run `(cd crafterdojo-dataset-viewer && uv run viewer.py --data /path/to/episodes)`. The directory can contain the policy folders directly or under `raw/`.
