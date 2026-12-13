"""Load the simulation demonstrations from an exported LeRobot v3 collection."""
import json
from pathlib import Path

import numpy as np

from so101.actuator.targets import JOINTS
from so101.policy.observation import VIEWS
from .demonstrations import Demonstration, eligible, remove_replaced


def load_sim_demos(root, task, targets, excluded=()):
    import duckdb

    root = Path(root)
    info = json.loads((root / "meta/info.json").read_text())
    provenance = json.loads((root / "provenance.json").read_text())
    if (info["codebase_version"] != "v3.0" or info["fps"] != 30 or provenance["domain"] != "sim"
            or provenance["task"] != task or info["features"]["action"]["names"] !=
            [joint + ".pos" for joint in JOINTS]):
        raise ValueError("Expected the matching single-arm simulation LeRobot v3 export at 30 Hz")
    annotations = {row["episode_index"]: row for row in provenance["episodes"]}
    demos = []
    with duckdb.connect() as connection:
        episodes = connection.execute(
            "SELECT * FROM read_parquet(?) ORDER BY episode_index", [str(root / "meta/episodes/*/*.parquet")]
        )
        columns = [field[0] for field in episodes.description]
        episodes = [dict(zip(columns, row, strict=True)) for row in episodes.fetchall()]
        data_files = {}
        for row in episodes:
            i = row["episode_index"]
            annotation = annotations[i]
            meta, name = annotation["recording"], annotation["original_episode"]
            prepared = meta["source"] == "bc_replay"
            if (name in excluded and not prepared) or not eligible(meta, task):
                continue
            if prepared:
                if (meta["format_version"] != 2 or len(meta["phases"]) != meta["steps"]
                        or meta["config"]["control_hz"] != 30):
                    raise ValueError(f"{name}: inconsistent BC replay provenance")
                meta["prepared"] = True
                if name in excluded:
                    meta["excluded_reason"] = "manual"
            folder = root / name
            data_file = root / info["data_path"].format(chunk_index=row["data/chunk_index"],
                                                       file_index=row["data/file_index"])
            if data_file not in data_files:
                data_files[data_file] = connection.execute(
                    'SELECT "index", episode_index, frame_index, "observation.state", action '
                    'FROM read_parquet(?) ORDER BY "index"', [str(data_file)]
                ).fetchall()
            shard = data_files[data_file]
            offset = shard[0][0]
            begin, end = row["dataset_from_index"], row["dataset_to_index"]
            entries = shard[begin - offset:end - offset]
            if (len(entries) != row["length"] or len(entries) != meta["steps"]
                    or any(entry[:3] != (begin + t, i, t) for t, entry in enumerate(entries))):
                raise ValueError(f"{folder}: state/action rows do not match the episode metadata")
            states = np.asarray([entry[3] for entry in entries], dtype=np.float32)
            actions = np.asarray([entry[4] for entry in entries], dtype=np.float32)
            if states.shape != (len(entries), len(JOINTS)) or not np.isfinite(states).all():
                raise ValueError(f"{folder}: invalid joint states")
            for action in actions:
                targets.label(action)
            videos = {}
            for role in VIEWS:
                video_key = f"observation.images.{role}"
                prefix = f"videos/{video_key}"
                start = round(row[f"{prefix}/from_timestamp"] * info["fps"])
                end = round(row[f"{prefix}/to_timestamp"] * info["fps"])
                if start < 0 or end - start != len(entries):
                    raise ValueError(f"{folder}: video offset does not match the episode length")
                path = root / info["video_path"].format(
                    video_key=video_key, chunk_index=row[f"{prefix}/chunk_index"],
                    file_index=row[f"{prefix}/file_index"],
                )
                videos[role] = (path, start)
            diagnostics = annotation.get("diagnostics")
            demos.append(Demonstration(folder, meta, states, actions, annotation["metadata_and_rows_sha256"], videos,
                                       diagnostics=root / diagnostics if diagnostics else None))
    # Keep unsuccessful parents in the original seed split without publishing fake
    # zero-length episodes in the LeRobot tables.
    for row in provenance.get("excluded", []):
        empty = np.empty((0, len(JOINTS)), dtype=np.float32)
        name = row["original_episode"]
        meta = dict(row["recording"], prepared=True, excluded_reason="replay_failed",
                    outcome="excluded", criterion=None, original_steps=row["recording"]["steps"],
                    source_digest=row["metadata_and_rows_sha256"])
        demos.append(Demonstration(root / name, meta, empty, empty, meta["source_digest"]))
    return remove_replaced(demos)
