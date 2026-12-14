"""Project real Lift and Stack target labels through the simulation BC adapter."""
import argparse
import json
from pathlib import Path
import shutil
from tempfile import TemporaryDirectory

import duckdb
import numpy as np
from omegaconf import OmegaConf

from so101.actuator.targets import JOINTS, JointTargets
from so101.config import compose_run
from so101.data.lerobot_download import collection_files
from so101.data.lerobot_export import file_sha256, json_file, measure, video_info, write_parquet


SOURCE_SHA256 = "d6a8b8ce89c97048f128c0ad9619fd4f1640941bcde6135b98fdf199c6894951"
TASKS = ("lift", "stack")
TOLERANCE = 1e-4  # Degrees or gripper percentage points, for reporting changes only.
AUDIT_TYPES = {
    "index": "BIGINT", "episode_index": "BIGINT", "frame_index": "BIGINT",
    "recorded_action": "FLOAT[]", "label_rejected": "BOOLEAN", "slew_limited": "BOOLEAN",
    "modified": "BOOLEAN", "history_modified": "BOOLEAN",
}


def project_episode(states, actions, targets, history):
    """Keep the original time axis. Only the initial measured state seeds the adapter."""
    states, actions = (np.asarray(x, dtype=np.float32) for x in (states, actions))
    if (actions.shape != states.shape or actions.ndim != 2 or actions.shape[1] != len(JOINTS)
            or not len(actions) or not np.isfinite(states).all() or not np.isfinite(actions).all()):
        raise ValueError("Expected paired, finite, nonempty six-channel states and actions")
    previous = states[0]
    fixed = np.empty_like(actions)
    audit = []
    for i, raw in enumerate(actions):
        try:
            targets.label(raw)
            rejected = False
        except ValueError:
            rejected = True
        bounded = np.clip(raw, targets.lower, targets.upper)
        slew = np.any(np.abs(bounded - previous) > targets.slew + TOLERANCE)
        fixed[i] = targets.demonstration(raw, previous)
        if (np.any(np.abs(fixed[i] - previous) > targets.slew + TOLERANCE)
                or not np.array_equal(targets.command(targets.label(fixed[i]), previous), fixed[i])):
            raise ValueError(f"Unrepresentable command at frame {i}")
        audit.append(dict(recorded_action=raw.tolist(), label_rejected=rejected, slew_limited=bool(slew),
                          modified=bool(np.any(np.abs(fixed[i] - raw) > TOLERANCE)),
                          history_modified=any(r["modified"] for r in audit[max(0, i - history):])))
        previous = fixed[i]
    return fixed, audit


def read_table(db, path):
    table = db.read_parquet(str(path))
    columns = dict(zip(table.columns, map(str, table.types), strict=True))
    return columns, [dict(zip(columns, row, strict=True)) for row in table.fetchall()]


def save_table(db, path, rows, columns, metadata=None):
    write_parquet(db, path, rows, columns, metadata)
    if read_table(db, path) != (columns, rows):
        raise ValueError(f"Parquet round trip changed fields in {path}")


def counts(audit):
    return dict(frames=len(audit), rejected_before=sum(x["label_rejected"] for x in audit),
                slew_limited=sum(x["slew_limited"] for x in audit),
                modified=sum(x["modified"] for x in audit),
                unchanged_with_history=sum(not (x["modified"] or x["history_modified"]) for x in audit))


def build_task(db, root, task, settings):
    targets = JointTargets(**settings.targets)
    history = settings.chunk.history_stride
    info = json.loads((root / "meta/info.json").read_text())
    names = [name + ".pos" for name in JOINTS]
    if (info["codebase_version"] != "v3.0" or info["fps"] != 30 or
            any(info["features"][key]["names"] != names for key in ("action", "observation.state"))):
        raise ValueError(f"Unexpected real {task} schema")

    # The pinned course release stores whole episodes in corresponding data and metadata shards.
    audit, records, projected = [], [], []
    for path in sorted((root / "meta/episodes").glob("*/*.parquet")):
        meta_columns, episodes = read_table(db, path)
        data_path = root / "data" / path.parent.name / path.name
        columns, rows = read_table(db, data_path)
        hf, = db.execute("SELECT value FROM parquet_kv_metadata(?) WHERE key='huggingface'",
                         [str(data_path)]).fetchone()
        # Preserve feature types without reusing the source dataset fingerprint.
        metadata = {"huggingface": json.dumps({"info": json.loads(hf)["info"]})}
        start = 0
        for ep in episodes:
            index, n = ep["episode_index"], ep["length"]
            part = rows[start:start + n]
            expected_path = info["data_path"].format(chunk_index=ep["data/chunk_index"],
                                                     file_index=ep["data/file_index"])
            if (data_path != root / expected_path or index != len(records) or len(part) != n
                    or (ep["dataset_from_index"], ep["dataset_to_index"]) != (len(audit), len(audit) + n)
                    or any((r["index"], r["episode_index"], r["frame_index"]) != (len(audit) + i, index, i)
                           for i, r in enumerate(part))):
                raise ValueError(f"Misaligned rows in {path} episode {index}")
            original = np.array([r["action"] for r in part], dtype=np.float32)
            fixed, flags = project_episode([r["observation.state"] for r in part], original, targets, history)
            for r, action, flag in zip(part, fixed, flags, strict=True):
                audit.append(dict(flag, **{k: r[k] for k in ("index", "episode_index", "frame_index")}))
                r["action"] = action.tolist()
            error = np.abs(fixed - original)
            records.append(dict(episode_index=index, **counts(flags), max_abs_change=error.max(0).tolist()))
            projected.append(fixed)
            for key, value in measure(fixed.astype(float)).items():
                ep[f"stats/action/{key}"] = value
            start += n
        if start != len(rows):
            raise ValueError(f"Unaccounted frames in {data_path}")
        save_table(db, data_path, rows, columns, metadata)
        save_table(db, path, episodes, meta_columns)

    if len(records) != info["total_episodes"] or len(audit) != info["total_frames"]:
        raise ValueError(f"Episode or frame count mismatch in {root}")
    for view in ("front", "wrist"):
        videos = (root / "videos" / f"observation.images.{view}").glob("*/*.mp4")
        if sum(int(video_info(v)["nb_frames"]) for v in videos) != len(audit):
            raise ValueError(f"Video length mismatch in {task}/{view}")
    stats_path = root / "meta/stats.json"
    stats = json.loads(stats_path.read_text())
    stats["action"] = measure(np.concatenate(projected).astype(float))
    json_file(stats_path, stats)
    save_table(db, root / "repairs.parquet", audit, AUDIT_TYPES)
    summary = dict(domain="real", task=task, path=f"real/{task}", episodes=len(records), **counts(audit))
    json_file(root / "provenance.json", dict(
        domain="real", task=task, source=f"lerobot-v3/real/{task}", source_checksums_sha256=SOURCE_SHA256,
        action="projected_target", observation="recorded", physics_replayed=False,
        adapter="JointTargets.demonstration", targets=OmegaConf.to_container(settings.targets),
        change_tolerance=TOLERANCE, history_steps=history, audit="repairs.parquet", episodes=records))
    return summary


def build_release(source, output):
    source, output = source.resolve(), output.resolve()
    if source == output or source in output.parents or output in source.parents:
        raise ValueError("Choose a destination outside the source release")
    if output.exists():
        raise FileExistsError(f"Release already exists: {output}")
    files = collection_files((source / "SHA256SUMS").read_bytes(), "lerobot-v3",
                             [("real", task) for task in TASKS], SOURCE_SHA256)
    settings = compose_run("training")
    output.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=output.parent, prefix=f".{output.name}.partial-") as temp:
        stage = Path(temp) / "release"
        for entry in files:
            target = stage / entry["path"]
            target.parent.mkdir(parents=True, exist_ok=True)
            shutil.copyfile(source / entry["path"], target)
            if file_sha256(target) != entry["sha256"]:
                raise ValueError(f"Source checksum mismatch for {entry['path']}")
        with duckdb.connect() as db:
            datasets = [build_task(db, stage / "real" / task, task, settings) for task in TASKS]
        json_file(stage / "manifest.json", dict(format="LeRobotDataset v3.0", version=1,
                  source_checksums_sha256=SOURCE_SHA256, datasets=datasets))
        (stage / "SHA256SUMS").write_text("".join(
            f"{file_sha256(p)}  {p.relative_to(stage).as_posix()}\n"
            for p in sorted(stage.rglob("*")) if p.is_file()))
        stage.rename(output)
    return datasets


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, default=Path("dataset/lerobot-v3"))
    parser.add_argument("--output", type=Path, default=Path("dataset/lerobot-v3-real-bc-v1"))
    args = parser.parse_args()
    print(json.dumps(build_release(args.source, args.output), indent=2))
    print("SHA256SUMS", file_sha256(args.output / "SHA256SUMS"))
