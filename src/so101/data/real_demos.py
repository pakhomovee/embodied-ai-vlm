"""Read the pinned real BC release without treating projected actions as physical replay."""
from collections import defaultdict
import hashlib
import json
from pathlib import Path
import subprocess
from tempfile import NamedTemporaryFile

import cv2
import numpy as np
import torch

from so101.actuator.targets import JOINTS
from so101.policy.observation import VIEWS
from .demonstrations import Demonstration
from .lerobot_download import verify_bc_release


def clean_lengths(modified, history_modified, stride):
    """Count clean consecutive labels per start, preserving the original time axis."""
    edited = np.asarray(modified, dtype=bool)
    frames = np.arange(len(edited))
    previous = np.r_[0, edited.cumsum()]
    history = previous[frames] != previous[np.maximum(frames - stride, 0)]
    if not np.array_equal(history, history_modified):
        raise ValueError("Inconsistent real command history mask")
    next_edit = np.minimum.accumulate(np.where(edited, frames, len(edited))[::-1])[::-1]
    return np.where(history, 0, next_edit - frames)


def video_pair(root, info, row):
    paths = {}
    for view in VIEWS:
        key = f"observation.images.{view}"
        feature = info["features"][key]
        prefix = f"videos/{key}/"
        start = round(row[prefix + "from_timestamp"] * info["fps"])
        end = round(row[prefix + "to_timestamp"] * info["fps"])
        if (feature["shape"] != [480, 640, 3] or feature["info"]["video.fps"] != 30
                or start < 0 or end - start != row["length"]):
            raise ValueError(f"Inconsistent real video timing or dimensions for {key}")
        video = info["video_path"].format(video_key=key, chunk_index=row[prefix + "chunk_index"],
                                          file_index=row[prefix + "file_index"])
        paths[view] = (root / video, start)
    if len({start for _, start in paths.values()}) != 1:
        raise ValueError("Expected synchronized real camera shards")
    return paths


def cache_videos(demos, cache, size):
    """Decode AV1 once in frame order. Some GPU OpenCV wheels cannot read AV1."""
    width, height = size
    cache.mkdir(parents=True, exist_ok=True)
    shards = defaultdict(list)
    timing = None
    for demo in demos:
        shards[tuple(demo.videos[v][0] for v in VIEWS)].append(demo)
    for i, (videos, group) in enumerate(shards.items()):
        path = cache / f"rgb-{i:03}.npy"
        n = 0
        for demo in group:
            if demo.videos[VIEWS[0]][1] != n:
                raise ValueError("Gap or overlap in real video metadata")
            demo.cached_video = (path, n)
            n += len(demo.actions)
        shape = (n, len(VIEWS), 3, height, width)
        if path.exists():
            data = np.load(path, mmap_mode="r")
            if data.shape != shape or data.dtype != np.uint8:
                raise ValueError(f"Stale frame cache at {path}")
            continue
        print(f"Decoding {n} real RGB pairs to {path}", flush=True)
        if timing is None:
            help_text = subprocess.check_output(["ffmpeg", "-hide_banner", "-h", "full"])
            timing = ["-fps_mode", "passthrough"] if b"-fps_mode" in help_text else ["-vsync", "0"]
        with NamedTemporaryFile(dir=cache, delete_on_close=False) as tmp:
            tmp.close()
            frames = np.lib.format.open_memmap(tmp.name, "w+", dtype=np.uint8, shape=shape)
            for view, video in enumerate(videos):
                command = ["ffmpeg", "-v", "error", "-xerror", "-threads", "2", "-i", str(video),
                           *timing, "-pix_fmt", "rgb24", "-f", "rawvideo", "-"]
                with subprocess.Popen(command, stdout=subprocess.PIPE) as proc:
                    image = np.empty((480, 640, 3), dtype=np.uint8)
                    for t in range(n):
                        if proc.stdout.readinto(image) != image.nbytes:
                            raise ValueError(f"Missing frame {t} in {video}")
                        frames[t, view] = cv2.resize(image, size, interpolation=cv2.INTER_AREA).transpose(2, 0, 1)
                    if proc.stdout.read(1) or proc.wait():
                        raise ValueError(f"Unexpected frame count or decode failure for {video}")
            frames.flush()
            del frames
            Path(tmp.name).replace(path)


def load_real_demos(root, task, targets, stride, cache=None, size=(192, 144)):
    import duckdb

    root = Path(root).resolve()
    release = root.parent.parent
    if root != release / "real" / task:
        raise ValueError("Expected a real/<task> directory in the real BC release")
    verify_bc_release(release, [task], domain="real")
    checksum = hashlib.sha256((release / "SHA256SUMS").read_bytes()).hexdigest()
    info = json.loads((root / "meta/info.json").read_text())
    source = json.loads((root / "provenance.json").read_text())
    names = [name + ".pos" for name in JOINTS]
    if (info["codebase_version"] != "v3.0" or info["fps"] != 30 or source["domain"] != "real"
            or source["task"] != task or source["action"] != "projected_target"
            or source["history_steps"] != stride or source["change_tolerance"] != .0001
            or any(info["features"][key]["names"] != names for key in ("observation.state", "action"))
            or any(not np.array_equal(np.asarray(source["targets"][key], dtype=np.float32), getattr(targets, key))
                   for key in ("lower", "upper", "slew"))
            or source["targets"]["label_epsilon"] != targets.epsilon):
        raise ValueError("Real release schema, adapter or history differs from the training configuration")
    with duckdb.connect() as db:
        meta = db.execute("SELECT * FROM read_parquet(?) ORDER BY episode_index",
                          [str(root / "meta/episodes/*/*.parquet")])
        columns = [c[0] for c in meta.description]
        records = [dict(zip(columns, r, strict=True)) for r in meta.fetchall()]
        rows = db.execute('''SELECT "index", episode_index, frame_index, "observation.state", action,
                                    recorded_action, modified, history_modified, "timestamp"
                             FROM read_parquet(?) AS steps FULL OUTER JOIN read_parquet(?) AS audit
                             USING ("index", episode_index, frame_index) ORDER BY "index"''',
                          [str(root / "data/*/*.parquet"), str(root / "repairs.parquet")]).fetchall()
    if (len(rows) != info["total_frames"] or len(records) != info["total_episodes"]
            or any(None in r or r[0] != i for i, r in enumerate(rows))):
        raise ValueError("Expected one repair record per original real frame")
    demos = []
    offset = 0
    for i, (meta, audit) in enumerate(zip(records, source["episodes"], strict=True)):
        n = meta["length"]
        part = rows[offset:offset+n]
        if (meta["episode_index"] != i or audit["episode_index"] != i or n != audit["frames"]
                or (meta["dataset_from_index"], meta["dataset_to_index"]) != (offset, offset+n)
                or any(r[1:3] != (i, t) or abs(r[8] - t/30) > 1e-4 for t, r in enumerate(part))):
            raise ValueError(f"Real episode {i} has inconsistent frame or timestamp alignment")
        states, actions, raw = (np.array([r[k] for r in part], dtype=np.float32) for k in (3, 4, 5))
        modified = np.any(np.abs(actions - raw) > source["change_tolerance"], axis=1)
        if (any(a.shape != (n, 6) or not np.isfinite(a).all() for a in (states, actions, raw))
                or not np.array_equal(modified, [r[6] for r in part])):
            raise ValueError(f"Invalid real state or action audit at episode {i}")
        lengths = clean_lengths(modified, [r[7] for r in part], stride)
        if np.count_nonzero(lengths) != audit["unchanged_with_history"]:
            raise ValueError("Real eligibility counts disagree with provenance")
        # No reset seeds or session identifiers are published for this release.
        metadata = dict(episode_index=i, source="real", criterion="real", modified=np.flatnonzero(modified).tolist())
        demos.append(Demonstration(root / f"real-{task}-{i:04}", metadata, states, actions, checksum,
                                   video_pair(root, info, meta), valid_lengths=lengths))
        offset += n
    if offset != len(rows):
        raise ValueError("Unassigned real frames")
    if cache is not None:
        cache_videos(demos, Path(cache) / checksum / task / f"{size[0]}x{size[1]}", size)
    return demos


def real_split(demos, fraction, seed, horizon):
    """The pinned release identifies whole episodes but no recording sessions."""
    if len(demos) < 2 or not 0 < fraction < 1:
        raise ValueError("Need at least two real episodes and a validation fraction in (0,1)")
    count = min(len(demos)-1, max(1, round(fraction * len(demos))))
    held = set(np.random.default_rng(seed).permutation(len(demos))[:count])
    train, validation, episodes = [], [], []
    for i, d in enumerate(demos):
        subset = validation if i in held else train
        valid = np.minimum(d.valid_lengths, horizon)
        episodes.append(dict(episode=d.directory.name, split="validation" if i in held else "train",
                             steps=len(valid), modified=d.metadata["modified"], eligible=int(np.count_nonzero(valid)),
                             full=int((valid == horizon).sum()), supervised_offsets=int(valid.sum()),
                             length_histogram=np.bincount(valid, minlength=horizon+1).tolist()))
        if valid.any():
            subset.append(d)
    if not train or not validation:
        raise ValueError("No clean real starts in one of the splits")
    return train, validation, dict(checksums_sha256=demos[0].digest, grouping="episode", episodes=episodes)


def motion_timing(demos, max_lag=6):
    """Compare clean command changes to later measured changes on identical training frames."""
    commands, motions = [], []
    for demo in demos:
        starts = np.flatnonzero(demo.valid_lengths >= max_lag + 2)
        commands.append(np.diff(demo.actions.astype(float), axis=0)[starts])
        indices = starts[:, None] + np.arange(max_lag + 1)
        motions.append(np.diff(demo.states.astype(float), axis=0)[indices])
    x, y = np.concatenate(commands), np.concatenate(motions)
    if not len(x):
        return {"starts": 0}
    x = x[:, None, :] - x.mean(0)
    y -= y.mean(0)
    denominator = np.sqrt((x*x).sum(0) * (y*y).sum(0))
    corr = np.divide((x*y).sum(0), denominator, where=denominator > 0, out=np.zeros_like(denominator))
    return dict(starts=len(x), joints=list(JOINTS), lags=list(range(max_lag + 1)),
                correlations=[[float(c) if d else None for c, d in zip(row, denom)]
                              for row, denom in zip(corr, denominator)],
                peak_lag=[int(np.argmax(column)) if valid.all() else None
                          for column, valid in zip(corr.T, denominator.T)])


class MixedBatches:
    """Replace slots in the sim schedule. Use an independent RNG for the real draw."""
    def __init__(self, base, sim_length, real_length, fraction, seed):
        if not 0 <= fraction <= 1 or not real_length:
            raise ValueError("Invalid mix or empty real dataset")
        self.base, self.generator = base, base.generator
        self.sim_length, self.real_length = sim_length, real_length
        self.fraction, self.seed, self.epoch = fraction, seed, 0

    def __iter__(self):
        rng = torch.Generator().manual_seed(self.seed + 1000000 + self.epoch)
        self.samples = {"sim_starts": 0, "real_starts": 0, "optimizer_steps": 0}
        total = 0
        for batch in self.base:
            total += len(batch)
            n = int(total * self.fraction) - self.samples["real_starts"]
            self.samples["real_starts"] += n
            self.samples["sim_starts"] += len(batch) - n
            self.samples["optimizer_steps"] += 1
            if n:
                slots = torch.randperm(len(batch), generator=rng)[:n].tolist()
                indices = torch.randint(self.real_length, (n,), generator=rng).tolist()
                for slot, i in zip(slots, indices, strict=True):
                    batch[slot] = self.sim_length + i
            yield batch
