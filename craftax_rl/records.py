"""Engine token records (engine._record): cut a game's record into blocks and find a game's earlier rounds.

A record from round r0 holds the stream from that round's start (from the very start for r0 = 0, system prompt
included); `round_start` stays in whole-stream indices and ends with the record's end. Concatenating the blocks of a
game, in order, gives its whole record, so any rounds [r0, r1) can be cut out of a record that contains them.
"""
import json
from pathlib import Path

import torch

PER_ROUND = ("window", "delta", "forced")


def n_rounds(rec):
    return len(rec["forced"])


def slice_record(rec, r0, r1):
    """Rounds [r0, r1) of `rec` (absolute round numbers), as the engine would have recorded them from r0."""
    base = rec["from_round"]
    if not base <= r0 < r1 <= base + n_rounds(rec):
        raise ValueError(f"rounds {r0}-{r1} not in record rounds {base}-{base + n_rounds(rec)}")
    rs = rec["round_start"].tolist()
    first = 0 if base == 0 else rs[0]                 # stream index of rec["ids"][0]
    start = 0 if r0 == 0 else rs[r0 - base]
    end = rs[r1 - base]
    sampled = rec["sampled"]
    s0 = int(sampled[:start - first].sum())
    s1 = s0 + int(sampled[start - first:end - first].sum())
    out = dict(rec)
    out.update(ids=rec["ids"][start - first:end - first], sampled=sampled[start - first:end - first],
               logp=rec["logp"][s0:s1], topk_ids=rec["topk_ids"][s0:s1], topk_logp=rec["topk_logp"][s0:s1],
               versions=rec["versions"][s0:s1], round_start=rec["round_start"][r0 - base:r1 - base + 1],
               pngs=rec["pngs"][r0 - base:r1 - base], from_round=r0,
               **{k: rec[k][r0 - base:r1 - base] for k in PER_ROUND})
    return out


def join_records(records):
    """Join contiguous parts of one token stream, preserving absolute round offsets."""
    if len(records) == 1:
        return records[0]
    for previous, current in zip(records, records[1:]):
        if current["from_round"] != previous["from_round"] + n_rounds(previous):
            raise ValueError("non-contiguous records")
    out = dict(records[0])
    for key in ("ids", "sampled", "logp", "topk_ids", "topk_logp", "versions", *PER_ROUND):
        out[key] = torch.cat([r[key] for r in records])
    out["round_start"] = torch.cat([r["round_start"][:-1] for r in records] + [records[-1]["round_start"][-1:]])
    out["pngs"] = [png for r in records for png in r["pngs"]]
    return out


def load(path):
    return torch.load(path, map_location="cpu", weights_only=True)


def game_rounds(run_dir, gid, r0, r1):
    """Records covering rounds [r0, r1) of game `gid`, in order, from its kept block records
    (blocks/data/<gid>-b*.pt) or, where those are missing, its whole-game record (<gid>/rollout.pt, written when the
    game ends). None if some of those rounds are in neither."""
    run_dir = Path(run_dir)
    out, at, whole = [], r0, None
    by_start = {}
    for f in (run_dir / "blocks" / "data").glob(f"{gid}-b*.pt"):
        # Skip unrelated large token records when their small block headers are available.
        if not f.stem.endswith("-bcontext"):
            header = None
            for sub in ("done", "ready"):
                try:
                    header = json.loads((run_dir / "blocks" / sub / (f.stem + ".json")).read_text())
                    break
                except (FileNotFoundError, ValueError):
                    continue
            if header is not None:
                start = header.get("model_from_round", header["from_round"])
                if start >= r1 or start + header["rounds"] <= r0:
                    continue
        rec = load(f)
        by_start[rec["from_round"]] = rec
    while at < r1:
        rec = next((v for base, v in by_start.items() if base <= at < base + n_rounds(v)), None)
        if rec is not None:
            stop = min(r1, rec["from_round"] + n_rounds(rec))
            out.append(slice_record(rec, at, stop))
            at = stop
            continue
        if whole is None:
            path = run_dir / gid / "rollout.pt"
            if not path.exists():
                return None
            whole = load(path)
        if at >= n_rounds(whole):
            return None
        nxt = min([s for s in by_start if at < s < r1] + [r1])
        out.append(slice_record(whole, at, min(nxt, n_rounds(whole))))
        at = out[-1]["from_round"] + n_rounds(out[-1])
    return out
