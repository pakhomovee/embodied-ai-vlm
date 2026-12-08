"""records.slice_record against the engine: rounds cut from a finished game's rollout.pt must equal the block record
the engine wrote for the same rounds while the game was running (every field, exactly).

python scripts/test_records.py runs/vl-001
"""
import sys
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from craftax_rl.records import game_rounds, load, n_rounds, slice_record  # noqa: E402


def same(a, b):
    if torch.is_tensor(a):
        return torch.is_tensor(b) and a.dtype == b.dtype and a.shape == b.shape and torch.equal(a, b)
    return a == b


run = Path(sys.argv[1])
checked = failed = 0
for whole_path in sorted(run.glob("g*/rollout.pt")):
    gid = whole_path.parent.name
    blocks = sorted((run / "blocks" / "data").glob(f"{gid}-b*.pt"))
    if not blocks:
        continue
    whole = load(whole_path)
    for f in blocks:
        rec = load(f)
        r0, r1 = rec["from_round"], rec["from_round"] + n_rounds(rec)
        if r1 > n_rounds(whole):
            continue  # the last block of a game cut off mid-turn
        cut = slice_record(whole, r0, r1)
        bad = [k for k in rec if k not in ("gid", "block") and not same(rec[k], cut[k])]
        checked += 1
        if bad:
            failed += 1
            print(f"MISMATCH {f.name}: {bad}")
    # game_rounds must give back a contiguous cover of the whole game.
    recs = game_rounds(run, gid, 0, n_rounds(whole))
    assert recs is not None and recs[0]["from_round"] == 0
    assert all(a["from_round"] + n_rounds(a) == b["from_round"] for a, b in zip(recs, recs[1:]))
    assert recs[-1]["from_round"] + n_rounds(recs[-1]) == n_rounds(whole)
    ids = torch.cat([r["ids"] for r in recs])
    assert torch.equal(ids, whole["ids"]), gid
print(f"{checked} blocks compared, {failed} mismatches")
print("PASS" if checked and not failed else "FAIL")
