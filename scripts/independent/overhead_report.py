"""Paired wrist error comparisons and a self-contained offline gallery."""

import json
import shutil
from pathlib import Path

import cv2
import numpy as np

from scripts.paired_arm.common import ROOT
from scripts.phase4.extract import read
from scripts.unified.validate import stat

from .overhead import DEST, MODES, frame


def summarize(x, y, episodes):
    valid = np.isfinite(x + y)
    es = np.unique(episodes[valid])
    pairs = np.array(
        [[np.median(t[valid & (episodes == e)]) for t in (x, y)] for e in es]
    )
    delta = pairs[:, 1] - pairs[:, 0]
    rng = np.random.default_rng(42)
    boot = np.median(rng.choice(delta, (5000, len(delta))), axis=1)
    return {
        "before": stat(x[valid]),
        "after": stat(y[valid]),
        "episodes": len(es),
        "improved": int(sum(delta < 0)),
        "episode_change": np.percentile(boot, [2.5, 50, 97.5]).round(3).tolist(),
        "missing": int(sum(~valid)),
    }


def main():
    raw = [json.loads((DEST / f"{e}.json").read_text()) for e in range(3, 100, 5)]
    records = [a for group in raw for a in group if a["mode"] == "archive"]
    for group in raw:
        for i, k in enumerate(MODES):
            assert [v["file"] for v in group if v["mode"] == k] == [
                v["file"] for v in group[:4]
            ]
    errors = (
        np.array([[a["error"] for a in g] for g in raw], float)
        .reshape(-1, len(MODES), 4)
        .transpose(0, 2, 1)
        .reshape(-1, len(MODES))
    )
    np.testing.assert_allclose(
        errors[:, 0], np.array([a["old"] for a in records], float), atol=0.1
    )
    ep = np.array([a["e"] for a in records])
    for i, a in enumerate(records):
        shutil.copyfile(
            frame("sort", a["e"], "left_wrist", a["t"]),
            DEST / ("real-" + a["file"] + ".png"),
        )
        a["errors"] = [float(x) if np.isfinite(x) else None for x in errors[i]]
        a["repeat"] = bool(read("sort", a["e"], "left_wrist")[a["t"]][0])
    geo = json.loads((DEST / "geometry.json").read_text())
    report = {}
    for name, mask in [("early", ep < 49), ("late", ep >= 49)]:
        x = errors[mask]
        q = ep[mask]
        np.testing.assert_allclose(x[:, 0], x[:, 2 if name == "early" else 3], atol=0.1)
        report[name] = {k: summarize(x[:, 0], x[:, j], q) for j, k in enumerate(MODES)}
        g = [geo[str(e)] for e in np.unique(q)]
        report[name]["tape_mm"] = [
            stat([d[k] for d in g]) for k in ["tape_before", "tape_after"]
        ]
        report[name]["shift_mm"] = stat(
            [np.linalg.norm(np.subtract(d["poses"][0], d["poses"][1])) for d in g]
        )
        clean = mask & np.array([not a["repeat"] for a in records])
        report[name]["unique"] = summarize(
            errors[clean, 0], errors[clean, 1], ep[clean]
        )
        print(
            name, report[name]["tape"], report[name]["unique"], report[name]["shift_mm"]
        )
    rng = np.random.default_rng(42)

    def draw(group):
        blocks = group[:, :2].reshape(10, 4, 2)
        blocks[~np.isfinite(blocks).all(2)] = np.nan
        return np.nanmedian(blocks[rng.integers(10, size=(5000, 10))], axis=(1, 2))

    changes = draw(errors[ep < 49]) - draw(errors[ep >= 49])
    report["gap_change95"] = np.percentile(
        changes[:, 1] - changes[:, 0], [2.5, 97.5]
    ).tolist()
    report["max_replay_difference"] = float(
        np.nanmax(abs(errors[:, 0] - np.asarray([a["old"] for a in records], float)))
    )
    result = {"metrics": report, "frames": records, "geometry": geo, "modes": MODES}
    (ROOT / "experiments/records/overhead-ablation.json").write_text(
        json.dumps(result, indent=2, allow_nan=False)
    )
    page = (Path(__file__).with_name("overhead.html")).read_text()
    (DEST / "index.html").write_text(page.replace("__DATA__", json.dumps(result)))
    # Select representative examples nearest the median original error per period.
    tiles = []
    for mask in [ep < 49, ep >= 49]:
        x = np.where(mask & np.isfinite(errors[:, 1]), errors[:, 0], np.nan)
        i = np.nanargmin(abs(x - np.nanmedian(x)))
        a = records[i]
        row = []
        for j, k in [(None, "real"), (0, "archive"), (1, "tape")]:
            im = cv2.imread(
                str(DEST / (k + "-" + a["file"] + (".png" if j is None else "")))
            )
            tile = np.zeros((334, 400, 3), np.uint8)
            tile[34:] = cv2.resize(im, (400, 300), interpolation=cv2.INTER_AREA)
            title = (
                f"Real   E{a['e']}   frame {a['t']}"
                if j is None
                else f"{'Before' if not j else 'After'}   {errors[i, j]:.1f} px"
            )
            cv2.putText(
                tile,
                title,
                (10, 23),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.57,
                (245, 245, 245),
                1,
                cv2.LINE_AA,
            )
            row.append(tile)
        tiles.append(np.hstack(row))
    cv2.imwrite(str(DEST / "comparison.jpg"), np.vstack(tiles))


if __name__ == "__main__":
    main()
