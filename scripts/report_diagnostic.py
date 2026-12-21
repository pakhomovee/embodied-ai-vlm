"""Summarize paired visibility and localization, with full-resolution replay comparisons."""

import json

import cv2
import numpy as np

from scripts.diagnostic_replay import OUT

RESERVED = range(3, 100, 5)


def load(mode, stage, ep):
    return json.loads((OUT / mode / stage / f"{ep}.json").read_text())


def errors(rows, view):
    arr = np.array(
        [
            [
                np.linalg.norm(
                    np.array(r[view + "_real"][:2], float)
                    - np.array(r[view + "_sim"][:2], float)
                )
                for r in ab
            ]
            for ab in rows
        ]
    )
    good = np.isfinite(arr).all(axis=1)
    return {
        "total": len(rows),
        "paired": int(good.sum()),
        "median": np.median(arr[good], 0).tolist(),
        "p90": np.percentile(arr[good], 90, axis=0).tolist(),
        "mae": np.mean([[r[view + "_mae"] for r in ab] for ab in rows], 0).tolist(),
    }


def summary():
    reset = np.vstack(
        [
            json.loads((OUT / "static/after" / f"{ep}-reset.json").read_text())
            for ep in RESERVED
        ]
    )
    result = {
        "top_reset": {
            "total": len(reset),
            "median": np.median(reset, 0).tolist(),
            "p90": np.percentile(reset, 90, axis=0).tolist(),
        }
    }
    for mode in ("static", "physics"):
        pairs = []
        for ep in RESERVED:
            for a, b in zip(
                load(mode, "before", ep), load(mode, "after", ep), strict=True
            ):
                for key in ("ep", "t", "side", "dt"):
                    assert a[key] == b[key]
                pairs.append((a, b))
        for side in ("right", "left"):
            for dt in (-1, 2, 8):
                if mode == "static" and dt > 0:
                    continue
                rows = [
                    pair
                    for pair in pairs
                    if pair[0]["side"] == side
                    and (pair[0]["dt"] == dt or dt == -1 and pair[0]["dt"] < 0)
                ]
                for v in ("wrist", "top"):
                    result[f"{mode}_{side}_{dt}_{v}"] = errors(rows, v)
    return result


def sheet(ep, t, v):
    cols = []
    for mode, stage in [
        ("physics", "before"),
        ("physics", "after"),
        ("measured", "after"),
        ("tracked", "after"),
    ]:
        im = cv2.imread(str(OUT / mode / stage / f"{ep}-{t}-{v}.png"))
        assert im.shape == (480, 1280, 3)
        real, sim = np.hsplit(im, 2)
        if not cols:
            cols.append(real)
        assert np.array_equal(cols[0], real)
        cols.append(sim)
    return np.hstack(cols)


def compare():
    shots = []
    for ep in (43, 68):
        for r in load("physics", "after", ep):
            t = r["t"]
            for v in ("wrist", "top"):
                im = sheet(ep, t, v)
                name = f"{ep}-{t}-{v}.jpg"
                cv2.imwrite(
                    str(OUT / "sheets" / name), im, [cv2.IMWRITE_JPEG_QUALITY, 96]
                )
                shots.append(
                    f'<option value="{name}">Sort {ep} · frame {t} · {r["side"]} pickup · {v}</option>'
                )
    headings = [
        "Recording",
        "Original physics",
        "Camera fit + physics",
        "Recorded joints + sim cube",
        "Recorded joints + fitted cube",
    ]
    header = np.full((60, 1800, 3), 28, np.uint8)
    for i, label in enumerate(headings):
        cv2.putText(
            header, label, (360 * i + 10, 38), 0, 0.68, (250, 250, 250), 1, cv2.LINE_AA
        )
    demo = [header]
    for ep, t in [(43, 76), (43, 179), (68, 110), (68, 245)]:
        tile = cv2.resize(
            sheet(ep, t, "wrist"), (1800, 270), interpolation=cv2.INTER_AREA
        )
        cv2.putText(
            tile, f"{ep} / {t}", (9, 24), 0, 0.58, (40, 130, 245), 2, cv2.LINE_AA
        )
        demo.append(tile)
    cv2.imwrite(
        str(OUT / "pickups.jpg"), np.vstack(demo), [cv2.IMWRITE_JPEG_QUALITY, 96]
    )
    html = """<!doctype html><meta charset="utf-8"><title>Camera diagnostics</title>
<style>body{background:#12232b;color:#edf4f2;margin:3vw;font:16px system-ui} select,button{padding:.6em;font:inherit}
div{display:grid;grid-template-columns:repeat(5,1fr);margin:2em 0 .6em}img{width:100%}a{color:#7edfc2}</style>
<h1>Sort camera diagnostics</h1>
<p>Choose a frame or use the arrow keys. Click the comparison for native resolution.</p>
<button id="prev">Previous</button> <select id="shot">OPTIONS</select> <button id="next">Next</button>
<div>HEADINGS</div><a id="open"><img id="image" alt="Five matched camera views"></a>
<p>The last column uses the wrist recording to estimate cube pose. It cannot validate camera accuracy.
The same estimated pose is shown in the top view. All columns use independent renders except the recording.</p>
<h2>December 17 · separate camera placement</h2><a href="capture.jpg"><img src="capture.jpg"></a>
<p><a href="checker.png">Checkerboard predictions</a> · <a href="summary.json">Sort measurements</a></p>
<script>
const s=document.querySelector('#shot');
function show(n=0){s.selectedIndex=(s.selectedIndex+n+s.length)%s.length;
document.querySelector('#open').href=document.querySelector('#image').src='sheets/'+s.value}
s.value='43-76-wrist.jpg';show();s.onchange=()=>show();
document.querySelector('#next').onclick=()=>show(1);document.querySelector('#prev').onclick=()=>show(-1);
document.onkeydown=e=>{if(['ArrowLeft','ArrowRight'].includes(e.key)){e.preventDefault();show(e.key==='ArrowRight'?1:-1)}};
</script>"""
    (OUT / "index.html").write_text(
        html.replace("OPTIONS", "".join(shots)).replace(
            "HEADINGS", "".join("<b>" + h + "</b>" for h in headings)
        )
    )


if __name__ == "__main__":
    (OUT / "sheets").mkdir(exist_ok=True)
    (OUT / "summary.json").write_text(json.dumps(summary(), indent=2, allow_nan=False))
    compare()
