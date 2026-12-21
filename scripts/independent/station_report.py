"""Cross-check hardware continuity between batches, with shifted-image controls."""

import json
import warnings

import cv2
import duckdb
import numpy as np

from scripts.demo_frame_reuse import DATA, ROOT, jobs

from .overhead import frame, pixels, r, scan, top
from .stations import DEST


def norm(x):
    return (x - x.mean()) / max(x.std(), 1e-10)


def corr(x, y):
    return float(np.mean(norm(x) * norm(y)))


def block(view, lo, hi):
    return sum(np.load(DEST / f"{view}-{e}.npy") for e in range(lo, hi))


def features(a):
    x = a[1:] / np.maximum(a[0], 1)
    # Remove spatially periodic artifacts at multiples of 16.
    xx = x.reshape(3, 15, 16, 25, 16)
    xx -= xx.mean((1, 3), keepdims=True)
    return x


def fine(a):
    x = features(a)[0]
    # Remove low frequency rings, row and column offsets and periodic block structure.
    y = x - cv2.GaussianBlur(x, (5, 5), 0.95)
    y -= y.mean(1, keepdims=True)
    y -= y.mean(0, keepdims=True)
    y = y[24:216, 8:392].copy()
    phase = y.reshape(3, 64, 6, 64)
    phase -= phase.mean((0, 2), keepdims=True)
    return y


def detail(a, b):
    x, y = fine(a), fine(b)
    controls = [
        corr(x, np.roll(y, d, (0, 1)))
        for d in [(1, 0), (0, 1), (8, 0), (0, 8), (16, 0), (0, 16), (64, 0), (0, 64)]
    ]
    return [round(corr(x, y), 4), round(max(controls), 4)]


def compare(a, b):
    x, y = features(a), features(b)
    good = (a[0] > a[0].max() * 0.3) & (b[0] > b[0].max() * 0.3)
    result = []
    for i in range(3):
        v = x[i]
        w = y[i]
        t = corr(v[good], w[good])
        controls = []
        for d in [
            (0, 16),
            (16, 0),
            (32, 0),
            (0, 32),
            (32, 32),
            (-16, 0),
            (0, -16),
            (0, -32),
            (-32, 0),
        ]:
            use = good & np.roll(good, d, (0, 1))
            controls.append(corr(v[use], np.roll(w, d, (0, 1))[use]))
        result.append([round(t, 4), round(max(controls), 4)])
    return result


def spans(a):
    w = np.full(a.shape[1], 200)
    w[5::6] = 100
    step = np.array([np.median(np.diff(np.unique(x))) for x in a.T])
    span = np.rint(w / step)
    ticks = (a / w + (w == 200) * 0.5) * span
    return span.astype(int).tolist(), float(np.max(abs(ticks - ticks.round())))


def tabletop():
    # Exploratory mark selected visually in the two median table projections.
    montage = []
    results = []
    for early, episodes in [(True, range(49)), (False, range(49, 100))]:
        cam = top("sort", early)
        eye = (
            cam[0]
            + np.array(r.cfg("sort", "unified")["cameras"]["front_viewpoint_delta_m"])
            * 1000
        )

        def project(p, eye=eye, cam=cam):
            return pixels(eye + (p - eye) * ((15 - eye[2]) / -eye[2]), cam)

        y, x = np.indices((450, 470))
        uv = project(np.stack([x * 0.5 + 130, y * 0.5 + 175, y * 0], -1)).astype("f")
        predicted = project(np.array([218, 355, 0]))
        x, y = np.rint(predicted).astype(int)
        imgs = []
        hits = []
        for e in episodes:
            im = cv2.imread(str(frame("sort", e, "front", 0)), 0)
            imgs.append(im)
            a = im[y - 8 : y + 9, x - 8 : x + 9]
            base = np.median(a)
            spots = np.argwhere(a < base - 25)
            if not (1 <= len(spots) <= 18 and base > 140):
                continue
            u, v = spots.mean(0)[::-1] - 8
            if np.hypot(u, v) <= 5:
                hits.append([e, x + u, y + v])
        med = np.median(imgs, 0).astype("uint8")
        pic = cv2.remap(med, uv, None, cv2.INTER_LINEAR)
        panel = cv2.cvtColor(pic, cv2.COLOR_GRAY2BGR)
        cv2.circle(panel, (176, 360), 19, (40, 90, 235), 2, cv2.LINE_AA)
        crop = cv2.resize(
            med[y - 14 : y + 15, x - 22 : x + 23],
            (180, 116),
            interpolation=cv2.INTER_NEAREST,
        )
        panel[216:332, 210:390] = cv2.cvtColor(crop, cv2.COLOR_GRAY2BGR)
        tile = cv2.copyMakeBorder(
            panel, 42, 0, 0, 0, cv2.BORDER_CONSTANT, value=(40, 48, 42)
        )
        cv2.putText(
            tile,
            "Sort 0-48" if early else "Sort 49-99",
            (16, 29),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.7,
            (245, 245, 245),
            1,
            cv2.LINE_AA,
        )
        montage.append(tile)
        results.append(
            {
                "predicted": predicted.tolist(),
                "median": np.median(hits, 0)[1:].tolist(),
                "n": len(hits),
                "hits": hits,
            }
        )
    cv2.imwrite(str(DEST / "table.png"), np.hstack(montage))
    return results


def main():
    report = {}
    report["table"] = tabletop()
    raw = (
        duckdb.read_parquet(str(DATA / "sort/data/*/*.parquet"))
        .order("index")
        .fetchnumpy()
    )
    periods = [(s[0][0], s[-1][0] + 1) for _, v, _, s in jobs("sort") if v == "front"]
    for k in ["observation.state", "action"]:
        x = np.stack(raw[k]).astype(float)
        e = raw["episode_index"]
        report[k] = {
            f"{l}-{h - 1}": spans(x[(e >= l) & (e < h)])
            for l, h in [*periods, (0, 49), (49, 100), (0, 50), (50, 100)]
        }
    for v in ["front", "left_wrist", "right_wrist"]:
        blocks = [block(v, l, h) for l, h in periods]
        report[v] = {
            f"{i}-{j}": compare(blocks[i], blocks[j])
            for i in range(5)
            for j in range(i + 1, 5)
        }
        report[v]["across"] = compare(sum(blocks[:3]), sum(blocks[3:]))
        print(v, report[v]["across"], [a[0] for a in report[v].values()])
    wrists = ["left_wrist", "right_wrist"]
    report["detail"] = {}
    for v in wrists:
        a, b = block(v, 0, 49), block(v, 49, 100)
        table = {
            "across": detail(a, b),
            "opposite": detail(a, block(wrists[1 - wrists.index(v)], 49, 100)),
            "50": detail(a + block(v, 49, 50), block(v, 50, 100)),
        }
        blocks = [block(v, l, h) for l, h in periods]
        table["pairs"] = {
            f"{i}-{j}": detail(blocks[i], blocks[j])
            for i in range(5)
            for j in range(i + 1, 5)
        }
        report["detail"][v] = table
        print(v, table)
    a, b = [scan(early)[0] for early in [True, False]]

    def bends(x):
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", RuntimeWarning)
            y = np.nanmedian(x, 0).reshape(4, -1)
        u = np.linspace(-1, 1, y.shape[1])
        result = []
        for z in y:
            mask = np.isfinite(z)
            result.append(z - np.polyval(np.polyfit(u[mask], z[mask], 1), u))
        return np.array(result)

    f, g = bends(a), bends(b)
    report["tape"] = [
        corr(x[np.isfinite(x + y)], y[np.isfinite(x + y)])
        for x, y in zip(f, g, strict=True)
    ]
    print(report["tape"])
    (ROOT / "experiments/records/sort-stations.json").write_text(
        json.dumps(report, indent=2, allow_nan=False)
    )


if __name__ == "__main__":
    main()
