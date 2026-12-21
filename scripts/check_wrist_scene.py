"""Look for colored material outside the original overhead silhouette despite occlusion."""

import json

import cv2
import numpy as np

from scripts.fit_wrist_lens import DOC, OUT
from scripts.geometry_samples import events, frame


def patch(im, green):
    b, g, r = cv2.split(im.astype("int16"))
    mask = (
        (g > 55) & (g - np.maximum(r, b) > 24)
        if green
        else (r > 65) & (r - np.maximum(g, b) > 40)
    )
    cs = cv2.findContours(
        mask.astype("uint8"), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE
    )[0]
    dst = np.zeros(mask.shape, "uint8")
    if cs:
        cv2.drawContours(dst, [max(cs, key=cv2.contourArea)], -1, 1, -1)
    return dst


def main():
    report = {}
    for side in ["left", "right"]:
        data = {}
        for (task, ep, s), (start, color) in events().items():
            if task != "sort" or s != side:
                continue
            base = cv2.imread(str(frame(task, ep, "front", 0)))
            initial = patch(base, color == "green")
            padded = cv2.dilate(
                initial, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (13, 13))
            )
            evidence = []
            for dt in [-30, -24, -18, -14, -12, -10, -8]:
                img = cv2.imread(str(frame(task, ep, "front", start + dt)))
                if img is None:
                    continue
                mask = patch(img, color == "green")
                outside = int((mask * (1 - padded)).sum())
                if outside > 150:
                    evidence.append([dt, outside])
                if ep == 8 and side == "left" and dt == -12:
                    panels = []
                    for im in [base, img]:
                        cv2.drawContours(
                            im,
                            cv2.findContours(
                                initial, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE
                            )[0],
                            -1,
                            (240, 80, 240),
                            2,
                        )
                        panels.append(im[40:300, 200:520])
                    cv2.imwrite(str(OUT / "movement.jpg"), np.hstack(panels))
            if len(evidence) >= 2:
                data[ep] = evidence
        report[side] = data
        print(side, len(data), list(data))
    DOC.with_name("wrist-movement.json").write_text(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
