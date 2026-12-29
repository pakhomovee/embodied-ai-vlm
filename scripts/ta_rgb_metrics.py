"""Repeatable full-frame measurements of a pair of native TA camera captures.

Inputs are RGB, 640x480 uint8. Labels and thresholds are used only to audit
the images offline. All images, including missed grasps, count in the score.
"""

import cv2
import numpy as np


def ssim(a, b):
    """Luma SSIM, 11x11 Gaussian, after a 2x box filter and decimation."""
    a, b = a.astype(np.float32), b.astype(np.float32)

    def blur(x):
        return cv2.GaussianBlur(x, (11, 11), 1.5)

    mu, nu = blur(a), blur(b)
    var = blur(a * a + b * b) - (mu * mu + nu * nu)
    cov = blur(a * b) - mu * nu
    s = (2 * mu * nu + 6.5025) * (2 * cov + 58.5225)
    s /= (mu * mu + nu * nu + 6.5025) * (var + 58.5225)
    return float(s[5:-5, 5:-5].mean())


def target(rgb, color, front):
    """Same detector as scripts.verify_ta_cameras.target, with a hue statistic."""
    r, g, b = cv2.split(rgb)
    if color == "green":
        mask = (g > 55) & (cv2.subtract(g, cv2.max(r, b)) > 24)
    else:
        mask = (r > 65) & (cv2.subtract(r, cv2.max(g, b)) > 40)
    contours = cv2.findContours(mask.astype("uint8"), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)[0]
    if contours:
        best = max(contours, key=cv2.contourArea)
        m = cv2.moments(best)
        if m["m00"] >= (100 if front else 1200):
            x, y, w, h = cv2.boundingRect(best)
            inside = np.zeros((h, w), np.uint8)
            cv2.drawContours(inside, [best], -1, 1, cv2.FILLED, offset=(-x, -y))
            valid = inside & mask[y : y + h, x : x + w]
            rgb_level = cv2.mean(rgb[y : y + h, x : x + w], mask=valid)[:3]
            return np.array([m["m10"] / m["m00"], m["m01"] / m["m00"], m["m00"], *rgb_level])
    return np.full(6, np.nan)


def detail(gray):
    grad = cv2.magnitude(cv2.Sobel(gray, cv2.CV_32F, 1, 0), cv2.Sobel(gray, cv2.CV_32F, 0, 1))
    return float((grad**2).sum() / max(grad.sum(), 1))


def edges(gray):
    return cv2.Canny(cv2.GaussianBlur(gray, (3, 3), 0.65), 40, 95, L2gradient=True)


def edge_score(a, b):
    """Two-sided fraction of edges matched to within 3 pixels at 320x240."""
    a, b = edges(a), edges(b)
    if not a.any() and not b.any():
        return 1.0
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (7, 7))

    def recall(a, b):
        return cv2.countNonZero(a & cv2.dilate(b, kernel)) / max(1, cv2.countNonZero(a))

    r, p = recall(a, b), recall(b, a)
    return 2 * p * r / max(p + r, 1e-9)


def metrics(real, sim, view, task):
    gray = [cv2.cvtColor(im, cv2.COLOR_RGB2GRAY) for im in (real, sim)]
    small = [cv2.resize(im, (320, 240), interpolation=cv2.INTER_AREA) for im in gray]
    delta = cv2.absdiff(real, sim)
    results = {
        "mae": sum(cv2.mean(delta)[:3]) / 3,
        "ssim": ssim(*small),
        "edges": edge_score(*small),
        "p90": float(np.quantile(delta.sum(axis=(0, 2), dtype=np.float32) / (480 * 3), 0.9)),
    }
    for name, fn in (("level", np.mean), ("contrast", np.std), ("sharp", detail)):
        a, b = (float(fn(im)) for im in gray)
        results[name + "_real"] = a
        results[name + "_sim"] = b
        results[name + "_gap"] = abs(a - b)
    for color in ("red", "green"):
        if view == "front":
            use = color == "red" or task != "lift"
        else:
            use = (view == "left_wrist") == (color == "green")
        a, b = (
            target(im, color, view == "front") if use else np.full(6, np.nan) for im in (real, sim)
        )
        for name, val in (("real", a), ("sim", b)):
            results.update(
                {f"{color}_{name}_{k}": x for k, x in zip(("x", "y", "area", "r", "g", "b"), val)}
            )
        results[color + "_miss"] = int(np.isnan(a[0]) != np.isnan(b[0])) if use else np.nan
        diff = b - a
        results[color + "_dx"], results[color + "_dy"] = diff[:2]
        results[color + "_dist"] = np.linalg.norm(diff[:2])
        results[color + "_rgb"] = np.abs(diff[3:]).mean()
        results[color + "_area_log"] = abs(np.log(a[2] / b[2]))
    for key in ("miss", "dist", "rgb", "area_log"):
        vals = np.asarray([results[color + "_" + key] for color in ("red", "green")])
        results[key] = np.nanmean(vals) if np.isfinite(vals).any() else np.nan
    return results
