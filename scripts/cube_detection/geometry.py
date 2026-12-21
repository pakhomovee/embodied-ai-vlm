"""Fit straight segments to visible cube outlines in native image coordinates."""

import cv2
import numpy as np

MIN_FIT_PIXELS = 96
MIN_MASK_AGREEMENT = 0.94


def refine_mask(mask, image=None):
    """Regularize exterior edges without joining fragments or filling holes."""
    count, labels, stats, _ = cv2.connectedComponentsWithStats(
        mask.astype(np.uint8), connectivity=8
    )
    refined = np.zeros_like(mask, dtype=bool)
    padding = 6 if image is not None else 0
    image_height, image_width = mask.shape
    for label in range(1, count):
        x, y, width, height, area = stats[label]
        top, bottom = max(0, y - padding), min(image_height, y + height + padding)
        left, right = max(0, x - padding), min(image_width, x + width + padding)
        region = np.s_[top:bottom, left:right]
        component = labels[region] == label
        if area >= MIN_FIT_PIXELS:
            crop = image[region] if image is not None else None
            clipped = top == 0, bottom == image_height, left == 0, right == image_width
            component = fit_component(component, area, crop, clipped)
        refined[region] |= component
    # Each fitted component is connected. A change in count indicates a merge.
    return (
        refined
        if cv2.connectedComponents(refined.astype(np.uint8))[0] == count
        else mask
    )


def fit_component(component, area, image, clipped):
    contours, _ = cv2.findContours(
        component.astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE
    )
    if len(contours) != 1:
        return component

    contour = contours[0]
    tolerance = float(np.clip(0.04 * np.sqrt(area), 1.2, 3.0))
    vertices = cv2.approxPolyDP(contour, tolerance, closed=True)
    if len(vertices) < 3 or len(vertices) >= len(contour):
        return component

    outline = np.zeros(component.shape, dtype=np.uint8)
    polygon = np.zeros_like(outline)
    cv2.drawContours(outline, [contour], -1, 1, cv2.FILLED)
    if image is not None:
        vertices = align_to_image(vertices[:, 0], image)
    cv2.fillPoly(polygon, [vertices], 1)
    # Subtract existing holes even when the new exterior passes over them.
    candidate = polygon.astype(bool) & ~(outline.astype(bool) & ~component)
    for boundary, on_image_edge in zip(
        (np.s_[0, :], np.s_[-1, :], np.s_[:, 0], np.s_[:, -1]), clipped, strict=True
    ):
        if on_image_edge:
            candidate[boundary] = component[boundary]
    intersection = np.count_nonzero(candidate & component)
    union = np.count_nonzero(candidate | component)
    if intersection < MIN_MASK_AGREEMENT * union:
        return component
    if cv2.connectedComponents(candidate.astype(np.uint8), connectivity=8)[0] != 2:
        return component
    return candidate


def align_to_image(vertices, image):
    """Translate a line only when contrast consistently supports a nearby edge."""
    segments = np.roll(vertices, -1, axis=0) - vertices
    lengths = np.linalg.norm(segments, axis=1)
    if np.any(lengths == 0):
        return vertices
    normals = segments[:, [1, 0]] * [-1, 1] / lengths[:, None]
    offsets = np.array(
        [
            edge_offset(image, point, segment, normal) if length >= 12 else 0
            for point, segment, normal, length in zip(
                vertices, segments, normals, lengths, strict=True
            )
        ]
    )
    # Intersect the two translated lines at each corner.
    pairs = np.stack((np.roll(normals, 1, axis=0), normals), axis=1)
    shifts = np.stack((np.roll(offsets, 1), offsets), axis=1)
    stable = np.abs(np.linalg.det(pairs)) >= 0.25
    motion = np.mean(pairs * shifts[:, :, None], axis=1)
    motion[stable] = np.linalg.solve(pairs[stable], shifts[stable, :, None])[:, :, 0]
    if np.max(np.linalg.norm(motion, axis=1)) > 6:
        return vertices
    return np.rint(vertices + motion).astype(np.int32)


def edge_offset(image, point, segment, normal):
    offsets = np.arange(-4, 5)
    samples = point + np.linspace(0.15, 0.85, 16)[:, None] * segment
    positions = samples[None, :, :] + offsets[:, None, None] * normal

    def sample(side):
        coords = (positions + side * normal).astype(np.float32)
        return cv2.remap(
            image,
            coords[:, :, 0].copy(),
            coords[:, :, 1].copy(),
            cv2.INTER_LINEAR,
            borderMode=cv2.BORDER_REPLICATE,
        ).astype(np.float32)

    contrast = np.linalg.norm(sample(1) - sample(-1), axis=2)
    strength = np.median(contrast, axis=1)
    best = int(np.argmax(strength - 2 * np.abs(offsets)))
    center = len(offsets) // 2
    if strength[best] < max(15, strength[center] * 1.25, strength[center] + 5):
        return 0
    return offsets[best]


def boundary_f1(predicted, truth, tolerance=2):
    """Score predicted and reference boundary pixels within a native-pixel tolerance."""
    if not truth.any():
        return None
    if not predicted.any():
        return 0.0
    kernel = np.ones((3, 3), np.uint8)
    pred = predicted.astype(np.uint8)
    ref = truth.astype(np.uint8)
    pred_edge = pred - cv2.erode(
        pred, kernel, borderType=cv2.BORDER_CONSTANT, borderValue=0
    )
    ref_edge = ref - cv2.erode(
        ref, kernel, borderType=cv2.BORDER_CONSTANT, borderValue=0
    )
    disk = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * tolerance + 1,) * 2)
    precision = (pred_edge & cv2.dilate(ref_edge, disk)).sum() / pred_edge.sum()
    recall = (ref_edge & cv2.dilate(pred_edge, disk)).sum() / ref_edge.sum()
    return (
        float(2 * precision * recall / (precision + recall))
        if precision + recall
        else 0.0
    )
