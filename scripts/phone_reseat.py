"""Registration for the original shelf and for the side-mounted iPhone."""

import cv2 as cv
import numpy as np

if __package__:
    from . import align_iphone as phone
else:
    import align_iphone as phone


def edge(gray, expected, sign):
    """Fit x as a function of image row. Require support across most of the view."""
    origin = round(expected) - 138
    band = gray[:, origin : origin + 276].astype(np.int16)
    grad = sign * (band[:, 3:] - band[:, :-3])
    peaks = ((grad > 12) & (grad == cv.dilate(grad, np.ones((1, 7), np.uint8)))).astype(np.uint8)
    lines = cv.HoughLines(peaks, 1, np.pi / 720, 105, min_theta=-0.14, max_theta=0.14)
    if lines is None:
        return None
    y, x = np.nonzero(peaks)
    best = None
    for rho, theta in lines[:12, 0]:
        residual = np.abs(x * np.cos(theta) + y * np.sin(theta) - rho)
        candidates = np.flatnonzero(residual < 3)
        # Give each scan line one vote, even at textured edges.
        rows, first = np.unique(y[candidates], return_index=True)
        if len(rows) < 225 or np.ptp(rows) < 410 or (best and len(rows) <= best[0]):
            continue
        slope, intercept = np.polyfit(rows - 359.5, x[candidates[first]] + origin + 1.5, 1)
        if abs(intercept - expected) < 95:
            best = len(rows), slope, intercept
    return best[1:] if best else None


def rail_shift(mask, points, slope):
    """Find a nearly 30 pixel dark band parallel to the nominal rail."""
    offset = np.arange(-104, 105, dtype=np.float32)
    coords = points[:, None] + offset[None, :, None] * np.float32([slope, 1])
    samples = cv.remap(mask, coords, None, cv.INTER_NEAREST)
    jumps = np.diff(samples.astype(np.int8), axis=1)
    row, start = np.where(jumps == 1)
    # Find the first light pixel after each dark run.
    stops = np.where(jumps == -1, np.arange(jumps.shape[1]), jumps.shape[1])
    stop = np.minimum.accumulate(stops[:, ::-1], axis=1)[:, ::-1][row, start]
    keep = (stop < jumps.shape[1]) & (abs(stop - start - 30) <= 6)
    centers = offset[start[keep]] + (stop[keep] - start[keep] + 1) / 2
    if len(centers) < 25:
        return None
    votes = np.histogram(centers, np.arange(-104.5, 105))[0]
    peak = int(np.convolve(votes, np.ones(9), "same").argmax()) - 104
    group = centers[abs(centers - peak) < 5]
    return float(np.median(group)) if len(group) >= 25 else None


def fit(frame):
    """Fit a small image-plane similarity. Keep the original lens and table mapping."""
    if frame.shape != (720, 1280, 3):
        raise ValueError("Expected the regular landscape 1280 by 720 iPhone feed")
    gray = cv.GaussianBlur(cv.cvtColor(frame, cv.COLOR_BGR2GRAY), (5, 5), 1)
    near, far = edge(gray, 154, 1), edge(gray, 1052, -1)
    if near is None or far is None:
        raise ValueError("Cannot see both long table edges in the expected orientation")
    slopes = np.array([near[0], far[0]])
    original = np.array([-0.00593, -0.00695])
    turns = (slopes - original) / (1 + slopes * original)
    if np.ptp(turns) > 0.012:
        raise ValueError("Table edge angles disagree. Check that the phone is flat")
    turn = turns.mean()
    x = np.array([154.0, 1052.3])
    # Solve both edge equations at the original mid-height. The remaining free
    # translation along the edges is independently measured from the two rails.
    baseline = x + slopes * turn * (x - 639.5)
    scale = (far[1] - near[1]) / (baseline[1] - baseline[0])
    if abs(scale * np.hypot(1, turn) - 1) > 0.04:
        raise ValueError("Table scale changed by over 4%. Check lens, zoom and shelf height")
    skew = scale * turn
    matrix = np.float32(
        [
            [scale, skew, near[1] - scale * baseline[0] - skew * 359.5],
            [-skew, scale, 359.5 * (1 - scale) + skew * 639.5],
        ]
    )
    mask = phone.dark_mask(frame)
    shifts = []
    for left in (95, -91):
        ref = phone.project([[depth, left, 0] for depth in range(178, 324, 2)]).astype(np.float32)
        points = cv.transform(ref[None], matrix)[0]
        shift = rail_shift(mask, points, slopes.mean())
        if shift is None:
            raise ValueError("Both long tape rails need a visible section between the crossbars")
        shifts.append(shift)
    if abs(shifts[0] - shifts[1]) > 7:
        raise ValueError("The two rails disagree about the camera shift")
    matrix[:, 2] += np.mean(shifts) * np.array([slopes.mean(), 1])
    return matrix


class FixedTape:
    """Use only after physical tape measurements, never for initial tape placement."""

    def __init__(self):
        self.matrix = self.since = None
        self.valid = False
        self.reason = "Waiting for iPhone frames"

    def update(self, frame, now):
        try:
            matrix = fit(frame)
        except ValueError as exc:
            self.since = None
            self.valid = False
            self.reason = str(exc)
            return
        anchors = np.float32([[[154, 210], [154, 510], [1052, 210], [1052, 510]]])
        if self.since is None or np.max(abs(cv.transform(anchors, matrix - self.matrix))) > 3:
            self.matrix, self.since = matrix, now
        else:
            self.matrix = 0.85 * self.matrix + 0.15 * matrix
        self.valid = now - self.since >= 0.55
        self.reason = "Waiting for a stable table and tape fit"

    def warp(self, frame, grid):
        coords = grid if self.matrix is None else cv.transform(grid, self.matrix)
        return cv.remap(frame, coords, None, cv.INTER_LINEAR)


def tape_offsets(mask):
    """Median center error of visible 20 mm strips. Ignore intersections and occlusions."""
    offsets = {}
    for key, (d0, d1, l0, l1) in phone.TAPES.items():
        rail = key in "AB"
        # All rails are measured over the same clear opening.
        along = np.arange(175, 326) if rail else np.arange(-74, 79)
        across = np.arange(-28, 29)
        depth = along if rail else (d0 + d1) / 2 + across
        left = (l0 + l1) / 2 + across if rail else along
        y = np.rint(phone.CY - phone.SCALE * depth).astype(int)
        x = np.rint(phone.CX - phone.SCALE * left).astype(int)
        rows = mask[np.ix_(y, x)]
        if not rail:
            rows = rows.T
        jumps = np.diff(rows.astype(np.int8), axis=1)
        start = np.argmax(jumps == 1, axis=1)
        end = np.argmax(jumps == -1, axis=1)
        visible = (np.count_nonzero(jumps, axis=1) == 2) & (np.abs(end - start - 20) <= 4)
        if visible.sum() >= 45:
            centers = across[start[visible]] + (end[visible] - start[visible] + 1) / 2
            offsets[key] = (float(np.median(centers)), float(np.percentile(abs(centers), 90)))
    return offsets


def matches_tape(offsets):
    # Three distinct strips ensure both axes are observed, even with one hidden bar.
    if len(offsets) < 3 or any(abs(mid) > 3 for mid, _ in offsets.values()):
        return False
    clean = {key for key, (_, p90) in offsets.items() if p90 <= 5}
    # With all four medians aligned, a locally obscured crossbar may have
    # outliers. Both rails and the opposite crossbar still constrain the pose.
    return clean == offsets.keys() or ({"A", "B"} <= clean and bool(clean & {"C", "D"}))


def remap_front(frame, grid):
    """Match the simulated table fill (RGB 187, 179, 168) in OpenCV BGR order."""
    return cv.remap(frame, grid, None, cv.INTER_LINEAR,
                    borderMode=cv.BORDER_CONSTANT, borderValue=(168, 179, 187))


class ShelfTape:
    """Estimate the phone's startup crop at the known, rotated shelf pose."""

    def __init__(self, calibration=None):
        self.calibration = phone.shelf_calibration() if calibration is None else calibration
        self.floor = phone.plane_map(0, self.calibration)
        self.center = np.asarray(self.calibration["raw_K"], np.float32)[:2, 2].copy()
        self.zoom = 1.0
        self.registered = self.floor
        self.locked = False
        self.valid = False
        self.since = None
        self.offsets = {}
        self.reason = "Waiting for iPhone frames"

    def adjusted(self, grid):
        if self.zoom == 1.0:
            return grid
        return (grid - self.center) * np.float32(self.zoom) + self.center

    @staticmethod
    def measure(frame, grid):
        board = cv.remap(frame, grid, None, cv.INTER_LINEAR)
        return tape_offsets(phone.dark_mask(board))

    def update(self, frame, now):
        if frame.shape != (720, 1280, 3):
            raise ValueError("Expected the regular landscape 1280 by 720 iPhone feed")
        self.offsets = self.measure(frame, self.registered)
        if not matches_tape(self.offsets) and not self.locked:
            # A and B have surveyed centers at +95 and -91 mm. The small
            # startup zoom is about the lens center. Never fit a free warp.
            raw = self.measure(frame, self.floor) if self.zoom != 1.0 else self.offsets
            if "A" in raw and "B" in raw:
                ratio = 1 + (raw["A"][0] - raw["B"][0]) / 186
                if 0.94 <= ratio <= 1.06:
                    self.zoom = ratio
                    self.registered = self.adjusted(self.floor)
                    self.offsets = self.measure(frame, self.registered)
                    self.since = None
        if not matches_tape(self.offsets):
            self.valid = False
            self.since = None
            self.reason = f"Check the phone position and fixed tape. Strip errors in mm {self.offsets}"
            return
        if self.since is None:
            self.since = now
        self.valid = now - self.since >= 0.55
        if self.valid:
            self.locked = True
        self.reason = "Waiting for a stable tape view"

    def warp(self, frame, grid):
        grid = self.adjusted(grid)
        if grid.shape[:2] == (480, 640) and frame.ndim == 3:
            return remap_front(frame, grid)
        return cv.remap(frame, grid, None, cv.INTER_LINEAR)
