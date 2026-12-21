"""Local SO-101 setup guide. No robot interface. Uses only OpenCV, NumPy and FFmpeg on macOS."""
import argparse
import json
import math
import shutil
import subprocess
import sys
import threading
import time
from dataclasses import dataclass
from pathlib import Path

import cv2 as cv
import numpy as np

# The 1280x720 shelf fit from 15 Dec 2026. Preserve full precision in the standalone file.
CAL = {
    "raw_K": [[991.7339799789972, 0, 639.5593610449625], [0, 981.9663123670238, 355.0470166772013], [0, 0, 1]],
    "raw_distortion_k1_k2_p1_p2_k3": [-0.009629722766612942, 0, 0, 0, 0],
    "camera_to_table_sapien_m": [
        [-.03044990413350913, .0017685906809646575, -.9995347294743008, .3469059873404348],
        [.007982019044718323, -.9999661179959533, -.0020125188379692873, -.000481896094124062],
        [-.9995044225566138, -.008039586252204288, .030434755505236284, .6548360745137575],
        [0, 0, 0, 1]],
}
SIZE, SCALE, CX, CY = 768, 1.7, 384, 684
TITLE = "SO-101   /   Table alignment"
# Table coordinates (depth from chair edge, left of base), millimetres.
TAPES = {"A": (0, 352, 85, 105), "B": (148, 352, -101, -81),
         "C": (148, 168, -81, 85), "D": (332, 352, -81, 85)}
NAMES = {"A": "Left rail", "B": "Right rail", "C": "Near bar", "D": "Far bar"}
CUTS = {"A": 352, "B": 204, "C": 166, "D": 166}
CUBES = {"Lift": {"red": (250, 2)}, "Stack": {"red": (250, 45), "green": (250, -45)}, "Tape": {}}
# Approximate outer ground contour of base_so101_v2.stl, in the same frame.
BASE = [(0, 42.5), (37, 55.5), (46, 55.5), (87, 32.5), (87, -32.5),
        (46, -55.5), (37, -55.5), (0, -42.5)]
# BGR display colors. Orange = target, cyan = measurement, green = passed.
DARK, TEXT, MUTED = (35, 29, 22), (249, 246, 239), (193, 180, 161)
ORANGE, GREEN, CYAN, WHITE = (36, 167, 255), (128, 233, 54), (255, 215, 72), (255, 255, 255)
PINK = (186, 98, 255)


def shelf_calibration():
    """Active home phone. Keep CAL unchanged for the original alignment fixtures."""
    path = Path(__file__).resolve().parents[1] / "configs" / "mt01_home_front.json"
    cal = json.loads(path.read_text())
    if cal["size"] != [1280, 720]:
        raise ValueError("The home iPhone requires its calibrated 1280 by 720 feed.")
    return cal


def point(depth, left):
    return round(CX - SCALE * left), round(CY - SCALE * depth)


def table_xy(x, y):
    return (CY - y) / SCALE, (CX - x) / SCALE


def project(points, cal=CAL):
    """Table xyz in mm -> original iPhone pixels, with lens distortion."""
    t = np.asarray(cal["camera_to_table_sapien_m"])
    local = np.einsum("ij,jk->ik", np.asarray(points, float) / 1000 - t[:3, 3], t[:3, :3])
    raw = local[:, [2, 1, 0]] * [-1, 1, 1]
    return cv.projectPoints(raw, np.zeros(3), np.zeros(3), np.asarray(cal["raw_K"], float),
                            np.asarray(cal["raw_distortion_k1_k2_p1_p2_k3"], float))[0][:, 0]


def plane_map(z, cal=CAL):
    v, u = np.indices((SIZE, SIZE), dtype=np.float32)
    xyz = np.stack(((CY - v) / SCALE, (CX - u) / SCALE, np.full_like(u, z)), axis=-1)
    return project(xyz.reshape(-1, 3), cal).reshape(SIZE, SIZE, 2).astype(np.float32)


def edge_pair(frame):
    """Find both long edges. Require support in several bands even with the arm installed."""
    if frame.shape != (720, 1280, 3):
        raise ValueError(f"Expected 1280x720 in landscape, received {frame.shape[1]}x{frame.shape[0]}")
    gray = cv.cvtColor(frame, cv.COLOR_BGR2GRAY)
    # The near edge gets brighter toward the desk. The far edge gets darker.
    edges = []
    for expected, slope, sign in ((154., -.00593, 1), (1052.3, -.00695, -1)):
        lo = int(expected) - 42
        band = cv.GaussianBlur(gray[:, lo:lo + 84], (5, 5), 1).astype(np.float32)
        grad = sign * (band[:, 3:] - band[:, :-3])
        peaks = grad.argmax(1)
        good = grad.max(1) > 12
        y = np.arange(720) - 359.5
        x = peaks + (lo + 1.5)
        flattened = x - slope * y
        bins = np.bincount(np.round(flattened[good]).astype(int), minlength=1280)
        center = int(np.convolve(bins, np.ones(5), "same").argmax())
        ok = good & (np.abs(flattened - center) < 3.4)
        if ok.sum() < 195 or np.ptp(y[ok]) < 360 or np.count_nonzero(ok.reshape(8, 90).sum(1) >= 24) < 4:
            return None
        fit = np.polyfit(y[ok], x[ok], 1)
        if abs(fit[0] - slope) > .0055:
            return None
        edges.append(fit[1])
    left, right = edges
    zoom = (right - left) / (1052.3 - 154.)
    shift = left - 154. * zoom
    if not (.966 < zoom < 1.034 and abs(shift + 639.5 * (zoom - 1)) < 9):
        return None
    return np.array([zoom, shift])


class Registration:
    """The shelf pose stays fixed. Allow only small feed zoom changes about mid-height."""
    def __init__(self):
        self.params = None
        self.since = None
        self.valid = False

    def update(self, frame, now):
        match = edge_pair(frame)
        self.valid = False
        if match is None:
            self.since = None
            return
        if self.since is None or abs(match[0] - self.params[0]) > .004 or abs(match[1] - self.params[1]) > 3:
            self.params = match
            self.since = now
        else:
            self.params = self.params * .85 + match * .15
        self.valid = now - self.since >= .55

    def warp(self, frame, grid):
        zoom, dx = self.params if self.params is not None else (1., 0.)
        # This is the camera's small stabilization crop, not a free homography.
        m = grid * np.float32(zoom)
        m[:, :, 0] += dx
        m[:, :, 1] += 359.5 * (1 - zoom)
        return cv.remap(frame, m, None, cv.INTER_LINEAR)


@dataclass
class Check:
    ok: bool
    note: str
    polygon: object = None
    detail: str = ""
    issues: tuple = ()


def dark_mask(board):
    # Reject saturated colors and require contrast to the actual white work surface.
    central = board[80:640, 130:640]
    level = float(np.percentile(cv.cvtColor(central, cv.COLOR_BGR2GRAY)[::6, ::6], 78))
    gray = cv.cvtColor(board, cv.COLOR_BGR2GRAY)
    b, g, r = cv.split(board)
    spread = cv.subtract(cv.max(b, cv.max(r, g)), cv.min(b, cv.min(r, g)))
    black = (gray < np.clip(.55 * level, 42, 116)) & (spread < 48)
    return cv.morphologyEx(black.astype(np.uint8), cv.MORPH_CLOSE, np.ones((3, 3), np.uint8))


def strip_check(mask, key):
    """Sample perpendicular profiles at 1 mm spacing. Check both edges and full length."""
    d0, d1, l0, l1 = TAPES[key]
    rail = key in "AB"
    start, end = (d0, d1) if rail else (l0, l1)
    center = (l0 + l1) / 2 if rail else (d0 + d1) / 2
    def problem(note, locations):
        """Mark the failed spans along the strip. A gap and a cover can look identical."""
        coords = np.asarray(locations)
        if not len(coords):
            return Check(False, note)
        def pixel(t):
            return point(t, center) if rail else point(center, t)
        groups = np.split(coords, np.flatnonzero(np.diff(coords) > 3) + 1)
        return Check(False, note, issues=tuple((pixel(g[0]), pixel(g[-1])) for g in groups))

    along = np.arange(start, end + 1)
    across = np.arange(-25, 26)
    p = np.rint(CY - SCALE * (along if rail else center + across)).astype(int)
    q = np.rint(CX - SCALE * (center + across if rail else along)).astype(int)
    profiles = mask[np.ix_(p, q)]
    if not rail:
        profiles = profiles.T
    # Ignore intersections with crossbars only while measuring the rail width.
    use = (along >= start + 4) & (along <= end - 4)
    if rail:
        for a, b in ((148, 168), (332, 352)):
            use &= (along < a - 2) | (along > b + 2)
    rows = profiles[use]
    inside = profiles[:, 20:31].mean(1)
    filled = inside[2:-2] > .8
    coverage = filled.mean()
    if coverage < .15:
        return Check(False, "Place strip")
    hole = np.any(np.convolve((~filled).astype(int), np.ones(4), "valid") >= 4)
    if coverage < .97 or hole or not np.all(filled[:2]) or not np.all(filled[-2:]):
        note = "Check strip end" if coverage >= .97 and not hole else f"Covered or gap   {coverage:.1%}"
        return problem(note, along[2:-2][~filled])
    # Locate transitions of the run intersecting the expected strip center.
    lower = -np.argmax(rows[:, 25::-1] == 0, axis=1) + .5
    upper = np.argmax(rows[:, 25:] == 0, axis=1) - .5
    offset = (lower + upper) / 2
    width = upper - lower
    at_edge = (np.abs(lower + 10) <= 3.) & (np.abs(upper - 10) <= 3.)
    good = at_edge & (abs(width - 20) <= 3.0)
    if good.mean() < .94:
        # If a cable joins the strip to a dark object, argmax can't see an
        # edge. Never infer a sideways adjustment from those clipped profiles.
        bounded = (rows[:, 25] > 0) & (rows[:, :26] == 0).any(1) & (rows[:, 25:] == 0).any(1)
        bad = along[use][~good]
        if bounded.mean() < .94 or (good.mean() >= .65 and (width > 24).any()):
            return problem("Clear or check edge", bad)
        correction = -np.median(offset[bounded])
        if abs(correction) >= 2.0 and (abs(width[bounded] - 20) <= 3).mean() >= .85:
            direction = ("left" if correction > 0 else "right") if rail else ("away" if correction > 0 else "nearer")
            return problem(f"Move {abs(correction):.0f} mm {direction}", bad)
        return problem("Check width / angle", bad)
    if rail:
        # A starts at the table edge. C and D end against the two rails.
        tests = [end + 5] + ([start - 5] if start else [])
        for depth in tests:
            x, y = point(depth, center)
            if mask[y - 1:y + 2, x - 8:x + 9].mean() > .55:
                return problem("Check end / cover", [depth])
    return Check(True, "Aligned")


def cube_check(board, color, target):
    """Estimate a 29 mm block's center and yaw on the mid-height plane."""
    b, g, r = (x.astype(np.int16) for x in cv.split(board))
    if color == "red":
        mask = (r - np.maximum(g, b) > np.maximum(35, r * .34)) & (r > 65)
    else:
        mask = (g - np.maximum(r, b) > np.maximum(16, g * .20)) & (g > 48)
    mask = cv.morphologyEx(mask.astype(np.uint8), cv.MORPH_CLOSE, np.ones((5, 5), np.uint8))
    contours = cv.findContours(mask, cv.RETR_EXTERNAL, cv.CHAIN_APPROX_SIMPLE)[0]
    candidates = []
    for contour in contours:
        area = cv.contourArea(contour) / SCALE**2
        if not 540 < area < 1370:
            continue
        rect = cv.minAreaRect(contour)
        sides = np.array(rect[1]) / SCALE
        if sides.min() < 23 or sides.max() > 40 or area / np.prod(sides) < .75:
            continue
        center = np.array(table_xy(*rect[0]))
        yaw = (rect[2] + 45) % 90 - 45
        delta = np.asarray(target) - center
        candidates.append((np.linalg.norm(delta), delta, yaw, cv.boxPoints(rect).round().astype(np.int32)))
    if not candidates:
        return Check(False, "Find " + color + " cube")
    distance, (dd, dl), yaw, polygon = min(candidates, key=lambda x: x[0])
    turn = f"Turn {abs(yaw):.0f} deg " + ("CCW" if yaw > 0 else "CW") if abs(yaw) > 7 else "Angle OK"
    if distance <= 5 and abs(yaw) <= 7:
        return Check(True, "Aligned", polygon, f"{distance:.0f} mm offset  /  {abs(yaw):.0f} deg")
    moves = []
    if abs(dl) >= 1.5:
        moves.append(f"{abs(dl):.0f} mm {'left' if dl > 0 else 'right'}")
    if abs(dd) >= 1.5:
        moves.append(f"{abs(dd):.0f} mm {'away' if dd > 0 else 'nearer'}")
    return Check(False, ", ".join(moves) if moves else "Center OK", polygon, turn)


def base_check(clicks):
    """Check user-identified rear foot endpoints, independent of click order."""
    if len(clicks) < 2:
        return Check(False, "Click both rear foot corners" if not clicks else "Click the other corner")
    a, b = sorted([np.array(table_xy(*p)) for p in clicks], key=lambda v: v[1])
    center = (a + b) / 2
    span = np.linalg.norm(a - b)
    angle = math.degrees(math.atan2(b[0] - a[0], b[1] - a[1]))
    if abs(span - 85) > 9:
        return Check(False, f"Check corners ({span:.0f} mm apart)")
    ok = np.linalg.norm(center) <= 4 and abs(angle) <= 3
    return Check(ok, "Marks aligned" if ok else "Recenter or square base",
                 detail=f"{np.linalg.norm(center):.0f} mm offset  /  {abs(angle):.1f} deg")


def text(im, s, x, y, color=TEXT, scale=.52, weight=1, max_width=None, center=False):
    width = cv.getTextSize(s, cv.FONT_HERSHEY_SIMPLEX, scale, weight)[0][0]
    if max_width and width > max_width:
        scale *= max_width / width
        width = max_width
    cv.putText(im, s, (int(x - width / 2 if center else x), int(y)), cv.FONT_HERSHEY_SIMPLEX,
               scale, color, weight, cv.LINE_AA)


def outline(im, pts, color, thickness=2, closed=True):
    points = [np.asarray(pts, dtype=np.int32)]
    cv.polylines(im, points, closed, DARK, thickness + 2, cv.LINE_AA)
    cv.polylines(im, points, closed, color, thickness, cv.LINE_AA)


def tag(im, s, x, y, color):
    w = cv.getTextSize(s, cv.FONT_HERSHEY_SIMPLEX, .50, 1)[0][0] // 2 + 10
    x = max(w + 2, min(im.shape[1] - w - 2, int(x)))
    cv.rectangle(im, (x - w, y - 14), (x + w, y + 13), DARK, -1)
    text(im, s, x, y + 5, color, .50, center=True)


class Guide:
    def __init__(self, cal=CAL, mode="Lift"):
        self.mode = mode
        self.floor = plane_map(0, cal)
        # Contours include the visible side walls. Their centers lie near mid-height.
        self.middle = plane_map(14.5, cal)
        self.eye = np.array(cal["camera_to_table_sapien_m"])[:3, 3] * 1000
        self.reg = Registration()
        self.since = {}
        self.clicks = []
        self.show = True
        self.show_arm = False
        ref = Path(__file__).resolve().parents[1] / "output" / "so101-arm-reference.png"
        self.arm_ref = cv.imread(str(ref)) if ref.is_file() else None
        if self.arm_ref is not None:
            self.arm_ref = cv.resize(self.arm_ref, (SIZE + 365, 613), interpolation=cv.INTER_AREA)
        self.last = None
        self.results = {}
        self.passed = {}

    def on_click(self, event, x, y, flags, param):
        if event == cv.EVENT_RBUTTONDOWN:
            self.clicks.clear()
        if event != cv.EVENT_LBUTTONDOWN or not self.reg.valid or self.show_arm:
            return
        if abs(x - CX) <= 165 and abs(y - CY) <= 70:
            if len(self.clicks) >= 2:
                self.clicks.clear()
            self.clicks.append((x, y))
            self.since.pop("Base", None)

    def invalidate(self):
        self.clicks.clear()
        self.since.clear()
        self.reg.since = None
        self.reg.valid = False

    def elevated(self, xy, z):
        coords = np.array(xy, float)
        corrected = coords + (coords - self.eye[:2]) * (z / (self.eye[2] - z))
        return point(*corrected)

    def update(self, frame, now):
        if self.last is not None and now - self.last > .6:
            self.invalidate()
        self.last = now
        self.reg.update(frame, now)
        floor = self.reg.warp(frame, self.floor)
        if not self.reg.valid:
            self.clicks.clear()
            self.since.clear()
        mask = dark_mask(floor)
        results = {k: strip_check(mask, k) for k in TAPES}
        if CUBES[self.mode]:
            middle = self.reg.warp(frame, self.middle)
            for name, target in CUBES[self.mode].items():
                results[name] = cube_check(middle, name, target)
        results["Base"] = base_check(self.clicks)
        self.results = results
        self.passed = {}
        for name, check in results.items():
            if check.ok and self.reg.valid:
                self.since.setdefault(name, now)
            else:
                self.since.pop(name, None)
            self.passed[name] = name in self.since and now - self.since[name] >= .4
        if self.show:
            self.draw(floor)
        return self.panel(floor)

    def color(self, key):
        return GREEN if self.passed.get(key) else ORANGE

    def draw(self, im):
        # All drawing occurs after analysis, on the separate display copy.
        for y in range(24, CY, 21):
            outline(im, [(CX, y), (CX, y + 9)], CYAN, 1, False)
        outline(im, [(19, CY), (SIZE - 19, CY)], CYAN, 1, False)
        for k, (a, b, l, r) in TAPES.items():
            pts = [point(a, l), point(a, r), point(b, r), point(b, l)]
            col = self.color(k)
            outline(im, pts, col)
            if self.reg.valid:
                for first, last in self.results[k].issues:
                    cv.line(im, first, last, DARK, 8, cv.LINE_AA)
                    cv.line(im, first, last, PINK, 5, cv.LINE_AA)
            x, y = point((a + b) / 2, (l + r) / 2)
            if k in "AB":
                x += -49 if k == "A" else 49
            else:
                y += 37 if k == "C" else -37
            tag(im, f"{k}  {CUTS[k]}", x, y, col)
        for name, target in CUBES[self.mode].items():
            check = self.results[name]
            if check.polygon is not None and not self.passed[name]:
                poly = [self.elevated(table_xy(*p), 14.5) for p in check.polygon]
                outline(im, poly, CYAN, 1)
            col = self.color(name)
            corners = [self.elevated((target[0] + a, target[1] + b), 29)
                       for a, b in ((-14.5, -14.5), (-14.5, 14.5), (14.5, 14.5), (14.5, -14.5))]
            outline(im, corners, col)
            x, y = self.elevated(target, 29)
            cv.drawMarker(im, (x, y), DARK, cv.MARKER_CROSS, 16, 4, cv.LINE_AA)
            cv.drawMarker(im, (x, y), col, cv.MARKER_CROSS, 16, 2, cv.LINE_AA)
            tag(im, name.upper(), x, y - 47, col)
        col = self.color("Base")
        outline(im, [point(*p) for p in BASE], col)
        for l in (-42.5, 42.5):
            corner = point(0, l)
            cv.circle(im, corner, 8, DARK, 4, cv.LINE_AA)
            cv.circle(im, corner, 8, col, 2, cv.LINE_AA)
        for click in self.clicks:
            cv.circle(im, click, 5, WHITE, -1, cv.LINE_AA)
            cv.circle(im, click, 5, DARK, 1, cv.LINE_AA)
        for color, thickness in ((DARK, 5), (col, 2)):
            cv.arrowedLine(im, point(50, 0), point(112, 0), color, thickness, cv.LINE_AA, tipLength=.14)
        tag(im, "ARM BASE", CX, CY - 49, col)
        tag(im, "CHAIR EDGE   /   YOU", CX, CY + 41, WHITE)
        tag(im, "YOUR LEFT", 79, CY + 41, WHITE)
        tag(im, "YOUR RIGHT", SIZE - 79, CY + 41, WHITE)
        if not self.reg.valid:
            tag(im, "CHECK CAMERA   /   Guides unverified", CX, 36, ORANGE)

    def panel(self, board):
        im = np.full((SIZE, SIZE + 365, 3), DARK, np.uint8)
        if self.show_arm and self.arm_ref is not None:
            im[71:684] = self.arm_ref
            text(im, "SO-101    /    Wrist camera and gripper", 26, 44, TEXT, .76, 2)
            text(im, "H   Return to table       Q   Quit", 27, 733, WHITE, .61)
            text(im, "Live camera still connected", 805, 733, MUTED, .56)
            return im
        im[:, :SIZE] = board
        px = SIZE + 22
        def put(s, y, color=TEXT, size=.52, bold=1):
            text(im, s, px, y, color, size, bold, 325)
        def rule(y):
            cv.line(im, (px, y), (SIZE + 343, y), (89, 77, 65), 1)
        put("SO-101    /    " + self.mode.upper(), 39, TEXT, .78, 2)
        valid = self.reg.valid
        status = "Camera aligned" if valid else ("Waiting for a stable view" if self.reg.since is not None
                                                else "Check camera alignment")
        put(status, 70, GREEN if valid else ORANGE, .57)
        rule(89)
        count = sum(self.passed[k] for k in TAPES)
        summary = f"{count}/4 aligned" if valid else "Paused"
        put(f"01   TAPE    /    {summary}", 117, GREEN if count == 4 else TEXT, .55, 2)
        for i, key in enumerate(TAPES):
            y = 152 + i * 36
            col = self.color(key)
            text(im, key, px, y, col, .57, 2)
            text(im, NAMES[key], px + 26, y, TEXT, .48)
            text(im, self.results[key].note if valid else "Paused", px + 122, y, col, .48, max_width=196)
        rule(283)
        put("02   CUBES    /    parallel to tape", 313, MUTED)
        if self.mode == "Tape":
            put("Press 1 for Lift or 2 for Stack.", 350)
            if valid and count == 4:
                put("All four strips verified.", 391, GREEN, .60, 2)
                put("Base and cubes are separate checks.", 418, MUTED, .47)
            elif valid:
                put("Clear cables, hands and gripper.", 390)
                put("Check uncovered gaps and tape ends.", 418, MUTED, .47)
        for i, name in enumerate(CUBES[self.mode]):
            y = 347 + i * 55
            r = self.results[name]
            col = self.color(name)
            text(im, name.title(), px, y, TEXT, .51, 1)
            text(im, r.note if valid else "Paused", px + 70, y, col, .52, max_width=249)
            if valid:
                text(im, r.detail, px + 70, y + 21, MUTED, .45)
        rule(443)
        put("03   ARM BASE    /    click to check", 472, MUTED)
        base = self.results["Base"]
        put(base.note if valid else "Wait for table alignment", 505, self.color("Base"), .56)
        put(base.detail or "Use the rear corners at table level.", 532, TEXT, .48)
        put("Point the arm into the opening.", 557, MUTED, .48)
        put("Fixed finger on left in wrist feed.", 580, MUTED, .48)
        rule(604)
        put("1  Lift       2  Stack       3  Tape", 636, TEXT, .54)
        put("B  Clear base marks      Q  Quit", 665, TEXT)
        put("Space  Guides      H  Arm view" if self.arm_ref is not None else "Space  Toggle guides", 694, TEXT)
        put("Orange = target   /   Green = aligned", 731, MUTED, .46)
        put("Pink = clear or check this section", 752, PINK, .46)
        return im


def ffmpeg():
    exe = shutil.which("ffmpeg") or next((p for p in ("/opt/homebrew/bin/ffmpeg", "/usr/local/bin/ffmpeg")
                                        if Path(p).is_file()), None)
    if not exe:
        raise RuntimeError("FFmpeg is missing. Install it with brew install ffmpeg.")
    return exe


def cameras():
    listing = subprocess.run([ffmpeg(), "-hide_banner", "-f", "avfoundation", "-list_devices",
                              "true", "-i", ""], capture_output=True, text=True, timeout=15, check=False)
    section = listing.stderr.partition("AVFoundation video devices:")[2].partition("AVFoundation audio devices:")[0]
    return [s.split("] ", 2)[-1].strip() for s in section.splitlines() if "] [" in s and "] Capture screen" not in s]


class LocalVideo:
    """One local video-only stream with a single-slot buffer to avoid growing latency."""
    def __init__(self, device, width, height, pixel_format, *, single_thread_output=False):
        self.shape = (height, width, 3)
        # The Mac rawvideo encoder can queue a frame even with a one-slot reader.
        # Scope the thread setting to the output, leaving the camera input alone.
        output = ["-threads:v", "1"] if single_thread_output else []
        args = [ffmpeg(), "-hide_banner", "-loglevel", "error", "-nostdin", "-f", "avfoundation",
                "-framerate", "30", "-video_size", f"{width}x{height}", "-pixel_format", pixel_format,
                "-i", device + ":none", "-an", "-pix_fmt", "bgr24", *output, "-f", "rawvideo", "pipe:1"]
        self.process = subprocess.Popen(args, stdout=subprocess.PIPE)
        self.latest = None
        self.thread = threading.Thread(target=self.read, daemon=True)
        self.thread.start()

    def read(self):
        size = math.prod(self.shape)
        while True:
            data = self.process.stdout.read(size)
            if len(data) != size:
                return
            self.latest = time.monotonic(), np.frombuffer(data, np.uint8).reshape(self.shape)

    def close(self):
        if self.process.poll() is None:
            self.process.terminate()
            try:
                self.process.wait(timeout=2)
            except subprocess.TimeoutExpired:
                self.process.kill()
                self.process.wait()
        self.thread.join(timeout=2)
        self.process.stdout.close()


class IPhone(LocalVideo):
    def __init__(self, device):
        available = cameras()
        if device not in available or "iphone" not in device.lower() or "desk view" in device.lower():
            raise RuntimeError(f"Cannot find regular iPhone camera {device!r}. Available video devices: {available}. "
                               "Close QuickTime's preview and check Continuity Camera or use --device.")
        super().__init__(device, 1280, 720, "nv12")


def report(guide):
    if isinstance(guide.reg, Registration):
        print("Table edges:", "aligned" if guide.reg.valid else "UNVERIFIED",
              "zoom, horizontal offset:", guide.reg.params, flush=True)
    else:
        print("Fixed tape:", "registered" if guide.reg.valid else guide.reg.reason, flush=True)
    for k, result in guide.results.items():
        print(k, "OK" if guide.passed.get(k) else "check", result.note, result.detail, flush=True)


def run(args):
    cal = json.loads(args.calibration.read_text()) if args.calibration else CAL
    if args.fixed_tape:
        cal = shelf_calibration()
    guide = Guide(cal, args.mode)
    if args.fixed_tape:
        if __package__:
            from .phone_reseat import ShelfTape
        else:
            from phone_reseat import ShelfTape
        guide.reg = ShelfTape(cal)
    if args.image:
        image = cv.imread(str(args.image))
        if image is None:
            raise ValueError(f"Cannot load {args.image}")
        # This is explicitly a still approximation. It has no temporal stability evidence.
        for stamp in (0., .3, .56, .8, 1.01):
            display = guide.update(image, stamp)
        tag(display, "STILL IMAGE", 87, 30, WHITE)
        report(guide)
        if not cv.imwrite(str(args.out), display):
            raise OSError(args.out)
        return
    camera = IPhone(args.device)
    try:
        if not args.check_live:
            cv.namedWindow(TITLE, cv.WINDOW_AUTOSIZE)
            cv.setMouseCallback(TITLE, guide.on_click)
        start = time.monotonic()
        last = start
        previous = None
        last_report = None
        messages = 0
        while True:
            latest = camera.latest
            now = time.monotonic()
            if now - last > (18 if previous is None else 5) or not camera.thread.is_alive():
                raise RuntimeError("iPhone feed unavailable. Close other camera previews, unlock and reconnect "
                                   "the iPhone if necessary, then lock it and retry with Camera access allowed.")
            if latest is not None and latest[0] != previous and now - latest[0] < .6:
                previous, frame = latest
                last = previous
                display = guide.update(frame, last)
                if last_report is None or (now - last_report >= 2 and (args.check_live or messages < 3)):
                    report(guide)
                    last_report = now
                    messages += 1
                if args.check_live and messages >= 3:
                    return
            elif previous is None or now - last > .6:
                guide.invalidate()
                display = np.full((SIZE, SIZE + 365, 3), DARK, np.uint8)
                tag(display, "Waiting for iPhone camera ...", (SIZE + 365) // 2, SIZE // 2, WHITE)
            if args.check_live:
                time.sleep(.005)
                continue
            cv.imshow(TITLE, display)
            key = cv.waitKey(8) & 255
            if key in (27, ord("q"), ord("Q")) or cv.getWindowProperty(TITLE, cv.WND_PROP_VISIBLE) < 1:
                return
            if key in (49, 50, 51):
                guide.mode = ("Lift", "Stack", "Tape")[key - 49]
                for k in ("red", "green"):
                    guide.since.pop(k, None)
            elif key in (ord("b"), ord("B")):
                guide.clicks.clear()
                guide.since.pop("Base", None)
            elif key in (ord("h"), ord("H")) and guide.arm_ref is not None:
                guide.show_arm = not guide.show_arm
            elif key == 32:
                guide.show = not guide.show
    finally:
        camera.close()
        if not args.check_live:
            cv.destroyAllWindows()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--device", default="iPhone Camera", help="Exact regular iPhone video device name")
    parser.add_argument("--calibration", type=Path, help="Override the built-in shelf calibration with its JSON")
    parser.add_argument("--mode", choices=CUBES, default="Lift")
    parser.add_argument("--fixed-tape", action="store_true",
                        help="Check the side-mounted iPhone using the measured tape rails")
    group = parser.add_mutually_exclusive_group()
    group.add_argument("--list", action="store_true", help="List video device names without streaming")
    group.add_argument("--check-live", action="store_true", help="Print alignment checks for four seconds then close")
    group.add_argument("--image", type=Path, help="Offline check on a saved 1280x720 landscape frame")
    parser.add_argument("--out", type=Path, help="Output PNG for the offline image check only")
    args = parser.parse_args()
    if args.fixed_tape and args.calibration:
        parser.error("--fixed-tape uses the current home shelf calibration")
    if bool(args.out) != bool(args.image):
        parser.error("--image and --out are used together for an offline check")
    if args.out and args.out.resolve() == args.image.resolve():
        parser.error("Choose an output path different from the source image")
    cv.setNumThreads(3)
    if args.list:
        print(*cameras(), sep="\n")
        return
    run(args)


if __name__ == "__main__":
    try:
        main()
    except KeyboardInterrupt:
        pass
    except (OSError, ValueError, RuntimeError, subprocess.SubprocessError, cv.error) as error:
        sys.exit(f"Alignment stopped: {error}")
