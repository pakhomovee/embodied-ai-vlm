"""Local tabletop registration for the single-arm copy experiment."""
import argparse
import json
import time
from datetime import datetime
from pathlib import Path

import cv2 as cv
import numpy as np

from .home_copy_aim import Aim
from .align_iphone import BASE, CYAN, DARK, GREEN, MUTED, ORANGE, TEXT, IPhone, cameras, outline, text

TITLE = "SO-101   /   Home copy"
# Chair coordinates in mm, clockwise from near left. Fifth is a held-out check.
MARKS = [(90, 200), (410, 200), (410, -200), (90, -200), (250, 200)]
NAMES = ["near left", "far left", "far right", "near right", "middle left"]
SUPPLY = [(x, y) for y in (155, 95, -95, -155) for x in (185, 255)]
BUILD = (235, 0)
MODEL = (370, 0)
EDGE = 29
# Two 20 x 130 mm baselines behind the cube faces, outside contact areas.
BARS = [(270, 0), (405, 0)]
SIZE = (1280, 720)


def box(center, depth, width):
    x, y = center
    return [(x + a * depth / 2, y + b * width / 2)
            for a, b in [(-1, 1), (1, 1), (1, -1), (-1, -1)]]


def project(h, xy):
    return cv.perspectiveTransform(np.float32(xy).reshape(-1, 1, 2), h)[:, 0]


def squares(frame):
    gray = cv.cvtColor(frame, cv.COLOR_BGR2GRAY)
    # Local contrast keeps dark marks detectable under uneven shelf lighting.
    mask = cv.adaptiveThreshold(gray, 255, cv.ADAPTIVE_THRESH_MEAN_C,
                                cv.THRESH_BINARY_INV, 71, 32)
    centers = []
    for c in cv.findContours(mask, cv.RETR_EXTERNAL, cv.CHAIN_APPROX_SIMPLE)[0]:
        (u, v), (w, h), _ = cv.minAreaRect(c)
        if 11 <= min(w, h) and max(w, h) <= 68 and .72 < w / h < 1.4:
            if cv.contourArea(c) > .78 * w * h:
                centers.append((u, v))
    return np.float32(centers).reshape(-1, 2)


def ordered_marks(found):
    """The extra mark identifies the left side in an unmirrored feed."""
    if len(found) != 5:
        return None
    # The midpoint can be slightly outside the hull due to measurement noise.
    for i, middle in enumerate(found):
        corners = np.delete(found, i, axis=0)
        hull = cv.convexHull(corners, clockwise=False).reshape(-1, 2)
        if len(hull) != 4:
            continue
        distances = np.linalg.norm((hull + np.roll(hull, -1, axis=0))/2 - middle, axis=1)
        if distances.min() < 15:
            return np.vstack((np.roll(hull, -distances.argmin(), axis=0), middle))
    return None


def register(points):
    """Return plane fit, independent error, framing margin, local scale and advice."""
    p = np.float32(points)
    if not cv.isContourConvex(p[:4]) or cv.contourArea(p[:4], oriented=True) < 30000:
        raise ValueError("Check corner order or move closer")
    h = cv.getPerspectiveTransform(np.float32(MARKS[:4]), p[:4])
    error = np.linalg.norm(project(np.linalg.inv(h), p[4:])[0] - MARKS[4])
    border = project(h, box((250, 0), 340, 420))
    margin = min(border.min(), (SIZE - border).min())
    cube = project(h, box(BUILD, EDGE, EDGE))
    scale = np.linalg.norm(cube - np.roll(cube, 1, axis=0), axis=1).min()
    sides = np.linalg.norm(p[:4] - np.roll(p[:4], 1, axis=0), axis=1)
    if error > 4:
        advice = "Check mark 5, order and lens distortion"
    elif max(sides / np.roll(sides, 2)) > 1.10:
        advice = "Level phone or remeasure corners"
    elif margin < 24:
        advice = "Recenter or widen view"
    elif scale < 28:
        advice = "Low detail - try tighter framing"
    else:
        advice = "Plane checks OK"
    return h, error, margin, scale, advice


def save(root, frame, points, args):
    h, error, margin, scale, advice = register(points)
    folder = root / datetime.now().strftime("%Y%m%d-%H%M%S-%f")
    folder.mkdir(parents=True)
    data = dict(units="mm", axes="x away from chair, y left, z up, origin at chair edge on base centerline",
                size_px=SIZE, lens_label=args.lens, nominal_height_mm=args.height,
                mark_centers_xy=MARKS, mark_size=20, mark_centers_uv=np.asarray(points).tolist(),
                table_xy_to_raw_uv=h.tolist(), check_error_mm=float(error), margin_px=float(margin),
                cube_span_px=float(scale), framing=advice, cube_edge=EDGE,
                proposed_supply_xy=SUPPLY, copy_xy=BUILD, reference_xy=MODEL,
                tape_centers_xy=BARS, tape_depth_width=[20, 130])
    if not cv.imwrite(str(folder / "raw.png"), frame):
        raise OSError(folder)
    (folder / "layout.json").write_text(json.dumps(data, indent=2) + "\n")
    print(folder.resolve())
    return folder.name


def demo():
    frame = np.full((720, 1280, 3), (170, 197, 220), np.uint8)
    for x, y in MARKS:
        u, v = 640 - round(1.6*y), 360 - round(1.6*(x-250))
        cv.rectangle(frame, (u-16, v-16), (u+16, v+16), DARK, -1)
    return frame


class Guide:
    def __init__(self, depth=600):
        self.aim = Aim(depth)
        self.points = []
        self.frozen = None
        self.locked = False
        self.message = ""
        self.stage = 1

    def click(self, event, x, y, flags, param):
        if event == cv.EVENT_LBUTTONDOWN and self.frozen is not None and len(self.points) < 5:
            self.points.append((x, y))
        elif event == cv.EVENT_RBUTTONDOWN and self.frozen is not None and self.points:
            self.points.pop()

    def draw(self, frame, args):
        im = frame.copy()
        status = "LIVE   /   Aim straight down. Fit all five marks."
        info = "F   Freeze to click marks     R   Reset     Q   Quit"
        color = ORANGE
        self.ready = False
        self.auto = None
        if self.frozen is not None:
            status = "FROZEN   /   " + ("Click " + NAMES[len(self.points)] if len(self.points) < 5 else "Review")
            info = "Right click   Undo     R   Return to live     Q   Quit"
        if self.locked:
            status = "LIVE   /   Locked plane"
            info = "1   Tape    2   Cubes    3   Clear    4   Base    S   Save raw + JSON    R   Refit    Q   Quit"
        if not self.points and self.frozen is None:
            cv.drawMarker(im, (640, 360), TEXT, cv.MARKER_CROSS, 42, 2)
            found = squares(frame)
            for pt in found:
                cv.circle(im, tuple(pt.astype(int)), 22, GREEN, 2)
            self.auto = ordered_marks(found)
            if self.auto is not None:
                try:
                    h, err, margin, span, advice = register(self.auto)
                except ValueError:
                    self.auto = None
                else:
                    center = project(h, [(250, 0)])[0]
                    cv.arrowedLine(im, (640, 360), tuple(center.astype(int)), ORANGE, 2)
                    status = f"{advice}   /   margin {margin:.0f} px   cube ~{span:.0f} px   check {err:.1f} mm"
                    info = "A   Freeze detected marks for review     F   Click manually     Q   Quit"
                    if advice == "Plane checks OK":
                        color = GREEN
            if not args.demo:
                return self.aim.draw(frame, MARKS, found, box, project)
        if len(self.points) == 5:
            try:
                h, err, margin, span, advice = register(self.points)
            except ValueError as exc:
                status = str(exc)
            else:
                status += f"    {advice}    /    check {err:.1f} mm    margin {margin:.0f} px    cube ~{span:.0f} px"
                self.ready = advice == "Plane checks OK" or advice.startswith("Low detail")
                if self.locked:
                    found = squares(frame)
                    if not len(found) or (np.linalg.norm(found[:, None] - self.points, axis=2).min(axis=0) > 6).any():
                        status = "Marks missing or shifted - clear hands, check lighting or press R to refit"
                        self.ready = False
                elif self.ready:
                    info = "Enter   Lock and resume live     Right click   Undo     R   Refit     Q   Quit"
                if self.ready and advice == "Plane checks OK":
                    color = GREEN
                if self.stage != 3:
                    for m in MARKS:
                        outline(im, project(h, box(m, 20, 20)), color)
                    for m, label in zip(BARS, ["COPY", "MODEL"]):
                        outline(im, project(h, box(m, 20, 130)), ORANGE)
                        u, v = project(h, [m])[0]
                        text(im, label, u, v+5, DARK, weight=3, center=True)
                        text(im, label, u, v+5, TEXT, center=True)
                    if self.stage == 4 and self.ready:
                        outline(im, project(h, BASE), CYAN, 3)
                        for point in project(h, [BASE[0], BASE[-1]]):
                            cv.circle(im, tuple(point.astype(int)), 7, ORANGE, 3)
                        a, b = project(h, [(0,0), (205,0)]).astype(int)
                        cv.arrowedLine(im, tuple(a), tuple(b), CYAN, 3, cv.LINE_AA, tipLength=.09)
                        text(im, "BASE", a[0]-78, a[1]+6, DARK, .65, 4)
                        text(im, "BASE", a[0]-78, a[1]+6, CYAN, .65, 2)
                    if self.stage == 2:
                        for m in SUPPLY + [BUILD, MODEL]:
                            outline(im, project(h, box(m, EDGE, EDGE)), GREEN if m in SUPPLY else ORANGE)
        if not self.locked:
            for i, p in enumerate(self.points):
                cv.drawMarker(im, p, ORANGE, cv.MARKER_CROSS, 16, 2)
                text(im, str(i+1), p[0]+12, p[1]-10, DARK, .65, 2)
        # Keep the entire raw frame visible, including margins.
        canvas = cv.copyMakeBorder(im, 0, 100, 0, 0, cv.BORDER_CONSTANT, value=DARK)
        prefix = "DEMO" if args.demo else f"{args.lens} / {args.height:g} mm"
        text(canvas, prefix+"    "+status, 18, 745, color, .59, 1, 1240)
        text(canvas, info, 18, 775, TEXT, .57)
        hint = "20 mm squares | depth 90 + 410, left/right 200 | fifth at 250 left 200 | measure centers in mm"
        if self.locked:
            hint = "Orange bars: 130 x 20 mm. Squares show footprints only. Keep all five black marks visible."
        if self.locked and self.stage == 4:
            hint = "Power off. Rear foot corners at orange rings, flush to chair edge. Face along cyan arrow. Visual guide only."
        text(canvas, self.message or hint, 18, 804, MUTED)
        return canvas


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--device", default="iPhone Camera")
    parser.add_argument("--list", action="store_true")
    parser.add_argument("--demo", action="store_true")
    parser.add_argument("--lens", default="1x", help="Metadata only, does not change the feed")
    parser.add_argument("--height", type=float, default=600)
    parser.add_argument("--base", action="store_true", help="Resume latest saved marks for base placement")
    args = parser.parse_args()
    if args.list:
        print(cameras())
        return
    guide = Guide()
    if args.base and not args.demo:
        layouts = sorted(Path("runs/home-copy").glob("*/layout.json"))
        if not layouts:
            parser.error("No saved layout. Register marks first, then press 4.")
        data = json.loads(layouts[-1].read_text())
        guide.points = [tuple(p) for p in data["mark_centers_uv"]]
        guide.locked = True
        guide.stage = 4
        args.lens, args.height = data["lens_label"], data["nominal_height_mm"]
    camera = None if args.demo else IPhone(args.device)
    try:
        cv.namedWindow(TITLE, cv.WINDOW_NORMAL)
        cv.resizeWindow(TITLE, 1024, 656)
        cv.setMouseCallback(TITLE, guide.click)
        start = time.monotonic()
        while True:
            if guide.frozen is not None:
                frame = guide.frozen
            elif camera is None:
                frame = demo()
            elif camera.latest is None:
                if time.monotonic()-start > 12 or not camera.thread.is_alive():
                    raise RuntimeError("No iPhone frames. Close other camera previews and retry.")
                time.sleep(.03)
                continue
            else:
                stamp, frame = camera.latest
                if time.monotonic()-stamp > 2:
                    raise RuntimeError("iPhone feed stalled. Reconnect and refit.")
            cv.imshow(TITLE, guide.draw(frame, args))
            key = cv.waitKey(25) & 255
            if key in (27, ord("q")) or cv.getWindowProperty(TITLE, cv.WND_PROP_VISIBLE) < 1:
                break
            if key == ord("r"):
                guide = Guide(guide.aim.depth)
                cv.setMouseCallback(TITLE, guide.click)
            elif guide.frozen is None and not guide.locked and key in (*range(48,58), 8, 127, 10, 13, 32):
                guide.aim.key(key)
            elif key == ord("a") and guide.auto is not None:
                guide.points = [tuple(p) for p in np.rint(guide.auto).astype(int)]
                guide.frozen = frame
            elif key == ord("f") and not guide.locked:
                guide.frozen = frame
            elif key in (10, 13) and guide.ready and guide.frozen is not None:
                guide.locked = True
                guide.frozen = None
            elif guide.locked and key in b"1234":
                guide.stage = int(chr(key))
                guide.message = ""
            elif key == ord("s") and guide.locked and guide.ready and camera is not None:
                guide.message = "Saved runs/home-copy/" + save(Path("runs/home-copy"), frame, guide.points, args)
    finally:
        if camera:
            camera.close()
        cv.destroyAllWindows()


if __name__ == "__main__":
    main()
