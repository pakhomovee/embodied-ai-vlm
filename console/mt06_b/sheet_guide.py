"""Live placement over the accepted empty tape image, in native iPhone pixels."""

from dataclasses import dataclass

import cv2 as cv
import numpy as np

from . import calibrate as c

AMBER = (0, 183, 255)
GREEN = (65, 226, 77)
INK = (29, 24, 19)


@dataclass
class Placement:
    ready: bool
    message: str
    arrow: tuple | None = None


class SheetGuide:
    def __init__(self, camera, before, bar):
        self.camera, self.before, self.bar = camera, before, bar
        tape = self.edges(camera.prior)
        # Match the 10 x 7 printed area. The white paper margins can vary.
        pitch = c.checker_pitch(bar)
        corners = np.array([[-5, -3.5], [-5, 3.5], [5, 3.5], [5, -3.5]])
        grid = c.checker_center("right") + pitch * corners
        uv = camera.project(np.c_[tape, np.zeros(4)], camera.prior)
        mapping = cv.getPerspectiveTransform(
            c.square_corners("right").astype(np.float32), uv.astype(np.float32)
        )
        self.target = cv.perspectiveTransform(grid[None], mapping)[0]
        self.center = cv.perspectiveTransform(
            c.checker_center("right")[None, None], mapping
        )[0, 0]
        # The short edge nearest the base ends in two black cells.
        black = c.checker_center("right") + pitch * np.array([[-4.5, -3], [-4.5, 3]])
        self.black = cv.perspectiveTransform(black[None], mapping)[0]

    def matches(self, reference, current):
        # A fit can take longer than a camera frame. Invalidate its feedback
        # on visible movement in the grid, even while the next fit runs.
        if current.shape != reference.shape:
            return False
        x, y, w, h = cv.boundingRect(self.target.astype(np.float32))
        region = np.s_[max(y, 0) : y + h : 5, max(x, 0) : x + w : 5, 1]
        return (
            np.mean(cv.absdiff(reference[region], current[region]))
            < c.FRONT.preview_change
        )

    def edges(self, pose):
        return c.square_edges(
            self.before, pose, "right", project_fn=self.camera.project
        )

    def evaluate(self, bgr):
        f = self.camera
        try:
            pose, quality = c.fit_checker(
                cv.cvtColor(bgr, cv.COLOR_BGR2RGB),
                f.prior,
                "right",
                self.bar,
                project_fn=f.project,
                rays_fn=f.rays,
                height_mm=f.height,
            )
            rot, _, err, center, valid = c.square_alignment(self.edges(pose), "right")
        except (ValueError, cv.error, np.linalg.LinAlgError) as exc:
            return Placement(False, str(exc).splitlines()[0])
        if valid:
            return Placement(
                True,
                f"Grid aligned · {quality['visible_corners']}/54 corners. Secure the paper, clear your hands and click Capture sheet.",
            )
        delta = c.checker_center("right") - center
        if np.max(abs(delta)) > c.FRONT.center_mm:
            actual = f.project(np.r_[c.checker_center("right"), 0.0][None], pose)[0]
            dx, dy = self.center - actual
            direction = " ".join(
                word
                for val, word in (
                    (-dy, "up"),
                    (dy, "down"),
                    (-dx, "left"),
                    (dx, "right"),
                )
                if val > c.FRONT.arrow_px
            )
            return Placement(
                False,
                f"Slide the sheet {direction} about {np.linalg.norm(delta) / 10:.1f} cm in the iPhone view.",
                (actual, self.center),
            )
        if rot[0, 0] < c.FRONT.yaw_cos:
            return Placement(
                False,
                "Rotate the sheet until the printed grid follows the orange frame.",
            )
        return Placement(
            False,
            f"Tape mismatch ({err.max():.1f} mm). Check the scale and the empty reference.",
        )

    def draw(self, bgr, result):
        view = bgr.copy()
        color = GREEN if result.ready else AMBER
        polygon = np.rint(self.target).astype(np.int32)
        for stroke, width in [(INK, 10), (color, 6)]:
            cv.polylines(view, [polygon], True, stroke, width, cv.LINE_AA)
        for point in self.black:
            pt = tuple(np.rint(point).astype(int))
            cv.circle(view, pt, 12, color, -1, cv.LINE_AA)
            cv.circle(view, pt, 8, INK, -1, cv.LINE_AA)
        if result.arrow is not None:
            start, end = (tuple(np.rint(point).astype(int)) for point in result.arrow)
            for stroke, width in [(INK, 12), (color, 7)]:
                cv.arrowedLine(
                    view, start, end, stroke, width, cv.LINE_AA, tipLength=0.38
                )
        # Zoom only the preview. The solver and saved images use uncropped frames.
        h, w = view.shape[:2]
        side = min(w, h, int(np.ptp(polygon, axis=0).max() + 150))
        x, y = np.clip(
            np.rint(self.center - side / 2).astype(int), 0, [w - side, h - side]
        )
        return view[y : y + side, x : x + side]
