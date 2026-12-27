"""Initial, tape-free guide for the shelf view with chair edge at raw left."""
import cv2 as cv
import numpy as np

from .align_iphone import BASE, CYAN, DARK, GREEN, MUTED, ORANGE, TEXT, outline, text


def edges(frame):
    gray = cv.GaussianBlur(cv.cvtColor(frame, cv.COLOR_BGR2GRAY), (5, 5), 0)
    lines = cv.HoughLinesP(cv.Canny(gray, 15, 40), 1, .002, 65,
                           minLineLength=155, maxLineGap=35)
    if lines is None:
        return None
    candidates = [[], []]
    for x, y, u, v in lines.reshape(-1,4).astype(float):
        if abs(v-y) < 150:
            continue
        slope = (u-x)/(v-y)
        mid = x + slope*(360-y)
        if abs(slope) > .3 or not (15 < mid < 425 or 855 < mid < 1265):
            continue
        side = int(mid > 640)
        rows = np.arange(0, 720, 4)
        cols = np.rint(mid + slope*(rows-360)).astype(int)
        ok = (cols > 9) & (cols < 1270)
        rows, cols = rows[ok], cols[ok]
        contrast = gray[rows, cols+8].astype(float) - gray[rows, cols-8]
        score = np.count_nonzero(contrast * (1-2*side) > 12)
        if score >= 65:
            candidates[side].append((score, mid, slope))
    if not all(candidates):
        return None
    pair = np.array([max(c)[1:] for c in candidates])
    if abs(pair[0,1]-pair[1,1]) > .08:
        return None
    return pair


def geometry(pair, depth):
    near, far = pair[:, 0]
    slope = pair[:, 1].mean()
    scale = (far-near)/depth/(1+slope*slope)
    # Columns are away from chair and to operator's left in raw pixels.
    h = np.array([[scale, -slope*scale, near], [-slope*scale, -scale, 360], [0, 0, 1]])
    return h, -np.degrees(np.arctan(slope))


class Aim:
    def __init__(self, depth):
        self.depth = depth
        self.entry = ""
        self.pair = self.fixed = None
        self.valid = False

    def key(self, k):
        if k == ord("r"):
            self.__init__(self.depth)
        elif 48 <= k <= 57 and self.fixed is None:
            self.entry = (self.entry + chr(k))[-4:]
        elif k in (8, 127):
            self.entry = self.entry[:-1]
        elif k in (10, 13) and self.entry:
            if 430 <= int(self.entry) <= 1000:
                self.depth = int(self.entry)
                self.entry = ""
        elif k == 32 and self.valid and not self.entry:
            self.fixed = self.pair.copy()

    def draw(self, frame, marks, found, box, project):
        current = edges(frame)
        if current is not None:
            if self.pair is None or np.max(abs(current[:,0]-self.pair[:,0])) > 8:
                self.pair = current
            else:
                self.pair = self.pair*.8 + current*.2
        frozen = self.fixed is not None
        pair = self.fixed if frozen else self.pair
        raw = frame.copy()
        status = "Show both edges / chair at raw left"
        self.valid = False
        count = 0
        labels = []
        if pair is not None and (current is not None or frozen):
            h, angle = geometry(pair, self.depth)
            for x, s in pair:
                outline(raw, [(x-360*s, 0), (x+359*s, 719)], CYAN, 2, False)
            outline(raw, project(h, BASE), CYAN)
            outline(raw, project(h, [(0,0), (430,0)]), TEXT, 1, False)
            margin = min(np.minimum(p, (1280,720)-p).min()
                         for p in (project(h, box(m,20,20)) for m in marks))
            self.valid = current is not None and margin >= 24 and abs(angle) < 3
            if frozen and (current is None or np.max(abs(current[:,0]-pair[:,0])) > 6
                           or np.max(abs(current[:,1]-pair[:,1])) > .02):
                status = "Check edges / R if phone moved"
                self.valid = False
            elif margin < 24:
                status = "Widen view to fit targets"
            elif abs(angle) >= .7:
                direction = "clockwise" if angle > 0 else "counterclockwise"
                status = f"Turn {abs(angle):.1f} deg {direction}"
            else:
                status = "Edges aligned / keep phone still"
            if frozen and self.valid:
                status = "Phone fixed / place black squares"
            for i, m in enumerate(marks):
                center = project(h, [m])[0]
                color = ORANGE
                if len(found):
                    d = np.linalg.norm(found-center, axis=1)
                    if d.min() < 4*h[0,0]:
                        color = GREEN
                        count += 1
                    elif d.min() < 36*h[0,0]:
                        cv.arrowedLine(raw, tuple(found[d.argmin()].astype(int)),
                                       tuple(center.astype(int)), CYAN, 3, tipLength=.35)
                outline(raw, project(h, box(m,20,20)), color, 3)
                cv.drawMarker(raw, tuple(center.astype(int)), color, cv.MARKER_CROSS, 12, 2)
                labels.append((center, i+1, color))
        out = np.full((820,1280,3), DARK, np.uint8)
        out[:, :540] = cv.resize(cv.rotate(raw[:, 93:1187], cv.ROTATE_90_COUNTERCLOCKWISE),
                                 (540,820), interpolation=cv.INTER_AREA)
        for (u,v), n, color in labels:
            pos = (int(.75*v)+(34 if v<360 else -34), int(.75*(1186-u)))
            cv.circle(out,pos,15,DARK,-1)
            text(out,str(n),pos[0],pos[1]+6,color,.6,2,center=True)
        def line(y, msg, color=TEXT, size=.66):
            text(out,msg,580,y,color,size,1,665)
        line(55, "HOME   /   01    PHONE + TAPE", CYAN)
        line(119,status, GREEN if self.valid and (frozen or abs(angle)<.7) else ORANGE, .93)
        line(158,"Turn as seen from above. Keep the lens facing down.", MUTED)
        line(204,"FAR edge above   /   CHAIR edge below", CYAN)
        line(240,"Match cyan lines to table edges and base outline to clamp.")
        line(276,"Slide phone sideways to choose the base centerline.")
        line(341,f"Table depth    {self.depth:g} mm   /   estimated scale",ORANGE,.78)
        line(380,("Type depth in mm + Enter    " + self.entry if not frozen else "R   Reset to change depth or move phone"))
        line(420,"Check with ruler before taping. Keep the phone level.", MUTED)
        line(487,"02    PLACE MARKS" if frozen else "Space    Fix targets when edges match",TEXT,.85)
        line(533,"Fit 20 mm black squares inside orange outlines.",ORANGE)
        line(573,f"{count} / 5 near target    /    arrows show how to slide tape",GREEN)
        line(614,"Use the bottom outline for the arm. Clear the laptop.",MUTED)
        line(682,"A    Review detected marks     F    Click manually")
        line(721,"Review uses the full sideways camera image.",MUTED)
        line(780,"R    Restart                                      Q    Quit",CYAN)
        return out
