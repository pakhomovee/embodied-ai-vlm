"""Independent Tk process so Cocoa and OpenCV each own their main thread."""

import json
import math
import os
import queue
import re
import sys
import threading
import tkinter as tk
from pathlib import Path
from tkinter import simpledialog, ttk

# Link inclinations and jaw clocking at zero, from the SO-101 URDF.
UPPER = math.degrees(math.atan2(0.11257, 0.028))
LOWER = math.degrees(math.atan2(0.0052, 0.1349))
ZERO = [0, UPPER, LOWER - UPPER, -LOWER, math.degrees(0.0486795)]
FOLDED = "Folded ↑"
POSES = {
    "Front": [0, 0, 0, 0, 0],
    "Left 90°": [-90, 90, 90, 90, 90],
    "Right 90°": [90, 90, 90, 90, -90],
    "Vertical": [0, 90, 0, 0, 0],
    "Square": [0, 90, 90, 90, 0],
    FOLDED: [0, 165, 165, -90, 0],
}


def convert(values, *, inverse=False):
    sign = -1 if inverse else 1
    return [
        zero - value if i == 1 else value + sign * zero
        for i, (value, zero) in enumerate(zip(values, ZERO, strict=True))
    ]


def main():
    mode = os.environ["CAL_MODE"]
    options = json.loads(os.environ["TRACK1"])
    side = options["side"]
    folder = Path(__file__).parent / "profiles" / mode
    folder.mkdir(parents=True, exist_ok=True)
    root = tk.Tk()
    root.title("SO-101   /   Joint calibration")
    root.resizable(False, False)
    box = ttk.Frame(root, padding=20)
    box.pack()
    style = ttk.Style(root)
    text_background = style.lookup("TFrame", "background")
    text_foreground = style.lookup("TLabel", "foreground")

    def row():
        frame = ttk.Frame(box)
        frame.pack(fill="x", pady=4)
        return frame

    def button(parent, label, fn, width):
        ttk.Button(parent, text=label, command=fn, width=width).pack(
            side="left", padx=2
        )

    def selectable_text(
        parent,
        *,
        text="",
        textvariable=None,
        width=0,
        foreground=text_foreground,
        font="TkDefaultFont",
        justify="left",
    ):
        entry = tk.Entry(
            parent,
            textvariable=textvariable,
            readonlybackground=text_background,
            foreground=foreground,
            relief="flat",
            borderwidth=0,
            highlightthickness=0,
            width=width,
            font=font,
            justify=justify,
        )
        if textvariable is None:
            entry.insert(0, text)
        entry.configure(state="readonly")
        return entry

    data = [json.loads(os.environ["CAL_START"]), [0.0] * 5]
    base_mm = [0.0] * 3
    labels = [[], []]
    base_labels = []
    readings = []
    step = tk.StringVar(value="1")
    status = tk.StringVar(value="Holding")
    saved = tk.StringVar()
    name = tk.StringVar(value=options["profile"])
    profile = {}
    base_limit = float(os.environ["CAL_BASE_LIMIT"])
    active_tape = None
    request = 0
    pending_tape = None

    def send(value):
        print(json.dumps(value), flush=True)

    def refresh():
        for values, fields in zip(data, labels):
            for value, field in zip(values, fields):
                field.set(f"{value: .2f}°")
        for value, field in zip(base_mm, base_labels):
            field.set(f"{value: .2f} mm")

    def path():
        return folder / (name.get() + ".json")

    def save():
        try:
            temp = path().with_suffix(f".{os.getpid()}.tmp")
            roots = {**profile.get("root_delta_world_mm", {}), side: base_mm}
            values = {
                **profile,
                side + "_arm": data[1] + [0.0],
                "root_delta_world_mm": roots,
            }
            temp.write_text(json.dumps(values, indent=2) + "\n")
            temp.replace(path())
            saved.set("Saved  ·  " + path().name)
        except OSError as e:
            saved.set("Save failed  ·  " + str(e))

    measured = data[0].copy()

    def hold():
        nonlocal active_tape, pending_tape
        active_tape = pending_tape = None
        send(None)
        data[0] = convert([x + b for x, b in zip(measured, data[1])], inverse=True)
        refresh()

    def load():
        nonlocal profile
        hold()
        try:
            loaded = json.loads(path().read_text())
            values = loaded[side + "_arm"]
            roots = loaded.get("root_delta_world_mm", {})
            if not isinstance(roots, dict):
                raise ValueError
            base = roots.get(side, [0.0] * 3)
            if (
                len(values) != 6
                or values[-1] != 0
                or not all(abs(x) <= 25 for x in values)
                or not isinstance(base, list)
                or len(base) != 3
                or not all(abs(x) <= base_limit for x in base)
            ):
                raise ValueError
        except (OSError, KeyError, TypeError, ValueError):
            saved.set("Invalid profile")
            return
        profile = loaded
        data[1] = values[:5]
        base_mm[:] = base
        hold()
        saved.set("Loaded  ·  choose a pose to move")

    def new():
        value = simpledialog.askstring("Copy profile", "New profile name", parent=root)
        if value is None:
            return
        if (
            not re.fullmatch("[a-zA-Z0-9_-]{1,40}", value)
            or (folder / (value + ".json")).exists()
        ):
            saved.set("Use a unique name with letters, digits, _ or -")
            return
        name.set(value)
        save()
        profiles.configure(values=names())

    def names():
        return sorted(p.stem for p in folder.glob("*.json"))

    tape_lines = json.loads(os.environ["CAL_TABLE"])

    def aim_at_tape():
        nonlocal request, pending_tape
        request += 1
        pending_tape = request
        line, point = active_tape
        send(
            {
                "tape": line,
                "point": point,
                "offset": data[1],
                "base_mm": base_mm,
                "request": request,
            }
        )

    def pose(label):
        nonlocal active_tape, pending_tape
        active_tape = pending_tape = None
        data[0] = POSES[label].copy()
        refresh()
        send([convert(data[0]), data[1]])

    def select_tape(line, point):
        nonlocal active_tape
        active_tape = (line, point)
        aim_at_tape()

    def adjust(col, i, direction):
        nonlocal active_tape
        if col == 0:
            if pending_tape is not None:
                return
            active_tape = None
        value = round(data[col][i] + direction * float(step.get()), 2)
        if col and abs(value) > 25:
            return
        data[col][i] = value
        refresh()
        if active_tape is None:
            send([convert(data[0]), data[1]])
        else:
            aim_at_tape()
        if col:
            save()

    def adjust_base(i, direction):
        value = round(base_mm[i] + direction * float(step.get()), 2)
        if abs(value) > base_limit:
            return
        base_mm[i] = value
        refresh()
        save()
        if active_tape is not None:
            aim_at_tape()

    head = row()
    selectable_text(
        head,
        text=side.title() + " arm   /   " + mode.upper(),
        font=("Helvetica", 19, "bold"),
    ).pack(side="left", expand=True, anchor="w")
    if not path().exists():
        save()
    profiles = ttk.Combobox(
        head, textvariable=name, values=names(), state="readonly", width=14
    )
    profiles.pack(side="left")
    profiles.bind("<<ComboboxSelected>>", lambda _: load())
    button(head, "Save as…", new, 9)
    poses = row()
    for label in POSES:
        button(poses, label, lambda v=label: pose(v), 9)
    selectable_text(
        row(),
        text=f"Base position   ·   Fixed jaw {os.environ['CAL_HEIGHT']} mm above table   ·   Clear both tape lines",
    ).pack(side="left")
    for label, points in tape_lines.items():
        line = row()
        selectable_text(line, text=label, width=18).pack(side="left")
        for point in points:
            button(line, point, lambda v=label, p=point: select_tape(v, p), 11)
    line = row()
    selectable_text(line, text="Base offset", width=14).pack(side="left")
    for i, axis in enumerate("XYZ"):
        selectable_text(line, text=axis, width=2).pack(side="left", padx=(7, 0))
        button(line, "−", lambda j=i: adjust_base(j, -1), 3)
        field = tk.StringVar()
        base_labels.append(field)
        selectable_text(line, textvariable=field, width=11, justify="center").pack(
            side="left"
        )
        button(line, "+", lambda j=i: adjust_base(j, 1), 3)
    ttk.Separator(box).pack(fill="x", pady=10)
    header = row()
    for title, width in [
        ("Joint", 16),
        ("Reported", 10),
        ("Position (link)", 24),
        ("Offset", 24),
    ]:
        selectable_text(
            header,
            text=title,
            width=width,
            justify="center",
            foreground="#318b91",
        ).pack(side="left")
    for i, title in enumerate(
        ["Base pan", "Shoulder lift", "Elbow flex", "Wrist flex", "Wrist roll"]
    ):
        line = row()
        selectable_text(line, text=title, width=16).pack(side="left")
        readings.append(tk.StringVar())
        selectable_text(line, textvariable=readings[-1], width=10).pack(side="left")
        for col in range(2):
            button(line, "−", lambda c=col, j=i: adjust(c, j, -1), 3)
            labels[col].append(tk.StringVar())
            selectable_text(
                line,
                textvariable=labels[col][-1],
                justify="center",
                width=9,
                font="TkFixedFont",
            ).pack(side="left")
            button(line, "+", lambda c=col, j=i: adjust(c, j, 1), 3)
    bottom = row()
    selectable_text(bottom, text="Step   ").pack(side="left")
    for size in ["0.1", "0.5", "1", "5"]:
        ttk.Radiobutton(bottom, text=size, variable=step, value=size).pack(
            side="left", padx=4
        )
    button(bottom, "Hold", hold, 9)
    selectable_text(bottom, textvariable=status).pack(side="right")
    selectable_text(row(), textvariable=saved).pack(side="left")
    load()
    events = queue.SimpleQueue()

    def listen():
        for line in sys.stdin:
            events.put(json.loads(line))
        events.put(None)

    def poll():
        nonlocal pending_tape
        while not events.empty():
            event = events.get()
            if event is None:
                root.destroy()
                return
            if isinstance(event, dict):
                if event["request"] == pending_tape:
                    pending_tape = None
                    joints = event["goal"]
                    if joints is None:
                        joints = [x + b for x, b in zip(measured, data[1])]
                    data[0] = convert(joints, inverse=True)
                    refresh()
                continue
            status.set(event[0])
            measured[:] = event[1]
            for field, value in zip(readings, event[1]):
                field.set(f"{value:.2f}°")
        root.after(50, poll)

    threading.Thread(target=listen, daemon=True).start()
    root.after(50, poll)
    root.mainloop()


if __name__ == "__main__":
    main()
