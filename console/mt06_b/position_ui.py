"""Read-only camera and encoder panel. Deliberately has no motion controller."""

import json
import tempfile
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import cv2 as cv
import numpy as np

from . import home_arm as arm
from . import position as pos
from .arm_limits import LIMITS, snapshot
from .home_scan import capture, mac, ta
from .sheet_guide import Placement, SheetGuide

P = LIMITS.position

ttk = ta.ttk if not ta.GUI_IMPORT_ERROR else None
DEVICES = {"front": mac.FRONT, "right_wrist": mac.DEVICE}


def encoder_loop(port_name, stop, publish):
    from scservo_sdk import PacketHandler, PortHandler

    port = PortHandler(port_name)
    try:
        registers = pos.profiles()["home_right"]
        profile = {key: dict(value, drive_mode=0) for key, value in registers.items()}
        if not port.setBaudRate(1_000_000):
            raise OSError("Follower unavailable")
        packet = PacketHandler(0)
        arm.bus.verify(packet, port, registers)
        history = pos.History()
        while not stop.is_set():
            ticks = arm.bus.positions(packet, port)
            stamp = time.monotonic()
            q = arm.geo.normalized(profile, ticks)
            publish((stamp, q, ticks, history.add(stamp, ticks)), "")
            stop.wait(0.04)
    except (OSError, ValueError, RuntimeError, cv.error) as exc:
        publish(None, f"Encoder check stopped. {exc}")
    finally:
        if port.is_open:
            port.closePort()


def fresh(frames, now):
    pair = [frames.get(path) for path in DEVICES.values()]
    if any(v is None or not 0 <= now - v[0] < pos.MAX_AGE for v in pair):
        raise ValueError("Waiting for both camera feeds.")
    if abs(pair[0][0] - pair[1][0]) > P.camera_skew_s:
        raise ValueError(
            f"Camera receipt times differ by more than {P.camera_skew_s * 1000:g} ms."
        )
    return pair


def saved_sheet(session, bar):
    cfg = json.loads((session / "settings.json").read_text())
    folder = session / cfg["board_folder"]
    calibration = json.loads((folder / "home_calibration.json").read_text())
    fit = calibration["checker_fit"]
    if (
        calibration["setup"] != "home"
        or fit["side"] != "right"
        or cfg["bar_mm"] != bar
        or fit["ruler_mm"] != bar
        or not (folder / "front.png").is_file()
    ):
        raise ValueError("Expected an accepted home right sheet with the same scale.")
    xyz = np.asarray(cfg["board_xyz_mm"], float)
    uv = np.asarray(cfg["board_pixels"], float)
    if (
        xyz.shape != (54, 3)
        or uv.shape != (54, 2)
        or not np.isfinite(uv).all()
        or not np.allclose(
            xyz, np.c_[arm.c.checker_world(fit), np.zeros(54)] - arm.front.HOME_ORIGIN
        )
    ):
        raise ValueError("Invalid registered sheet coordinates.")
    return folder.resolve(), (xyz, uv)


def measurement(front, wrist, q, board, cfg):
    xyz, uv = board
    overlay, row, msg = pos.observe(wrist, xyz, q, cfg)
    if row is None:
        return overlay, None, msg
    try:
        row["front"] = arm.check_board(
            uv,
            cv.cvtColor(front, cv.COLOR_BGR2RGB),
            cfg["bar_mm"],
            resting=True,
            quiet=True, cfg=cfg,
        )
        row["front"]["live_verified"] = True
    except arm.c.GridNotVisible as exc:
        # observe uses the accepted table coordinates. An occluded view
        # supplies no independent measurement of sheet displacement.
        row["front"] = {
            "live_verified": False,
            "visible_corners": None,
            "p95_shift_px": None,
            "reason": str(exc),
        }
    except (ValueError, cv.error) as exc:
        return overlay, None, f"54 wrist corners. Front check failed. {exc}"
    if row["rms_px"] >= LIMITS.wrist.rms_px:
        return (
            overlay,
            None,
            f"54 corners. Reprojection RMS {row['rms_px']:.2f} px must be below {LIMITS.wrist.rms_px:g} px.",
        )
    return overlay, row, ""


def eligible(sensor, now):
    if sensor is None or not 0 <= now - sensor[0] < pos.MAX_AGE:
        return "Waiting for fresh torque-off readings."
    if not np.all(abs(sensor[1] - pos.TARGET) <= pos.TOL):
        return "Outside the target window. Use the joint table for guidance."
    return (
        "" if sensor[3] else f"Waiting for {P.stable_s:g} s of stable encoder readings."
    )


class Assistant:
    def __init__(self, root, folder, port, bar, frames, pipeline=False):
        self.root, self.folder, self.port, self.frames = root, folder, port, frames
        self.pipeline = pipeline
        self.continued = False
        self.cfg = arm.settings()
        self.cfg["bar_mm"] = bar
        self.camera = arm.front.Front("home", "lift")
        self.sensor = None
        self.sensor_msg = "Encoder reader off"
        self.stop = threading.Event()
        self.reader = None
        self.executor = ThreadPoolExecutor(max_workers=1)
        self.future = None
        self.guide = self.guide_job = self.guide_result = None
        self.guide_stamp = -1e9
        self.board = self.ref = self.preview = None
        self.rows = []
        self.last = 0.0
        self.pending_save = False
        self.verified_at = -1e9
        self.support = ta.tk.BooleanVar(value=False)
        self.note = ta.tk.StringVar(
            value="Clear the taped square. Take the empty photo before placing the sheet."
        )
        self.metrics = ta.tk.StringVar(
            value="Register the board to compare the two camera poses."
        )
        self.guidance = ta.tk.StringVar()
        self.state = ta.tk.StringVar()
        self.repeat = ta.tk.StringVar(value="No references saved")
        self.build()
        self.tick()

    def build(self):
        ta.Console.configure_styles(self)
        self.root.title("SO-101 Robot Console · Position assistant")
        self.root.geometry("1230x790")
        self.root.minsize(1000, 700)
        self.root.bind("<Escape>", lambda event: self.root.destroy())
        main = ttk.Frame(self.root, padding=16)
        main.pack(fill="both", expand=True)
        head = ttk.Frame(main)
        head.pack(fill="x")
        ttk.Label(head, text="Position assistant", style="Title.TLabel").pack(
            side="left"
        )
        ttk.Label(
            head,
            text="HOME RIGHT   /   READ ONLY   /   NO MOTOR COMMANDS",
            style="Indicator.TLabel",
        ).pack(side="right")
        ttk.Label(
            main, textvariable=self.note, wraplength=950, style="Status.TLabel"
        ).pack(anchor="w", pady=6)
        body = ttk.Frame(main)
        body.pack(fill="both", expand=True)
        body.rowconfigure(0, weight=1)
        self.tiles = []
        for i, name in enumerate(
            ("iPhone · tape and sheet", "USB wrist · cyan target, yellow corners")
        ):
            body.columnconfigure(i, weight=1, uniform="view")
            box = ttk.Frame(body, padding=7, style="Card.TFrame")
            box.grid(row=0, column=i, padx=(0, 8), sticky="nsew")
            ttk.Label(box, text=name, style="CardTitle.TLabel").pack(anchor="w")
            canvas = ta.tk.Canvas(
                box, width=1, height=1, bg="#182230", highlightthickness=0
            )
            canvas.pack(fill="both", expand=True, pady=5)
            self.tiles.append(canvas)
        box = ttk.Frame(body, padding=9, style="Card.TFrame")
        box.grid(row=0, column=2, sticky="nsew")
        ttk.Label(box, text="Native degrees · jaw in %", style="CardTitle.TLabel").pack(
            anchor="w"
        )
        self.table = ttk.Treeview(
            box,
            columns=("name", "now", "goal", "range"),
            height=6,
            show="headings",
            style="Action.Treeview",
        )
        for key, label, w in zip(
            self.table["columns"],
            ["Joint", "Now", "Aim", "Range"],
            [117, 55, 45, 93],
            strict=True,
        ):
            self.table.heading(key, text=label)
            self.table.column(key, width=w, anchor="w" if key == "name" else "e")
        self.table.tag_configure("ok", background="#dcf4e4", foreground="#124e34")
        self.table.tag_configure("out", foreground="#8d400a", background="#fff1d9")
        for key in pos.JOINTS:
            self.table.insert("", "end", iid=key)
        self.table.pack(pady=5)
        ttk.Label(
            box,
            text="Aim is optional. Any green value works.",
            wraplength=308,
            style="Meta.TLabel",
        ).pack(anchor="w")
        ttk.Label(
            box, textvariable=self.state, wraplength=308, style="CardTitle.TLabel"
        ).pack(anchor="w", pady=7)
        ttk.Label(
            box, textvariable=self.guidance, wraplength=308, style="Meta.TLabel"
        ).pack(anchor="w")
        ttk.Label(
            main, textvariable=self.metrics, wraplength=960, style="Status.TLabel"
        ).pack(anchor="w", pady=5)
        ttk.Label(main, textvariable=self.repeat, wraplength=960).pack(anchor="w")
        ttk.Checkbutton(
            main,
            text="Arm independently supported, hands clear. Power disconnected for physical adjustments.",
            variable=self.support,
        ).pack(anchor="w", pady=5)
        buttons = ttk.Frame(main)
        buttons.pack(fill="x")

        def button(text, fn):
            w = ttk.Button(buttons, text=text, command=fn)
            w.pack(side="left", padx=(0, 5))
            return w

        self.take = button("1  Empty square", self.register)
        self.confirm = button("Accept overlay", self.accept)
        self.confirm.configure(state="disabled")
        self.connect = button("Read encoders", self.toggle)
        self.save = button("Save reference", self.request)
        self.save.configure(style="Run.TButton", state="disabled")
        if self.pipeline:
            self.next_button = button("Continue to scan", self.continue_to_scan)
            self.next_button.configure(state="disabled")
        button("Close", self.root.destroy)

    def continue_to_scan(self):
        from .home_scan import plan, position_session

        indices = [len(self.rows) - 1, len(self.rows)]
        try:
            cfg, _, _ = position_session(self.folder, self.cfg["bar_mm"], indices)
            cfg["ta_scan"] = True
            plan(np.array(cfg["position_start"]), cfg)
        except (ValueError, RuntimeError, OSError, cv.error) as exc:
            self.note.set(f"{exc} Save another reference and retry with the latest pair.")
            return
        self.cfg["scan_reference_indices"] = indices
        arm.c.save_json(self.folder / "settings.json", self.cfg)
        self.continued = True
        self.root.destroy()

    def publish(self, sensor, msg):
        self.sensor, self.sensor_msg = sensor, msg

    def toggle(self):
        if self.reader and self.reader.is_alive():
            self.stop.set()
            self.reader.join(timeout=1)
            self.publish(None, "Encoder reader off")
            self.support.set(False)
            return
        self.support.set(False)
        self.stop.clear()
        self.publish(None, "Checking home_right and torque flags…")
        self.reader = threading.Thread(
            target=encoder_loop, args=(self.port, self.stop, self.publish), daemon=True
        )
        self.reader.start()

    def register(self):
        if self.board is not None:
            self.note.set("Restart for a fresh board registration.")
            return
        if self.reader and self.reader.is_alive():
            self.note.set(
                "Stop the encoder reader and disconnect motor power before board setup."
            )
            return
        frame = self.frames.get(mac.FRONT)
        if frame is None or time.monotonic() - frame[0] > pos.MAX_AGE:
            self.note.set("Waiting for a fresh iPhone frame.")
            return
        path = Path(
            tempfile.mkdtemp(prefix="board-" if self.ref else "empty-", dir=self.folder)
        )
        rgb = cv.cvtColor(frame[1], cv.COLOR_BGR2RGB)
        try:
            if self.ref is None:
                arm.front.uncovered(self.camera, path, rgb, "lift", "right")
                self.guide = SheetGuide(self.camera, rgb, self.cfg["bar_mm"])
                self.preview = (path, cv.imread(str(path / "square.png")), None)
                self.note.set(
                    "Inspect the four cyan inside edges. Accept or retake the empty photo."
                )
            else:
                result, pose = arm.front.covered(
                    self.camera,
                    path,
                    rgb,
                    "lift",
                    "right",
                    self.cfg["bar_mm"],
                    self.ref,
                )
                fit = result["checker_fit"]
                count = fit["visible_corners"]
                if not 36 <= count <= 54:
                    raise ValueError(
                        "Show the full board width and at least six inner rows."
                    )
                xyz = np.c_[arm.c.checker_world(fit), np.zeros(54)]
                self.preview = (
                    path,
                    self.guide.draw(
                        cv.imread(str(path / "overlay.png")), Placement(True, "")
                    ),
                    (xyz - arm.front.HOME_ORIGIN, self.camera.project(xyz, pose)),
                )
                self.note.set(
                    f"iPhone detected {count}/54 corners. Check red crosses on visible corners. Hidden rows are projected."
                )
            self.confirm.configure(state="normal")
        except (ValueError, cv.error, OSError) as exc:
            self.preview = None
            self.confirm.configure(state="disabled")
            self.note.set(str(exc))

    def accept(self):
        path, _, self.board = self.preview
        self.preview = None
        self.confirm.configure(state="disabled")
        if self.board is None:
            self.ref = path
            self.take.configure(text="2  Capture sheet")
            self.note.set(
                "Fit the printed grid inside the orange frame. Match its two black end squares to the dots. Wait for green."
            )
        else:
            self.use_sheet(path, self.board)

    def use_sheet(self, path, board):
        self.board = board
        self.take.configure(state="disabled")
        self.metrics.set("Checking the wrist camera against the registered sheet.")
        self.cfg["framing_aim"] = pos.framing_aim(board[0], self.cfg).tolist()
        self.cfg["board_folder"] = str(path.resolve())
        self.cfg["board_xyz_mm"] = self.board[0].tolist()
        self.cfg["board_pixels"] = self.board[1].tolist()
        arm.c.save_json(self.folder / "settings.json", self.cfg)
        self.note.set(
            "Keep both cameras and the sheet fixed. Use Read encoders for torque-off feedback."
        )

    def request(self):
        self.pending_save = True
        self.requested_at = time.monotonic()
        self.save.configure(state="disabled")
        self.note.set("Checking a fresh pair of frames. Keep the supported arm still.")

    def finish(self):
        overlay, row, msg = self.future.result()
        self.future = None
        q, stamps, images, save = self.job
        self.overlay = (stamps[1], overlay)
        self.verified_at = stamps[1] if row is not None and q is not None else -1e9
        if row is not None:
            front = row["front"]
            status = (
                f"Front {front['visible_corners']}/54"
                if front["live_verified"]
                else "Saved sheet · front unverified"
            )
        if row is None:
            self.metrics.set(msg)
        elif q is None:
            self.metrics.set(
                f"{status} · Wrist 54/54 · RMS {row['rms_px']:.2f} px · Read encoders for comparison."
            )
        else:
            dist, turn = row["distance_mm"], row["angle_deg"]
            xyz = np.array(row["camera_to_table_mm"])[:3, 3]
            flag = (
                " · Review discrepancy"
                if dist > LIMITS.wrist.translation_mm or turn > P.review_deg
                else ""
            )
            self.metrics.set(
                f"{status} · Wrist 54/54 · RMS {row['rms_px']:.2f} px · Wrist center {xyz.round(1)} mm · Vision vs FK {dist:.1f} mm / {turn:.2f}°{flag}"
            )
        if not save:
            return
        sensor = self.sensor
        reason = eligible(sensor, time.monotonic())
        if (
            row is None
            or reason
            or not self.support.get()
            or max(abs(sensor[1] - q)) > P.save_drift_native
        ):
            self.note.set(
                reason
                or msg
                or "Support or encoder readings changed. Repeat the check."
            )
            return
        row.update(
            q=q.tolist(),
            ticks=self.job_ticks,
            receipt_monotonic_s=stamps,
            encoder_monotonic_s=self.encoder_time,
            validation_flags={
                f"translation_over_{LIMITS.wrist.translation_mm:g}mm": row[
                    "distance_mm"
                ]
                > LIMITS.wrist.translation_mm,
                f"rotation_over_{P.review_deg:g}deg": row["angle_deg"] > P.review_deg,
            },
            read_only=True,
            operator_support_confirmed=True,
        )
        path = self.folder / f"reference-{len(self.rows) + 1:02d}"
        path.mkdir()
        for key, img in zip(
            ("front", "wrist", "overlay"), [*images, overlay], strict=True
        ):
            arm.c.save_rgb(path / f"{key}.png", cv.cvtColor(img, cv.COLOR_BGR2RGB))
        arm.c.save_json(path / "measurement.json", row)
        self.rows.append(row)
        summary = pos.compare(self.rows)
        arm.c.save_json(self.folder / "repeatability.json", summary)
        last = summary[-1]
        self.repeat.set(
            f"{len(summary)} saved · Since first capture, camera shift {last['camera_shift_mm']:.2f} mm · FK residual change {last['change_in_residual_mm']:.2f} mm / {last['change_in_rotation_error_deg']:.2f}°"
        )
        self.note.set(
            f"Saved {path.name}. Repeat in place or reposition with power disconnected. No settings changed."
        )
        if self.pipeline:
            if len(self.rows) >= 2:
                self.next_button.configure(state="normal")
                self.note.set("Two references saved. Select Continue to scan.")
            else:
                self.note.set("First reference saved. Keep the arm still and save the second reference.")
        self.support.set(False)
        print(path, flush=True)

    def draw(self, i, frame):
        canvas = self.tiles[i]
        w, h = canvas.winfo_width(), canvas.winfo_height()
        if frame is None:
            canvas.delete("all")
            canvas.create_text(
                w // 2, h // 2, text="Waiting for live feed", fill="white"
            )
            return
        scale = min(w / frame.shape[1], h / frame.shape[0])
        bgr = cv.resize(
            frame,
            (max(1, int(frame.shape[1] * scale)), max(1, int(frame.shape[0] * scale))),
        )
        canvas.photo = ta.ImageTk.PhotoImage(
            ta.Image.fromarray(cv.cvtColor(bgr, cv.COLOR_BGR2RGB))
        )
        canvas.delete("all")
        canvas.create_image(w // 2, h // 2, image=canvas.photo)

    def tick(self):
        try:
            self.update()
        except (OSError, ValueError, RuntimeError, cv.error) as exc:
            self.future = None
            self.pending_save = False
            self.save.configure(state="disabled")
            self.note.set(str(exc))
        self.root.after(70, self.tick)

    def guide_frame(self, sample, now):
        if self.guide_job is not None and self.guide_job.done():
            job, self.guide_job = self.guide_job, None
            self.guide_result = None
            self.guide_result = job.result()
            self.guide_stamp, self.guide_reference = self.guide_source
        if sample is None or now - sample[0] > P.preview_age_s:
            self.metrics.set("Waiting for the iPhone camera.")
            return None
        if self.guide_job is None and sample[0] > self.guide_stamp:
            self.guide_source = sample
            self.guide_job = self.executor.submit(self.guide.evaluate, sample[1])
        result = self.guide_result
        if result is None or not self.guide.matches(self.guide_reference, sample[1]):
            result = Placement(False, "Looking for the printed grid…")
        self.metrics.set(result.message)
        return self.guide.draw(sample[1], result)

    def update(self):
        now = time.monotonic()
        sensor = self.sensor
        if sensor is not None and now - sensor[0] > pos.MAX_AGE:
            sensor = None
        q = sensor[1] if sensor else None
        self.connect.configure(
            text="Stop reading"
            if self.reader and self.reader.is_alive()
            else "Read encoders"
        )
        self.state.set(
            ("Torque off · " + ("Stable" if sensor[3] else "Settling"))
            if sensor
            else self.sensor_msg or "Encoder data stale"
        )
        aim = self.cfg.get("framing_aim", pos.TARGET)
        for i, key in enumerate(pos.JOINTS):
            low, high = pos.TARGET[i] - pos.TOL[i], pos.TARGET[i] + pos.TOL[i]
            self.table.item(
                key,
                values=(
                    key.replace("_", " "),
                    f"{q[i]:.1f}" if sensor else "—",
                    f"{aim[i]:g}",
                    f"{low:g}…{high:g}",
                ),
                tags=(
                    () if sensor is None else ("ok" if low <= q[i] <= high else "out",)
                ),
            )
        for i, key in enumerate(DEVICES.values()):
            sample = self.frames.get(key)
            img = sample[1] if sample and now - sample[0] < P.preview_age_s else None
            if i == 0 and self.preview:
                img = self.preview[1]
            elif i == 0 and self.ref is not None and self.board is None:
                img = self.guide_frame(sample, now)
            elif (
                i == 1
                and img is not None
                and hasattr(self, "overlay")
                and now - self.overlay[0] < P.preview_age_s
            ):
                img = self.overlay[1]
            self.draw(i, img)
        if self.future and self.future.done():
            self.finish()
        reason = eligible(sensor, now)
        self.guidance.set(
            reason or "Within window. Verify independent support and camera checks."
        )
        if self.board is None:
            self.save.configure(state="disabled")
            self.pending_save = False
            return
        try:
            pair = fresh(self.frames, time.monotonic())
        except ValueError as exc:
            self.metrics.set(str(exc))
            self.save.configure(state="disabled")
            self.pending_save = False
            return
        save = self.pending_save
        allow = (
            not reason and self.support.get() and now - self.verified_at < P.verified_s
        )
        self.save.configure(
            state="normal"
            if allow and not save and not (self.future and self.job[-1])
            else "disabled"
        )
        if self.future is None and (save or now - self.last > P.refresh_s):
            if sensor and any(abs(x[0] - sensor[0]) > P.encoder_skew_s for x in pair):
                self.metrics.set(
                    "Waiting for camera and encoder receipt times to agree."
                )
                self.save.configure(state="disabled")
                return
            if (
                save
                and sensor
                and min(pair[0][0], pair[1][0], sensor[0]) < self.requested_at
            ):
                return
            self.pending_save = False
            if save and not allow:
                self.note.set("Capture cancelled. Confirm support and stable readings.")
                return
            stamps = [v[0] for v in pair]
            images = [v[1] for v in pair]
            self.job = (q, stamps, images, save)
            self.job_ticks = sensor[2] if sensor else None
            self.encoder_time = sensor[0] if sensor else None
            self.last = now
            self.future = self.executor.submit(
                measurement, *images, q, self.board, self.cfg
            )

    def close(self):
        self.stop.set()
        if self.reader:
            self.reader.join(timeout=2)
        self.executor.shutdown(wait=True, cancel_futures=True)


def launch(port, bar, margins, reuse_sheet=None, *, pipeline=False):
    if ta.GUI_IMPORT_ERROR:
        raise RuntimeError(ta.GUI_IMPORT_ERROR)
    saved = saved_sheet(reuse_sheet, bar) if reuse_sheet else None
    parent = Path("runs/home-position")
    parent.mkdir(parents=True, exist_ok=True)
    folder = Path(tempfile.mkdtemp(prefix="session-", dir=parent)).resolve()
    print("Position session", folder)
    snapshot(folder)
    arm.c.save_json(
        folder / "limits.json",
        {
            "target": pos.TARGET.tolist(),
            "tolerance": pos.TOL.tolist(),
            "margins": margins,
        },
    )
    frames = {}
    workers = ta.CameraWorkers(frames, capture)
    root = ta.tk.Tk()
    ui = Assistant(root, folder, port, bar, frames, pipeline=pipeline)
    try:
        if saved:
            path, board = saved
            source = arm.read(reuse_sheet / "settings.json")
            if "front_profile" in source:
                ui.cfg["front_profile"] = source["front_profile"]
                ui.camera = arm.front_camera(ui.cfg)
            ui.use_sheet(path, board)
            ui.note.set(
                "Reusing the saved sheet. Restart registration if the sheet, base or iPhone moved. Use Read encoders."
            )
        workers.update(DEVICES)
        root.mainloop()
    finally:
        ui.close()
        handles = list(workers.workers.values())
        workers.close()
        for _, _, worker in handles:
            worker.join(timeout=5)
    return folder if ui.continued else None
