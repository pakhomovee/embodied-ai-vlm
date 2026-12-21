"""Guided TA arm and wrist calibration through the stock Track 1 console."""
import argparse
import json
import os
import shlex
from pathlib import Path
import subprocess
import sys
import tempfile

if __package__:
    from . import calibrate as c
else:
    import calibrate as c

HERE = Path(__file__).resolve().parent


def console_path():
    for root in (HERE.parent / "robot_console", HERE.parents[1] / "guidance/track1_robot_console"):
        script = root / "scripts/robot_console.py"
        if script.is_file():
            return script
    raise ValueError("Supply --console /path/to/robot_console.py")


def prompt(label, default=""):
    value = input(label + (f" [{default}]" if default else "") + " > ").strip() or default
    if not value:
        raise ValueError(f"Missing {label}")
    return value


def confirm(message):
    if input(message + " [y/N] ").strip().lower() != "y":
        raise ValueError("Cancelled.")


def invoke(console, session, stage, *, scan=False, ui=None):
    folder = session / stage
    folder.mkdir()
    env = os.environ.copy()
    for key in ("SCAN", "ARM_BOARD", "SQUARE", "SQUARE_REFERENCE", "CHECKER_MM", "RIGHT_BOARD_MM"):
        env.pop("SO101_" + key, None)
    cfg = json.loads((session / "settings.json").read_text())
    env.update(SO101_CALIB_DIR=str(folder), SO101_ARM_TASK=cfg["task"])
    cmd = [sys.executable, str(console), str(HERE / "calibrate.py"), "--no-normalized"]
    for key, value in cfg["devices"].items():
        cmd.extend(["--" + key, value])
    if stage == "empty":
        env["SO101_SQUARE"] = cfg["side"]
    else:
        env.update(SO101_CHECKER_MM=str(cfg["bar"]), SO101_SQUARE_REFERENCE=cfg["reference"])
    if scan:
        env["SO101_SCAN"] = cfg["side"]
        env["SO101_ARM_BOARD"] = cfg["board"]
    else:
        cmd.extend(["--headless", "--task", cfg["task"], "--operation", "check"])
    if scan and ui:
        ui.run_scan(cmd, env, folder, cfg["side"])
    else:
        subprocess.run(cmd, env=env, check=True)
    if scan:
        return folder
    capture, = folder.glob("*/capture.json")
    return capture.parent


def position(args, console, root, selected, *, ui=None, devices=None):
    ask = ui.ask if ui else prompt
    approve = ui.confirm if ui else confirm
    selected.unlink(missing_ok=True)
    bar = args.bar_mm if args.bar_mm is not None else float(ask("Measured 100 mm bar in mm"))
    c.checker_pitch(bar)
    if devices is None:
        devices = {key + "-camera": ask(key + " camera", "/dev/video" + index)
                   for key, index in (("front", "4"), ("right", "0"), ("left", "2"))}
        for arm in (("left", "right") if args.task == "sort" else ("right",)):
            devices[arm + "-port"] = ask(arm + " serial path")
            devices[arm + "-id"] = ask(arm + " saved follower ID")
    session = Path(tempfile.mkdtemp(dir=root, prefix="position-"))
    cfg = dict(task=args.task, side=args.side, devices=devices, bar=bar)
    settings = session / "settings.json"
    c.save_json(settings, cfg)
    approve(f"{args.task} starting pose verified, recording permitted and {args.side} square uncovered?")
    empty = invoke(console, session, "empty")
    print(empty / "square.png")
    if ui:
        ui.inspect("Check the four inner tape edges", [empty / "square.png"])
    else:
        confirm("Do the cyan lines follow the four inner tape edges?")
    cfg["reference"] = str(empty)
    c.save_json(settings, cfg)
    approve("Checker centered and secured, two black end squares nearest bases, hands clear?")
    board = invoke(console, session, "board")
    data = json.loads((board / "calibration.json").read_text())
    print("Inspect overlay.png, square_overlay.png and wrist images in", board)
    print("Sheet offset (mm)", data["checker_fit"]["board_offset_mm"])
    state = json.loads((board / "capture.json").read_text())["state"]
    for arm, home in zip(("left_arm", "right_arm") if args.task == "sort" else ("right_arm",),
                         c.HOMES[args.task]):
        delta = [round(x-y, 2) for x, y in zip(state[arm], home)]
        print(arm, "difference from TA start (degrees, jaw %)", delta)
        if any(abs(x-y) > t for x, y, t in zip(state[arm], home, c.TA_SCAN.start_tolerance)):
            raise ValueError("Outside scan start tolerance. Verify starting pose with the TA.")
    if ui:
        wrists = sorted(board.glob("*wrist.png"))
        ui.inspect("Check board crosses, tape edges and wrist views",
                   [board / "overlay.png", board / "square_overlay.png", *wrists])
    else:
        confirm("Overlays aligned and camera views correct?")
    cfg["board"] = str(board)
    c.save_json(settings, cfg)
    selected.write_text(str(session))
    print("TA position saved.", session)
    return cfg


def auto(console, selected, ui=None):
    if not selected.exists():
        raise ValueError("Run --ta --position for this task and side first.")
    session = Path(selected.read_text())
    cfg = json.loads((session / "settings.json").read_text())
    print("TA registration", session, cfg)
    if ui:
        ui.confirm(f"Open the scan console for the {cfg['side']} arm? Keep the registered sheet and cameras fixed. "
                   "Select Sort in degree mode, check readiness and use Run policy when clear. "
                   "After the completed return, release the supported arms and close the console to fit.")
    else:
        confirm("Same station, sheet, cameras and followers unchanged since positioning?")
    # A failed retry must not silently export an older fit.
    (session / "validated-run.txt").unlink(missing_ok=True)
    print("Select", cfg["task"], "in the GUI. Leave Normalized off. Check readiness and inspect overlays.")
    print("Only Run policy after TA clearance. Esc stops commands. Torque may remain on.")
    print("Repeat for verification, then close the GUI for fitting.")
    folder = invoke(console, session, "scan-" + os.urandom(5).hex(), scan=True, ui=ui)
    runs = sorted(p.parent for p in folder.glob("*/scan_complete.json"))
    if not runs:
        raise ValueError("No complete scan. No fit attempted.")
    c.fit_wrist(runs[0], verify=runs[1] if len(runs) > 1 else None)
    (session / "validated-run.txt").write_text(str(runs[0].resolve()))
    print("Candidate only. No settings applied.", runs[0] / "wrist_fit.json")


def export_selected(root, task, output, *, station=False):
    """Combine the current task's accepted scans without opening devices."""
    devices = None
    runs = []
    for side in (("right", "left") if task == "sort" else ("right",)):
        selected = root / f"{task}-{side}.selected"
        if not selected.is_file():
            raise ValueError(f"No {task} {side} registration. Run --position and --auto for this side.")
        session = Path(selected.read_text())
        cfg = json.loads((session / "settings.json").read_text())
        if (cfg["task"], cfg["side"]) != (task, side):
            raise ValueError("Selected calibration belongs to a different task or side.")
        if devices is not None and devices != cfg["devices"]:
            raise ValueError("Sort scans use different camera, serial or follower settings.")
        devices = cfg["devices"]
        marker = session / "validated-run.txt"
        if not marker.is_file():
            raise ValueError(f"No validated scan for {task} {side}. Complete --auto first.")
        run = Path(marker.read_text())
        result = json.loads((run / "wrist_fit.json").read_text())
        if (result["task"], result["side"]) != (task, side) or not (run / "scan_complete.json").is_file():
            raise ValueError("Incomplete or mismatched scan.")
        runs.append(run)
    c.export_policy(runs[0], runs, output, station=station)
    if station:
        if __package__:
            from . import roll_fit
        else:
            import roll_fit
        for run in runs:
            roll_fit.analyze_ta(run)


class StationUI:
    def __init__(self):
        import tkinter as tk

        self.root = tk.Tk()
        self.root.withdraw()
        self.title = "TA station calibration"

    def ask(self, label, default=""):
        from tkinter import simpledialog

        value = simpledialog.askstring(self.title, label, initialvalue=default, parent=self.root)
        if not value or not value.strip():
            raise ValueError(f"Cancelled at {label}")
        return value.strip()

    def confirm(self, message):
        from tkinter import messagebox

        if not messagebox.askokcancel(self.title, message, parent=self.root):
            raise ValueError("Calibration cancelled.")

    def run_scan(self, cmd, env, folder, side):
        import tkinter as tk
        from tkinter import ttk

        window = tk.Toplevel(self.root)
        window.title(f"Calibration progress · {side} arm")
        status = tk.StringVar(master=window, value="In the scan console select Sort, check readiness, then Run policy.")
        ttk.Label(window, textvariable=status, padding=16, wraplength=480).pack()
        window.protocol("WM_DELETE_WINDOW", window.withdraw)
        process = subprocess.Popen(cmd, env=env)

        def poll():
            if process.poll() is not None:
                window.destroy()
                return
            if any(folder.glob("*/scan_complete.json")):
                status.set("Return complete. Once the arm is supported, release torque "
                           "in the scan console and close it to continue to the fit.")
            window.after(500, poll)

        window.after(0, poll)
        self.root.wait_window(window)
        if process.returncode:
            raise subprocess.CalledProcessError(process.returncode, cmd)

    def inspect(self, heading, paths):
        import tkinter as tk
        from tkinter import ttk

        window = tk.Toplevel(self.root)
        window.title(self.title)
        ttk.Label(window, text=heading).pack(pady=8)
        grid = ttk.Frame(window)
        grid.pack()
        for i, path in enumerate(paths):
            image = tk.PhotoImage(file=str(path))
            scale = max(1, (image.width() + 419) // 420)
            preview = image.subsample(scale)
            label = ttk.Label(grid, image=preview, text=path.stem, compound="top")
            label.image = preview
            label.grid(row=i // 2, column=i % 2, padx=4)
        accepted = tk.BooleanVar(master=window, value=False)

        def accept():
            accepted.set(True)
            window.destroy()

        ttk.Button(window, text="Accept views and continue", command=accept).pack(pady=4)
        ttk.Button(window, text="Cancel", command=window.destroy).pack()
        self.root.wait_window(window)
        if not accepted.get():
            raise ValueError("Views were not accepted.")


def station_pipeline(args, console, root):
    from tkinter import messagebox

    run = Path(tempfile.mkdtemp(prefix="station-", dir=root))
    ui = StationUI()
    devices = None
    try:
        for side in ("right", "left"):
            args.task, args.side = "sort", side
            ui.title = f"TA station calibration · {side} arm"
            selected = run / f"sort-{side}.selected"
            cfg = position(args, console, run, selected, ui=ui, devices=devices)
            devices, args.bar_mm = cfg["devices"], cfg["bar"]
            auto(console, selected, ui=ui)
        profile = run / "station.npz"
        export_selected(run, "sort", profile, station=True)
        launcher = HERE.parent / "team/run.py"
        if launcher.is_file():
            cmd = [sys.executable, str(launcher)]
            if args.policy:
                cmd.append(args.policy)
            cmd.extend(["--console", str(console.resolve()), "--alignment", str(profile)])
        elif args.policy:
            raise ValueError("The team policy launcher requires the project checkout.")
        else:
            cmd = [sys.executable, str(console.resolve()), str(HERE / "dummy_eval.py"), "--no-normalized"]
        for key, value in devices.items():
            cmd.extend(["--" + key, value])
        command = f"SO101_SCAN= SO101_ALIGNMENT={shlex.quote(str(profile))} {shlex.join(cmd)}"
        print("Evaluation command:", command, flush=True)
        messagebox.showinfo("Station calibration complete",
                            f"Validated both arms. Profile saved to {profile}. "
                            "The terminal has the evaluation command with these devices.", parent=ui.root)
    except (ValueError, OSError, subprocess.CalledProcessError) as exc:
        messagebox.showerror("Station calibration stopped", f"{exc}\nSession: {run}", parent=ui.root)
        raise
    finally:
        ui.root.destroy()


def main():
    parser = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--pipeline", action="store_true", help="Visually register and scan both Sort arms and export a station")
    mode.add_argument("--position", action="store_true", help="Two readiness-only captures")
    mode.add_argument("--auto", action="store_true", help="Open supervised scan GUI and fit on exit")
    mode.add_argument("--export", type=Path, help="Export selected validated fits, both arms for Sort")
    mode.add_argument("--export-station", type=Path, help="Combine both Sort fits for Lift, Stack and Sort")
    parser.add_argument("--task", choices=c.HOMES, default="lift")
    parser.add_argument("--side", choices=("left", "right"), default="right")
    parser.add_argument("--bar-mm", type=float)
    parser.add_argument("--console", type=Path, help="Path to robot_console.py")
    parser.add_argument("--policy", choices=("lift", "luca", "jonas", "stanley", "pi05"),
                        help="Team policy in the evaluation command after --pipeline")
    args = parser.parse_args()
    if args.policy and not args.pipeline:
        parser.error("--policy is used with --pipeline")
    if args.side == "left" and args.task != "sort":
        parser.error("Left requires Sort.")
    if not (args.position or args.pipeline) and args.bar_mm is not None:
        parser.error("Set the scale during --position.")
    root = Path(os.getenv("SO101_CALIB_DIR", "runs/ta-arm")).expanduser().resolve()
    if args.export_station:
        return export_selected(root, "sort", args.export_station, station=True)
    if args.export:
        return export_selected(root, args.task, args.export)
    console = args.console or console_path()
    if not console.is_file():
        parser.error("Cannot find robot_console.py")
    root.mkdir(parents=True, exist_ok=True)
    if args.pipeline:
        return station_pipeline(args, console, root)
    selected = root / f"{args.task}-{args.side}.selected"
    if args.position:
        position(args, console, root, selected)
    else:
        auto(console, selected)


if __name__ == "__main__":
    try:
        main()
    except (ValueError, OSError, EOFError, subprocess.CalledProcessError) as error:
        sys.exit(f"TA calibration stopped. {error}")
