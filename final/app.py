"""Desktop launcher. Keep Tk and simulation rendering in separate processes."""

import json
import os
from pathlib import Path
import subprocess
import sys
import tkinter as tk
from tkinter import ttk

ROOT = Path(__file__).resolve().parent
TASKS = {
    "Manual calibration": "Adjust joint offsets and base position. Edits save to the selected profile.",
    "Lift": "Raise the red cube at least 5 cm using the right arm.",
    "Stack": "Place red on green with the right arm.",
    "Sort": "Each arm moves one cube from the middle to its outer zone. The other color goes left.",
}


class Launcher:
    def __init__(self, root):
        self.root = root
        self.child = None
        root.title("SO-101   /   Track 1")
        root.resizable(False, False)
        root.protocol("WM_DELETE_WINDOW", self.close)
        card = ttk.Frame(root, padding=24)
        card.pack()
        ttk.Label(
            card, text="Track 1   /   SO-101", font=("Helvetica", 20, "bold")
        ).grid(row=0, columnspan=2, sticky="w", pady=(0, 16))
        self.fields = {}
        for idx, (label, values) in enumerate(
            [
                ("Execution", ["Simulator", "Real robot"]),
                ("Operation", list(TASKS)),
                ("Profile", ["default"]),
                ("Calibrate arm", ["Right", "Left"]),
                ("Grasp", ["Automatic", "Overhead", "Side"]),
                ("Right zone", ["Red", "Green"]),
                ("Scene", ["Reference", "Random"]),
            ],
            1,
        ):
            ttk.Label(card, text=label).grid(row=idx, column=0, sticky="w", pady=6)
            field = ttk.Combobox(card, values=values, width=24, state="readonly")
            field.grid(row=idx, column=1, sticky="ew")
            field.current(0)
            field.bind("<<ComboboxSelected>>", self.refresh)
            self.fields[label] = field
        self.hint = ttk.Label(card, wraplength=355, justify="left", width=45)
        self.hint.grid(row=8, columnspan=2, sticky="w", pady=16)
        self.start = ttk.Button(card, command=self.launch)
        self.start.grid(row=9, columnspan=2, sticky="ew")
        self.status = ttk.Label(card, text="Ready", wraplength=355)
        self.status.grid(row=10, columnspan=2, sticky="w", pady=(12, 0))
        self.refresh()

    def refresh(self, event=None):
        f = self.fields
        self.backend = "sim" if f["Execution"].current() == 0 else "real"
        self.operation = f["Operation"].get()
        manual = self.operation == "Manual calibration"
        profile = f["Profile"]
        paths = ROOT / "calibration" / "profiles" / self.backend
        names = sorted(p.stem for p in paths.glob("*.json"))
        profile.configure(values=names)
        if profile.get() not in names:
            profile.set("default")
        enabled = {
            "Calibrate arm": manual,
            "Grasp": not manual,
            "Right zone": self.operation == "Sort",
            "Scene": not manual and self.backend == "sim",
        }
        for name, field in f.items():
            field.configure(
                state="readonly"
                if enabled.get(name, True) and not self.child
                else "disabled"
            )
        self.hint.configure(text=TASKS[self.operation])
        label = (
            "Open robot console"
            if self.backend == "real"
            else "Open calibration"
            if manual
            else "Run simulation"
        )
        self.start.configure(text=label, state="disabled" if self.child else "normal")

    def launch(self):
        f = self.fields
        options = dict(
            task=self.operation.split()[0].lower(),
            profile=f["Profile"].get(),
            side=f["Calibrate arm"].get().lower(),
            mode=["auto", "safe", "unsafe"][f["Grasp"].current()],
            color=f["Right zone"].get().lower(),
            random=bool(f["Scene"].current()),
        )
        if self.backend == "real":
            args = ["console/robot_console.py"]
        elif options["task"] == "manual":
            args = ["-m", "calibration.simulate"]
        else:
            args = ["simulation.py"]
        self.child = subprocess.Popen(
            [sys.executable, "-u", *args],
            cwd=ROOT,
            env=dict(os.environ, TRACK1=json.dumps(options)),
        )
        self.status.configure(text="Running. Use Esc in the active window to stop.")
        self.refresh()
        self.poll()

    def poll(self):
        code = self.child.poll()
        if code is None:
            self.root.after(200, self.poll)
            return
        self.child = None
        self.refresh()
        scored = self.backend == "sim" and self.operation != "Manual calibration"
        result = {
            0: "Simulation passed" if scored else "Closed",
            2: "Simulation did not pass",
            3: "Stopped",
        }
        self.status.configure(
            text=result.get(code, "Run failed. See the terminal for details.")
        )

    def close(self):
        if self.child:
            self.status.configure(text="Close the active session first.")
        else:
            self.root.destroy()


if __name__ == "__main__":
    root = tk.Tk()
    Launcher(root)
    root.mainloop()
