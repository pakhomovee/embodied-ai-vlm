"""Desktop launcher. Keep Tk and simulation rendering in separate processes."""

import json
import math
import os
import secrets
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
                ("Grasp", ["Automatic", "Overhead", "Side", "Steep side if needed"]),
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
        ttk.Label(card, text="Joint noise (±°)").grid(row=8, column=0, sticky="w", pady=6)
        self.noise = tk.StringVar(value="0")
        self.noise_entry = ttk.Entry(card, textvariable=self.noise, width=27)
        self.noise_entry.grid(row=8, column=1, sticky="ew")
        ttk.Label(card, text="Seed").grid(row=9, column=0, sticky="w", pady=6)
        self.seed = ttk.Entry(card, width=27)
        self.seed.grid(row=9, column=1, sticky="ew")
        self.hint = ttk.Label(card, wraplength=355, justify="left", width=45)
        self.hint.grid(row=10, columnspan=2, sticky="w", pady=16)
        self.start = ttk.Button(card, command=self.launch)
        self.start.grid(row=11, columnspan=2, sticky="ew")
        self.status = ttk.Label(card, text="Ready", wraplength=355)
        self.status.grid(row=12, columnspan=2, sticky="w", pady=(12, 0))
        self.noise.trace_add("write", lambda *_: self.refresh())
        self.refresh()

    def joint_noise(self):
        if self.backend == "sim" and self.operation in ("Lift", "Stack"):
            bound = float(self.noise.get().strip() or "0")
            if not math.isfinite(bound) or bound < 0:
                raise ValueError("Invalid joint noise bound")
            return bound
        return 0.0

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
        noise_enabled = self.backend == "sim" and self.operation in ("Lift", "Stack")
        self.noise_entry.configure(state="normal" if noise_enabled and not self.child else "disabled")
        try:
            noisy = self.joint_noise() > 0
        except ValueError:
            noisy = False
        seeded = self.backend == "sim" and not manual and (f["Scene"].current() == 1 or noisy)
        self.seed.configure(state="normal" if seeded and not self.child else "disabled")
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
        try:
            noise = self.joint_noise()
        except ValueError:
            self.status.configure(text="Joint noise must be a finite, non-negative number.")
            return
        seed = None
        if self.seed.instate(("!disabled",)):
            value = self.seed.get().strip()
            if value and (not value.isascii() or not value.isdecimal()):
                self.status.configure(text="Seed must be a non-negative integer.")
                return
            seed = int(value) if value else secrets.randbits(32)
            if not value:
                self.seed.insert(0, str(seed))
        options = dict(
            task=self.operation.split()[0].lower(),
            profile=f["Profile"].get(),
            side=f["Calibrate arm"].get().lower(),
            mode=["auto", "safe", "unsafe", "steep_side"][f["Grasp"].current()],
            color=f["Right zone"].get().lower(),
            random=bool(f["Scene"].current()),
            seed=seed,
            joint_noise_bound_deg=noise,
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
        self.status.configure(text=f"Running{' with seed ' + str(seed) if seed is not None else ''}. Use Esc in the active window to stop.")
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
