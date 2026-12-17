"""Evaluate Lift and Stack from the terminal in isolated simulator processes."""

import csv
import json
import os
import subprocess
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from tempfile import TemporaryDirectory

ROOT = Path(__file__).resolve().parent
OUTPUT = ROOT / "lift_stack_terminal_results.csv"
CHROME_DRIVER = Path(
    "/Applications/Google Chrome.app/Contents/Frameworks/"
    "Google Chrome Framework.framework/Libraries/libvk_swiftshader.dylib"
)
CASES = [(task, seed) for task in ("lift", "stack") for seed in range(10)]
CASES.append(("stack", 75))
TIMEOUT_SECONDS = 240
WORKERS = 3

HEADLESS_SETUP = """
import sys

if sys.platform == "darwin":
    import ctypes
    import os

    root = os.getcwd()
    objc = ctypes.CDLL("/usr/lib/libobjc.A.dylib")
    ctypes.CDLL("/System/Library/Frameworks/AppKit.framework/AppKit")
    objc.objc_getClass.argtypes = [ctypes.c_char_p]
    objc.objc_getClass.restype = ctypes.c_void_p
    objc.sel_registerName.argtypes = [ctypes.c_char_p]
    objc.sel_registerName.restype = ctypes.c_void_p
    send = objc.objc_msgSend
    send.argtypes = [ctypes.c_void_p, ctypes.c_void_p]
    send.restype = ctypes.c_void_p
    app = send(objc.objc_getClass(b"NSApplication"), objc.sel_registerName(b"sharedApplication"))
    send(app, objc.sel_registerName(b"finishLaunching"))
    os.chdir(root)
"""

CHILD = HEADLESS_SETUP + """
from simulation import simulate

raise SystemExit(0 if simulate(sys.argv[1], seed=int(sys.argv[2]), display=False) else 2)
"""


def renderer_environment(build_dir):
    env = os.environ.copy()
    if sys.platform != "darwin":
        return env

    if not CHROME_DRIVER.is_file():
        raise SystemExit(f"SwiftShader was not found at {CHROME_DRIVER}")
    library = build_dir / "swiftshader_icd.dylib"
    subprocess.run(
        [
            "clang",
            "-dynamiclib",
            str(ROOT / "evaluation" / "swiftshader_icd.c"),
            "-o",
            str(library),
        ],
        check=True,
    )
    manifest = build_dir / "swiftshader_icd.json"
    manifest.write_text(
        json.dumps(
            {
                "file_format_version": "1.0.0",
                "ICD": {"library_path": str(library), "api_version": "1.0.5"},
            }
        ),
        encoding="utf-8",
    )
    env["FINAL_SWIFTSHADER_DRIVER"] = str(CHROME_DRIVER)
    env["VK_DRIVER_FILES"] = str(manifest)
    return env


def run_trial(task, seed, env):
    start = time.monotonic()
    try:
        child = subprocess.run(
            [sys.executable, "-u", "-c", CHILD, task, str(seed)],
            cwd=ROOT,
            env=env,
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            text=True,
            errors="replace",
            timeout=TIMEOUT_SECONDS,
            check=False,
        )
        result = {0: "pass", 2: "fail"}.get(child.returncode, "error")
        detail = ""
        if result == "error":
            detail = f"Simulator process exited {child.returncode}"
        output = child.stdout
    except subprocess.TimeoutExpired as exc:
        result = "timeout"
        detail = f"Exceeded {TIMEOUT_SECONDS} seconds"
        output = (exc.stdout or b"").decode(errors="replace")

    seconds = round(time.monotonic() - start, 2)
    print(f"{task} seed {seed} {result} ({seconds:.2f} s)", flush=True)
    return task, seed, result, seconds, detail, output


def main():
    with TemporaryDirectory(prefix="lift-stack-renderer-") as build_dir:
        env = renderer_environment(Path(build_dir))
        with OUTPUT.open("w", newline="", encoding="utf-8") as file:
            writer = csv.writer(file)
            writer.writerow(("task", "seed", "result", "seconds", "detail", "output"))
            print(f"Results at {OUTPUT}", flush=True)
            with ThreadPoolExecutor(max_workers=WORKERS) as workers:
                trials = [
                    workers.submit(run_trial, task, seed, env) for task, seed in CASES
                ]
                results = []
                for trial in trials:
                    row = trial.result()
                    results.append(row[2])
                    writer.writerow(row)
                    file.flush()

    for status in ("pass", "fail", "error", "timeout"):
        print(f"{status}: {results.count(status)}")
    return int(all(result != "pass" for result in results))


if __name__ == "__main__":
    raise SystemExit(main())
