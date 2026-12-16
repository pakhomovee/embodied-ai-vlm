"""Run both Sort mappings and the two single-arm tasks without hardware."""

import traceback
from simulation import simulate

if __name__ == "__main__":
    failed = []
    for task, color in [
        ("lift", "red"),
        ("stack", "red"),
        ("sort", "red"),
        ("sort", "green"),
    ]:
        try:
            passed = simulate(task, color=color, display=False)
        except Exception:
            traceback.print_exc()
            passed = False
        print(task, color, "PASS" if passed else "FAIL")
        if not passed:
            failed.append((task, color))
    raise SystemExit(bool(failed))
