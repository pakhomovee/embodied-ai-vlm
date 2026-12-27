"""Compare on-demand and standard console images at identical physics states."""
import sys

import numpy as np

from benchmark import ROOT, TASKS, CurrentImages

sys.path.insert(0, str(ROOT))
import run

if __name__ == "__main__":
    if sys.platform == "darwin":
        import mac_offscreen
        mac_offscreen.prepare()
    run.SHOW_3D = False
    controller = run.SimController()
    for task in TASKS:
        controller.set_simulation_task(task)
        station = controller.simulation
        try:
            station.reset(task)
            full = controller.images(task)
            lazy = CurrentImages(controller, task)
            assert set(full) == set(lazy)
            for key in full:
                np.testing.assert_array_equal(full[key], lazy[key])
            print(task, "identical", list(full), flush=True)
        finally:
            station.close()
