"""Use the existing TA backend, calibration helpers and robot kinematics."""
from pathlib import Path

_home = Path(__file__).resolve().parent
__path__.append(str(_home.parents[1] / "simulator-ta-interface" / "scripted_policy"))

# The backend loads its JSON profiles relative to ROOT. This package runs
# in the hardware console process and uses the home profiles.
from . import backend

backend.ROOT = _home
