"""TA console file entry point. The console selects the task via its prompt."""
from pathlib import Path
import sys

# The TA adapter loads this file by path without setting a package.
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
try:
    from scripted_policy.real import DummyPolicy, DummyPolicyConfig
finally:
    sys.path.pop(0)
