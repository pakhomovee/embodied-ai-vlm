"""Initialize the Vulkan driver search path before creating a SAPIEN renderer."""
import os
from pathlib import Path
import sys


def _configure_moltenvk():
    if sys.platform != "darwin" or any(os.environ.get(key) for key in
                                       ("VK_DRIVER_FILES", "VK_ICD_FILENAMES", "VK_ADD_DRIVER_FILES")):
        return
    default_prefix = "/opt/homebrew" if os.uname().machine == "arm64" else "/usr/local"
    prefix = Path(os.environ.get("HOMEBREW_PREFIX") or default_prefix)
    manifest = prefix / "etc/vulkan/icd.d/MoltenVK_icd.json"
    if manifest.is_file():
        os.environ["VK_ADD_DRIVER_FILES"] = str(manifest)


_configure_moltenvk()
