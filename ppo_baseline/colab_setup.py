"""Install learner dependencies without replacing Colab's JAX/CUDA stack."""
import importlib.metadata as metadata
from pathlib import Path
import subprocess
import sys
import tempfile


def main():
    gpu = subprocess.check_output(
        ["nvidia-smi", "--query-gpu=name", "--format=csv,noheader"], text=True).strip()
    print("GPU:", gpu, flush=True)
    constraints = []
    for package in ("jax", "jaxlib", "jax-cuda12-plugin", "jax-cuda12-pjrt",
                    "jax-cuda13-plugin", "jax-cuda13-pjrt"):
        try:
            constraints.append(f"{package}=={metadata.version(package)}")
        except metadata.PackageNotFoundError:
            pass
    if not any(line.startswith("jax==") for line in constraints):
        raise SystemExit("This launcher expects Colab's preinstalled JAX GPU environment.")
    with tempfile.TemporaryDirectory() as directory:
        constraint = Path(directory) / "constraints.txt"
        constraint.write_text("\n".join(constraints) + "\n")
        subprocess.run([sys.executable, "-m", "pip", "install", "-c", str(constraint),
                        "-r", str(Path(__file__).with_name("requirements.txt"))], check=True)
    subprocess.run([sys.executable, "-c",
        "import jax; print(jax.devices()); assert jax.devices()[0].platform == 'gpu', 'JAX cannot see GPU'"],
        check=True)


if __name__ == "__main__":
    main()
