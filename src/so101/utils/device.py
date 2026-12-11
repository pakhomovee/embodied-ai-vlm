from so101.config import compose_run


def pick_device(priority=None) -> str:
    """Choose a PyTorch compute device. Dependency-light environments use CPU."""
    try:
        import torch
    except ModuleNotFoundError as error:
        if error.name == "torch":
            return "cpu"
        raise

    if priority is None:
        priority = compose_run("compute").priority
    for device in priority:
        if device == "cpu" or (device == "cuda" and torch.cuda.is_available()):
            return device
        if device == "mps" and torch.backends.mps.is_available():
            return device
    raise RuntimeError(f"No available device in {list(priority)}")
