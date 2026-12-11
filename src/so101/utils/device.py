def pick_device() -> str:
    """Choose a PyTorch compute device. Dependency-light environments use CPU."""
    try:
        import torch
    except ModuleNotFoundError as error:
        if error.name == "torch":
            return "cpu"
        raise

    if torch.cuda.is_available():
        return "cuda"
    if torch.backends.mps.is_available():
        return "mps"
    return "cpu"
