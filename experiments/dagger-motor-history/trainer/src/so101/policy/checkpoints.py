"""Portable weights for the single policy and the three-member ensemble."""


def save_ensemble_weights(checkpoint, path):
    from safetensors.torch import save_file

    actors = checkpoint["actors"]
    if len(actors) != 3 or not actors[0] or any(a.keys() != actors[0].keys() for a in actors):
        raise ValueError("Expected three matching policy state dictionaries")
    tensors = {
        f"actors.{index}.{key}": value.contiguous()
        for index, actor in enumerate(actors)
        for key, value in actor.items()
    }
    save_file(tensors, str(path), metadata={
        "format": "pt",
        "architecture": "EnsemblePolicy",
        "switch_seed": str(checkpoint["switch_seed"]),
    })


def load_policy_weights(path):
    """Return the same inference keys as the corresponding PyTorch checkpoint."""
    from safetensors import safe_open

    with safe_open(str(path), framework="pt", device="cpu") as f:
        metadata = f.metadata() or {}
        if metadata.get("architecture") != "EnsemblePolicy":
            if any(key.startswith("actors.") for key in f.keys()):
                raise ValueError("Ensemble weights require architecture and switch seed metadata")
            return {"actor": {key: f.get_tensor(key) for key in f.keys()}}
        actors = [{}, {}, {}]
        for key in f.keys():
            prefix, index, name = key.split(".", 2)
            if prefix != "actors" or index not in ("0", "1", "2") or not name:
                raise ValueError(f"Unexpected ensemble tensor {key}")
            actors[int(index)][name] = f.get_tensor(key)
    if not actors[0] or any(a.keys() != actors[0].keys() for a in actors):
        raise ValueError("Incomplete ensemble")
    return {"actors": actors, "switch_seed": int(metadata["switch_seed"])}
