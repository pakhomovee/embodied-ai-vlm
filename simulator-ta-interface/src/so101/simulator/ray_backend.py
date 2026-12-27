"""Backend selection for the optional Mitsuba renderer."""

import warnings

import drjit as dr
import mitsuba as mi


# Prefer a native GPU path tracer, then the vectorized CPU renderer.
_BACKENDS = {
    "mitsuba_cuda": ("cuda_ad_rgb", "CUDA"),
    "mitsuba_metal": ("metal_ad_rgb", "Metal"),
    "mitsuba_llvm": ("llvm_ad_rgb", "LLVM"),
}


def configure_renderer(backend):
    if backend != "auto" and backend not in _BACKENDS:
        raise ValueError(f"Unknown path-tracing backend: {backend}")

    candidates = _BACKENDS if backend == "auto" else [backend]
    failures = []
    for candidate in candidates:
        variant, device = _BACKENDS[candidate]
        jit_backend = getattr(dr.JitBackend, device, None)
        if variant not in mi.variants() or jit_backend is None or not dr.has_backend(jit_backend):
            failures.append(f"{variant} unavailable")
            continue
        try:
            mi.set_variant(variant)
            # Exercise the ray accelerator as well as the JIT driver. Reading
            # the distance synchronizes the device before we accept the backend.
            scene = mi.load_dict({"type": "scene", "probe": {"type": "sphere"}})
            hit = scene.ray_intersect(mi.Ray3f([0, 0, -3], [0, 0, 1]))
            if abs(float(hit.t[0]) - 2) > 1e-4:
                raise RuntimeError("ray intersection probe failed")
        except (RuntimeError, ImportError) as exc:
            failures.append(f"{variant}: {exc}")
            if backend == "auto":
                warnings.warn(f"Skipping {variant}: {exc}", stacklevel=2)
            continue
        print(f"Mitsuba path tracer: {variant}", flush=True)
        return variant
    raise RuntimeError(f"No usable path tracer for {backend}: {', '.join(failures)}")
