"""Explore a frozen Lift reconstruction from movable or calibrated cameras."""
import argparse
from collections import OrderedDict
import os
import time

import cv2
import drjit as dr
import numpy as np
from omegaconf import OmegaConf

from so101.simulator.cameras import Orbit
from reconstruct_lift import advance_reference, lit_scene, rgb_frame_steps, sensor, world_meshes
from so101.config import compose_run
from so101.simulator.lift import LiftScene
from so101.simulator.ray_backend import configure_renderer


def review(cfg):
    variant = configure_renderer(cfg.renderer.backend)
    if variant == "llvm_ad_rgb":
        workers = cfg.review.cpu_workers
        if workers == "auto":
            workers = len(os.sched_getaffinity(0)) if hasattr(os, "sched_getaffinity") else os.cpu_count() or 1
        if type(workers) is not int or workers < 1:
            raise ValueError("review.cpu_workers must be auto or a positive integer")
        dr.set_thread_count(workers)
    if cfg.review.cached_frames < 0 or cfg.review.refine_idle_seconds < 0:
        raise ValueError("Cache capacity and idle time must be nonnegative")
    cache = OrderedDict()
    lift = LiftScene(run=cfg)
    for _ in range(cfg.cube_settle_steps):
        lift.scene.step()
    advance_reference(lift, cfg)
    meshes = world_meshes(lift, cfg.renderer)
    orbit = Orbit(cfg.review)
    free = lift.scene.add_camera("Review", lift.front.width, lift.front.height,
                                 np.deg2rad(cfg.review.fovy_deg), lift.front.near, lift.front.far)
    cameras = {"orbit": free, "front": lift.front, "wrist": lift.wrist}
    rigs = list(cfg.renderer.rigs)
    rig = rigs.index(cfg.review.rig)
    traced = lit_scene(meshes, cfg.renderer, cfg.renderer.rigs[rigs[rig]])
    preview = OmegaConf.merge(cfg.renderer, {"samples": cfg.review.preview_samples})
    view, dirty = "orbit", True
    pending = None
    refine_at = float("inf")
    title = "Lift reconstruction"
    cv2.namedWindow(title, cv2.WINDOW_AUTOSIZE)
    cv2.setMouseCallback(title, orbit.mouse)

    def display(bgr, samples):
        panel = cv2.copyMakeBorder(bgr, 0, 60, 0, 0, cv2.BORDER_CONSTANT, value=(28, 28, 28))
        labels = [f"{cfg.reference_phase}  /  {view}  /  {rigs[rig]}  /  {samples} spp",
                  "Drag: orbit | right-drag: pan | +/- zoom | O/F/W views | L light | H refine | Q quit"]
        for i, label in enumerate(labels):
            cv2.putText(panel, label, (9, bgr.shape[0] + 21 + 24*i),
                        cv2.FONT_HERSHEY_SIMPLEX, .43, (240, 240, 240), 1, cv2.LINE_AA)
        cv2.imshow(title, panel)

    try:
        while cv2.getWindowProperty(title, cv2.WND_PROP_VISIBLE) >= 1:
            if orbit.changed:
                view, dirty, orbit.changed = "orbit", True, False
            if dirty:
                # A changed viewpoint cancels the previous sample generator.
                pending = None
                refine_at = float("inf")
                free.entity.pose = orbit.pose()
                camera = cameras[view]
                cache_key = (view, rig, camera.global_pose.to_transformation_matrix().tobytes())
                mapping = lift.front_map if view == "front" else None
                if cache_key in cache:
                    cache.move_to_end(cache_key)
                    display(cache[cache_key], cfg.renderer.samples)
                else:
                    settings = preview
                    pending = rgb_frame_steps(traced, sensor(camera), camera, mapping, settings)
                dirty = False
            if pending is None and time.monotonic() >= refine_at:
                refine_at = float("inf")
                settings = cfg.renderer
                pending = rgb_frame_steps(traced, sensor(camera), camera, mapping, settings)
            if pending is not None:
                rgb = next(pending)
                if rgb is not None:
                    pending = None
                    bgr = cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR)
                    if settings is preview:
                        refine_at = time.monotonic() + cfg.review.refine_idle_seconds
                    else:
                        h = settings.denoise_strength
                        if h > 0:
                            bgr = cv2.fastNlMeansDenoisingColored(bgr, None, h, h)
                        cache[cache_key] = bgr
                        if len(cache) > cfg.review.cached_frames:
                            cache.popitem(last=False)
                    display(bgr, settings.samples)
            key = cv2.waitKey(1 if pending is not None else 20) & 255
            if key in (27, ord("q")):
                break
            if key in (ord("+"), ord("="), ord("-")):
                orbit.zoom(1.18 if key == ord("-") else 1 / 1.18)
            if key in (ord("o"), ord("f"), ord("w")):
                view = {ord("o"): "orbit", ord("f"): "front", ord("w"): "wrist"}[key]
                dirty = True
            elif key == ord("l"):
                rig = (rig + 1) % len(rigs)
                traced = lit_scene(meshes, cfg.renderer, cfg.renderer.rigs[rigs[rig]])
                dirty = True
            elif key == ord("h") and pending is None and refine_at < float("inf"):
                refine_at = 0
    finally:
        cv2.destroyAllWindows()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("overrides", nargs="*")
    review(compose_run("review_lift", parser.parse_args().overrides))
