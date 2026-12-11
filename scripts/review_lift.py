"""Explore a frozen Lift reconstruction from movable or calibrated cameras."""
import argparse

import cv2
import mitsuba as mi
import numpy as np
from omegaconf import OmegaConf

from gallery import look_at
from reconstruct_lift import advance_reference, lit_scene, rgb_frame, sensor, world_meshes
from so101.config import compose_run
from so101.simulator.lift import LiftScene


class Orbit:
    def __init__(self, cfg):
        self.target = np.array(cfg.focus_m, dtype=float)
        self.distance = cfg.distance_m
        self.yaw, self.elevation = np.deg2rad([cfg.yaw_deg, cfg.elevation_deg])
        self.last = None
        self.changed = False

    def pose(self):
        radial = np.array([np.cos(self.yaw) * np.cos(self.elevation),
                           np.sin(self.yaw) * np.cos(self.elevation), np.sin(self.elevation)])
        return look_at(self.target + self.distance * radial, self.target)

    def zoom(self, factor):
        self.distance = float(np.clip(self.distance * factor, 0.045, 3))
        self.changed = True

    def mouse(self, event, x, y, flags, _):
        if event in (cv2.EVENT_LBUTTONDOWN, cv2.EVENT_RBUTTONDOWN):
            self.last = (x, y)
        elif event in (cv2.EVENT_LBUTTONUP, cv2.EVENT_RBUTTONUP):
            self.last = None
        elif event == cv2.EVENT_MOUSEMOVE and self.last is not None:
            dx, dy = x - self.last[0], y - self.last[1]
            self.last = (x, y)
            if flags & cv2.EVENT_FLAG_RBUTTON:
                axes = self.pose().to_transformation_matrix()
                self.target += (dx * axes[:3, 1] + dy * axes[:3, 2]) * self.distance * .002
            elif flags & cv2.EVENT_FLAG_LBUTTON:
                self.yaw -= dx * .008
                self.elevation = np.clip(self.elevation + dy * .008, -1.50, 1.50)
            self.changed = True


def review(cfg):
    mi.set_variant("llvm_ad_rgb")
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
    view, refine, dirty = "orbit", False, True
    title = "Lift reconstruction"
    cv2.namedWindow(title, cv2.WINDOW_AUTOSIZE)
    cv2.setMouseCallback(title, orbit.mouse)
    try:
        while cv2.getWindowProperty(title, cv2.WND_PROP_VISIBLE) >= 1:
            if orbit.changed:
                view, dirty, refine, orbit.changed = "orbit", True, False, False
            if dirty:
                free.entity.pose = orbit.pose()
                camera = cameras[view]
                settings = cfg.renderer if refine else preview
                rgb = rgb_frame(traced, sensor(camera), camera,
                                lift.front_map if view == "front" else None, settings)
                bgr = cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR)
                if refine and settings.denoise_strength > 0:
                    h = settings.denoise_strength
                    bgr = cv2.fastNlMeansDenoisingColored(bgr, None, h, h)
                panel = cv2.copyMakeBorder(bgr, 0, 60, 0, 0, cv2.BORDER_CONSTANT, value=(28, 28, 28))
                labels = [f"{cfg.reference_phase}  /  {view}  /  {rigs[rig]}  /  {settings.samples} spp",
                          "Drag: orbit | right-drag: pan | +/- zoom | O/F/W views | L light | H refine | Q quit"]
                for i, label in enumerate(labels):
                    cv2.putText(panel, label, (9, bgr.shape[0] + 21 + 24*i),
                                cv2.FONT_HERSHEY_SIMPLEX, .43, (240, 240, 240), 1, cv2.LINE_AA)
                cv2.imshow(title, panel)
                print(f"Displayed {labels[0]}", flush=True)
                dirty = False
            key = cv2.waitKey(20) & 255
            if key in (27, ord("q")):
                break
            if key in (ord("+"), ord("="), ord("-")):
                orbit.zoom(1.18 if key == ord("-") else 1 / 1.18)
            if key in (ord("o"), ord("f"), ord("w")):
                view = {ord("o"): "orbit", ord("f"): "front", ord("w"): "wrist"}[key]
                dirty, refine = True, False
            elif key == ord("l"):
                rig = (rig + 1) % len(rigs)
                traced = lit_scene(meshes, cfg.renderer, cfg.renderer.rigs[rigs[rig]])
                dirty, refine = True, False
            elif key == ord("h"):
                dirty, refine = True, True
    finally:
        cv2.destroyAllWindows()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("overrides", nargs="*")
    review(compose_run("review_lift", parser.parse_args().overrides))
