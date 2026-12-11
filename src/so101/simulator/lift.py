"""Finite Figure 2 tabletop and synchronized Lift camera observations (metres)."""

import cv2
import numpy as np
import sapien

from .cameras import add_front_camera, add_wrist_camera
from .setup import compose_run, station_from
from .station import build_followers, build_table, configure_scene
from .objects import block_catalog, build_block, build_tape


class LiftScene:
    def __init__(self, seed=None, station=None, run=None):
        if run is None:
            run = compose_run("render_lift")
        if station is None:
            station = station_from(run.setup)
        if seed is None:
            seed = run.seed
        self.scene = sapien.Scene()
        configure_scene(self.scene, station.scene)

        self.table = build_table(self.scene, station.layout)
        self.tape = build_tape(self.scene, station.layout)
        self.right, self.left = build_followers(self.scene, station.layout, station.arm)
        add_wrist_camera(self.scene, self.left, station.cameras)
        self.wrist = add_wrist_camera(self.scene, self.right, station.cameras)
        self.front, self.front_map = add_front_camera(self.scene, station)

        # Let both mounted arms settle into their drive targets before spawning the cube.
        for _ in range(run.arm_settle_steps):
            self.scene.step()

        # Sample the center inside the clear right-hand rectangle, inset by half a cube.
        block = block_catalog(station.objects)[run.block]
        half = np.array(block.size_cm[:2]) / 200
        lower, upper = station.layout.right_zone
        xy = np.random.default_rng(seed).uniform(lower + half, upper - half)
        self.cube = build_block(self.scene, block, xy, station.objects)

    def images(self):
        """Both RGB uint8 images are exposed at the same physics state."""
        self.scene.update_render()
        result = {}
        for role, camera in (("front", self.front), ("wrist", self.wrist)):
            camera.take_picture()
            color = camera.get_picture("Color")[:, :, :3]
            image = (color.clip(0, 1) * 255).astype(np.uint8)
            if role == "front":
                image = cv2.remap(image, self.front_map, None, cv2.INTER_LINEAR,
                                  borderMode=cv2.BORDER_REPLICATE)
            result[role] = image
        return result
