"""Finite Figure 2 tabletop and synchronized Lift camera observations (metres)."""

import numpy as np

from .setup import compose_run, station_from
from .station import TabletopScene
from .objects import block_catalog, build_block


class LiftScene(TabletopScene):
    def __init__(self, seed=None, station=None, run=None):
        if run is None:
            run = compose_run("render_lift")
        if station is None:
            station = station_from(run.setup)
        if seed is None:
            seed = run.seed
        super().__init__(station, run.arm_settle_steps)

        # Sample the center inside the clear right-hand rectangle, inset by half a cube.
        block = block_catalog(station.objects)[run.block]
        half = np.array(block.size_cm[:2]) / 200
        lower, upper = station.layout.right_zone
        xy = np.random.default_rng(seed).uniform(lower + half, upper - half)
        self.cube = build_block(self.scene, block, xy, station.objects)
