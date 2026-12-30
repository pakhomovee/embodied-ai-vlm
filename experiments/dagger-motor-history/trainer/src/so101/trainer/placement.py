"""Optional independent placement variation on top of non-nominal native draws."""
import numpy as np

FIRST = 100_600_000    # first seed of collection round 3
ARM_MM = (7., 7., 5.5)
WRIST_MM = 2.5
FRACTION = 1./3

def extend(env, offsets, seed):
    domain = env.domain
    if seed < FIRST or domain.get("profile") != "sim2real_only":
        return
    # Disjoint streams keep placement independent of each other, the motor,
    # camera/physics base draws and the task. Preserve the native nominal resets.
    base, lens = (np.random.default_rng([seed, 942, key]) for key in (1,2))
    arms = {}
    wrists = {}
    if domain['physics'] and base.random() < FRACTION:
        for side in env.arms:
            shift = base.uniform(-1.,1.,3) * ARM_MM
            cfg = env.station.arm.ta[side]
            cfg.root_delta_world_mm = (np.asarray(cfg.root_delta_world_mm)+shift).tolist()
            arms[side] = shift.tolist()
    if domain['cameras'] and lens.random() < FRACTION:
        for side in env.arms:
            shift = lens.uniform(-WRIST_MM,WRIST_MM,3)
            pose = offsets[side+'_wrist']
            pose[:3] = (np.asarray(pose[:3])+shift/1000.).tolist()
            wrists[side] = shift.tolist()
    domain['extra_mount_mm'] = arms
    domain['extra_wrist_mm'] = wrists
