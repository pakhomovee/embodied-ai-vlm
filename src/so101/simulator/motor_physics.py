"""Analytic SO-101 servos for the TA station. No hardware or policy dependency.

Use make_physical_env(task) or prepare_station(env) before the first reset.
The normal environment step method uses this profile. A servo computes the
reference of a finite-force drive. PhysX owns link positions and velocities,
all contacts, and the encoder readings returned to the caller.
"""

import json
from functools import lru_cache
from pathlib import Path

import numpy as np
from omegaconf import open_dict

from .motor_contact import JawLimit, configure_pad

JOINTS = (
    "shoulder_pan",
    "shoulder_lift",
    "elbow_flex",
    "wrist_flex",
    "wrist_roll",
    "gripper",
)
# Same encoder limits as the tracking benchmark. A mounting correction
# also changes the transformation from encoder angles to URDF coordinates.
_TRAVEL = {1: (0, -4.5), 3: (1, 8.0)}


@lru_cache(maxsize=1)
def _calibration():
    return json.loads(Path(__file__).with_suffix(".json").read_text())


def make_physical_env(task, *, capture_images=True):
    """Return an ordinary seeded task environment with the physical drive.

    The argument to env.step is a flat vector of absolute encoder targets in
    degrees, then jaw percent, repeated left then right for Sort. The environment
    samples its usual initial objects. No TA recording is needed for a policy.
    """
    from so101.config import compose_run
    from .lift_env import LiftEnv
    from .sort_env import SortEnv
    from .stack_env import StackEnv

    classes = {"lift": LiftEnv, "stack": StackEnv, "sort": SortEnv}
    if task not in classes:
        raise ValueError(f"Expected one of {tuple(classes)}")
    config = compose_run(
        f"{task}_env", ["setup=station_8490", f"+wrist_fit@setup={task}"]
    )
    env = classes[task](config)
    env.capture_images = capture_images
    return prepare_station(env)


def prepare_station(env):
    """Apply the fixed mount, jaw and lens calibration to a fresh wrist_fit station.

    Call once, before reset, so the first observation already has the right
    geometry and no state is rewritten when control starts. The saved offsets
    allow offline comparisons with the preceding station as well.
    """
    if getattr(env, "_physical_station", None) is not None:
        return env
    if env.world is not None:
        raise RuntimeError(
            "Prepare the physical station before resetting the environment"
        )
    if "ta" not in env.station.arm or env.arms not in (("right",), ("left", "right")):
        raise ValueError("The physical drive requires TA followers")
    params = _calibration()
    if env.task not in params["stations"]:
        raise ValueError("Unrecognized TA station for the physical drive")
    mounts = params["stations"][env.task]
    old = {}
    for side in env.arms:
        cfg = env.station.arm.ta[side]
        mount = mounts[side]
        if not all(
            key in cfg for key in (
                *mount["correction"], "lower_pct", "wrist_focal_px", "wrist_k1"
            )
        ) or not np.allclose(
            cfg.joint_delta_deg, mount["nominal_joint_deg"], atol=1.e-5, rtol=0
        ):
            raise ValueError("Use the TA station with wrist_fit for the physical drive")
        old[side] = {k: np.asarray(cfg[k], dtype=float) for k in mount["correction"]}

    for side, base in old.items():
        cfg = env.station.arm.ta[side]
        for key, delta in mounts[side]["correction"].items():
            cfg[key] = (base[key] + delta).tolist()
        cfg.lower_pct = params[side]["jaw_lower_pct"]
        with open_dict(cfg):
            cfg.flex_stiffness = params["jaw"]["pad_home_stiffness"]
            cfg.pad_limits_m = params["jaw"]["pad_limits_m"]
    env._cube_edge_mm = params["materials"]["edge_mm"]
    # The idle arm also has the same two-piece housing in the single-arm scenes.
    for cfg in env.station.arm.ta.values():
        with open_dict(cfg):
            cfg.split_housing = True
    with open_dict(env.station.scene):
        env.station.scene.bounce_threshold_m_s = _calibration()["bounce_threshold_m_s"]
    env._physical_station = old
    return env


def _configure_joints(drive, side, params, correction):
    arm = params["arm"]
    drive.arm.set_solver_position_iterations(arm["solver_position_iterations"])
    shift = correction["joint_delta_deg"]
    for i, joint in enumerate(drive.joints[:5]):
        if i in _TRAVEL:
            bound, travel = _TRAVEL[i]
            change = travel + shift[i]
            limits = joint.get_limits().copy()
            limits[0, bound] += np.deg2rad(change)
            joint.set_limits(limits)
            drive.limits[i, bound] += change
        joint.set_drive_properties(
            arm["stiffness"][i],
            arm["damping"][i],
            force_limit=arm["torque_limit_nm"][i],
        )
        joint.set_armature([arm["inertia"]])
        # Model friction at the motor instead of adding an extra link drag.
        joint.set_friction(0.0)
    jaw = drive.joints[5]
    spring = params["jaw"]["stiffness"]
    damping = (
        jaw.damping * params[side]["jaw"]["damping_ratio"] * (spring / jaw.stiffness)
    )
    jaw.set_drive_properties(
        spring, damping, force_limit=params["jaw"]["torque_limit_nm"]
    )


def _materials(env, values):
    """Static friction, dynamic friction and restitution for each material pair."""
    make = env.world.scene.create_physical_material
    for cube in env.cubes.values():
        cube.shape.physical_material = make(*values["box"])
        cube.shape.contact_offset = values["box_offset_m"]
        # The reference box uses 1000 kg/m³. Retain its inertia to mass ratio.
        ratio = values["cube_density_kg_m3"]/1000
        cube.body.inertia = cube.body.inertia * ratio
        cube.body.mass = cube.body.mass * ratio
    top = make(*values["table"])
    for shape in env.table_body.get_collision_shapes():
        shape.physical_material = top
        shape.contact_offset = values["box_offset_m"]
    for drive in env.drives.values():
        for link in drive.arm.links:
            if link.name in ("gripper_link", "moving_jaw_so101_v1_link"):
                for shape in link.get_collision_shapes():
                    shape.physical_material = make(*values["pad"])
                    shape.contact_offset = values["pad_offset_m"]


def _outside(error, half_width):
    """Signed displacement after the specified free travel is taken up."""
    return error - np.clip(error, -half_width, half_width)


class _Motor:
    """One follower. Angles use degrees, opening uses percentage points.

    The rotor evolves under viscous damping and a load-dependent breakaway
    torque. Friction drops toward its sliding value as the command starts
    moving. The compliant transmission can be backdriven by the physical link.
    The jaw is a separate, finite-torque position drive. It gets no prediction
    of the object's width or of when a grasp should occur.
    """

    def __init__(self, drive, side, params):
        self.drive = drive
        self.p = {
            k: np.array(v)
            for k, v in params[side].items()
            if k not in ("jaw", "jaw_lower_pct")
        }
        self.jaw = params[side]["jaw"]
        self.support = np.zeros(5)
        # Approximate free motion of the overdamped jaw over eight 240 Hz
        # steps. The lag relative to this reference estimates load.
        self.free_fraction = self.jaw["free_fraction"]
        self.jaw_deflection = 0.0
        initial = drive.read().astype(float)
        # The identified compliance is total compliance seen at the encoder.
        # The output spring already bends under gravity in PhysX. Subtract its
        # contribution at the motor so the load is counted exactly once.
        self.spring = np.rad2deg(1 / np.asarray(params["arm"]["stiffness"]))
        load = self._gravity_torque()
        self.rotor = initial[:5] + self.spring * load
        self.start = drive.model_angles(np.r_[self.rotor, initial[5]]).astype(
            drive.arm.qpos.dtype
        )
        self.speed = np.zeros(5)
        self.flex = load * self.p["compliance_deg_per_nm"]
        self.play = initial[:5] + self.flex - self.p["offset_deg"]
        self.play -= self._angular_load(initial[:5])
        self.command = self.play.copy()
        self.free_opening = self.opening = initial[5]
        self.jaw_input = self.opening - self.jaw["offset_pp"]
        delay = np.r_[self.p["delay_steps"], self.jaw["delay_steps"]]
        self.whole = np.floor(delay).astype(int)
        self.fraction = delay - self.whole
        self.channels = np.arange(6)
        self.history = np.tile(
            np.r_[self.play, self.opening], (self.whole.max() + 2, 1)
        )

    def _angular_load(self, measured):
        # One bounded harmonic per joint for changes in cable/elastic loading.
        q = np.deg2rad(measured)
        return self.p["sine_deg"] * np.sin(q) + self.p["cosine_deg"] * (1 - np.cos(q))

    def _gravity_torque(self):
        drive = self.drive
        gravity = drive.arm.compute_passive_force(True, False)[drive.indices[:5]]
        return gravity.astype(float)

    def _delayed(self, request):
        self.history[:-1] = self.history[1:].copy()
        self.history[-1] = np.clip(request, *self.drive.command_limits.T)
        now = self.history[-1 - self.whole, self.channels]
        previous = self.history[-2 - self.whole, self.channels]
        return now * (1 - self.fraction) + previous * self.fraction

    def _arm_target(self, request, measured):
        p = self.p
        self.play += _outside(request - self.play, p["play_deg"])
        change = np.clip(
            p["command_gain"] * (self.play - self.command),
            -p["slew_deg"],
            p["slew_deg"],
        )
        self.command += change
        load = self._gravity_torque()
        spring = self.spring * load
        # Residual link deflection includes inertial and contact loads. Use a
        # bounded, low-pass estimate of the resulting reaction at the output
        # spring. This uses only the last solved pose and our own rotor state.
        deflection = measured + spring - self.rotor
        limit = p["reaction_limit_nm"]
        reaction = np.clip(-deflection / self.spring, -limit, limit)
        self.support += p["reaction_gain"] * (reaction - self.support)
        demand = load + p["reaction_fraction"] * self.support
        self.flex += p["gravity_gain"] * (
            demand * p["compliance_deg_per_nm"] - self.flex
        )
        slip = abs(change) / (abs(change) + p["sliding_rate_deg"])
        center = self.command + p["offset_deg"] + spring - self.flex
        center -= (
            self.flex
            * slip
            * (p["sliding_compliance"] + p["sliding_curve"] * (1 - slip))
        )
        drag = p["breakaway_deg"] * (1 - p["sliding_fraction"] * slip)
        drag += (
            abs(self.flex)
            * p["load_friction"]
            * (1 - p["load_sliding_fraction"] * slip)
        )
        start = self.rotor + deflection * p["backdrive_fraction"]
        error = center - start + self.speed * p["momentum"]
        # Neighboring gravity torques capture the effect of mass distribution
        # errors in the distal links. Only shoulder and elbow have nonzero gains.
        error += self._angular_load(measured) + p["neighbor_deg_per_nm"] * np.roll(load, -1)
        slide = _outside(error, drag)
        slide += p["slip_gain_deg"] * slide / (abs(slide) + p["slip_scale_deg"])
        self.rotor = start + p["rotor_gain"] * slide
        self.speed = self.rotor - start
        return self.rotor

    def _jaw_target(self, request, measured):
        j = self.jaw
        self.protection.update(np.clip(self.opening, *self.drive.limits[5]), measured)
        cap = j["deflection_limit_pp"]
        error = np.clip(measured - self.free_opening, -cap, cap)
        self.jaw_deflection += j["deflection_gain"] * (error - self.jaw_deflection)
        change = np.clip(
            j["command_gain"] * (request - self.jaw_input), -j["slew_pp"], j["slew_pp"]
        )
        self.jaw_input += change
        width = j["play_pp"] * (
            1
            - j["sliding_fraction"] * abs(change) / (abs(change) + j["sliding_rate_pp"])
        )
        start = self.opening + j["backdrive_fraction"] * (measured - self.opening)
        goal = self.jaw_input + j["offset_pp"]
        goal += j["slow_feedback"] * self.jaw_deflection
        goal += j["fast_feedback"] * error
        self.opening = np.clip(start, goal - width, goal + width)
        target = np.clip(self.opening, *self.drive.limits[5])
        self.free_opening = measured + self.free_fraction * (target - measured)
        return target

    def advance(self, request):
        command = self._delayed(request)
        actual = self.drive.read().astype(float)
        return np.r_[
            self._arm_target(command[:5], actual[:5]),
            self._jaw_target(command[5], actual[5]),
        ]


class ServoBank:
    """Per-episode state shared only by the named simulated follower drives."""

    def __init__(self, env):
        if getattr(env, "_physical_station", None) is None:
            raise RuntimeError("Call motor_physics.prepare_station(env) before reset")
        if any(tuple(d.names) != JOINTS for d in env.drives.values()):
            raise ValueError("Expected SO-101 joint order")
        params = _calibration()
        self.phase = np.float64(params["arm"]["substep_phase"])
        _materials(env, params["materials"])
        self.motors = []
        for side in env.arms:
            drive = env.drives[side]
            self.motors.append(_Motor(drive, side, params))
            correction = params["stations"][env.task][side]["correction"]
            _configure_joints(drive, side, params, correction)
            configure_pad(drive, params[side]["jaw"], params["jaw"])
            self.motors[-1].protection = JawLimit(drive, params[side]["jaw"]["overload"])
        self.start = np.stack([motor.start for motor in self.motors])

    def predict(self, action):
        return np.stack(
            [motor.advance(u) for motor, u in zip(self.motors, action, strict=True)]
        )
