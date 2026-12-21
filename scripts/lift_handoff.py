"""Use the v2 Lift loop inside an existing simulation or read-only input session."""

import hashlib

import numpy as np

from scripts.check_course_home import JOINTS, POLICY, Controller
from scripts.lift_episode import MAX_LAG, MAX_LEAD, check_workspace
from scripts.lift_home import PROFILE, classify, normalized


def _calibrated_bound(field):
    return normalized(PROFILE, [PROFILE[joint][field] for joint in JOINTS])


# Compare in the units the console receives. Rounding to ticks first can let
# a fractional overrun through, and clamping a jaw to 0..100 would hide one.
CALIBRATION_LOW = _calibrated_bound("range_min")
CALIBRATION_HIGH = _calibrated_bound("range_max")


def require_calibrated_target(target):
    """Validate a whole course action in degrees and jaw percent without modifying it."""
    values = np.asarray(target)
    if values.shape != (len(JOINTS),):
        raise ValueError("Expected one six-joint Lift target")
    valid = (CALIBRATION_LOW <= values) & (values <= CALIBRATION_HIGH)
    if not valid.all():
        j = int(np.flatnonzero(~valid)[0])
        raise ValueError(
            f"{JOINTS[j]} target {values[j]} outside home_right calibration "
            f"[{CALIBRATION_LOW[j]}, {CALIBRATION_HIGH[j]}]"
        )


class CourseLiftController(Controller):
    """Same policy, history and degree convention for the simulator and live input monitor."""

    def __init__(self, correction, *, simulation=None):
        super().__init__({}, {}, submission=POLICY, simulation=simulation, normalized=False)
        self.correction = np.asarray(correction)
        if self.correction.shape != (6,) or not np.isfinite(self.correction).all() or self.correction[5]:
            raise ValueError("Expected five finite angle offsets and zero jaw correction")

    def action(self, observation, count):
        # Transform only the policy inputs and undo the transform on return.
        # Keep course Reset, encoder calibration and the gripper in console units.
        if self.arms or self.normalized:
            raise ValueError("Course target comparison requires a port-free controller in degrees")
        q = observation["state"]["right_arm"]
        obs = {**observation, "state": {"right_arm": q + self.correction}}
        targets = super().action(obs, count) - self.correction
        for target in targets:
            require_calibrated_target(target)
        return targets


def encoders(profile, state):
    """Nearest ticks for comparison with the virtual follower, never a bus payload."""
    lo = np.array([profile[name]["range_min"] for name in JOINTS])
    hi = np.array([profile[name]["range_max"] for name in JOINTS])
    ticks = (lo + hi) / 2
    ticks[:5] += state[:5] * 4095 / 360
    ticks[5] = lo[5] + state[5] * (hi[5] - lo[5]) / 100
    return np.rint(ticks).astype(int)


def target_digest(targets):
    """Fingerprint the ordered, unrounded six-axis values, including jaw opening."""
    return hashlib.sha256(np.asarray(targets, dtype="<f8").tobytes()).hexdigest()


def calibration_summary(targets):
    """Summarize accepted actions. Tick distances here are for display only."""
    ticks = np.stack([encoders(PROFILE, target) for target in targets])
    lo = [PROFILE[joint]["range_min"] for joint in JOINTS]
    hi = [PROFILE[joint]["range_max"] for joint in JOINTS]
    margins = np.minimum(ticks - lo, hi - ticks).min(axis=0)
    return {
        "commands": len(targets),
        "target_sha256": target_digest(targets),
        "min_margin_ticks": dict(zip(JOINTS, margins.tolist(), strict=True)),
    }


def compare_course_targets(measured, targets):
    """Observe the proposal stream without shortening, rescaling or dispatching it."""
    positions = np.asarray(measured)
    actions = np.asarray(targets)
    if (
        positions.ndim != 2
        or not len(positions)
        or positions.shape[1] != 6
        or positions.shape != actions.shape
        or not np.isfinite(positions).all()
        or not np.isfinite(actions).all()
    ):
        raise ValueError("Expected paired finite six-axis measurements and targets")
    ticks = np.stack([encoders(PROFILE, q) for q in positions])
    goals = np.stack([encoders(PROFILE, q) for q in actions])
    gap = goals - ticks
    lead = np.abs(gap) > MAX_LEAD
    lag = np.abs(goals[:-1] - ticks[1:]) > MAX_LAG
    report = {
        "commands": len(actions),
        "target_sha256": target_digest(actions),
        "first_target_minus_position_ticks": gap[0].tolist(),
        "peak_abs_lead_ticks": np.max(abs(gap), axis=0).tolist(),
        "lead_limit_ticks": MAX_LEAD,
        "steps_over_lead": int(lead.any(axis=1).sum()),
        "over_lead_by_joint": dict(zip(JOINTS, lead.sum(axis=0).tolist(), strict=True)),
        "prior_goal_lag_limit_ticks": MAX_LAG,
        "readings_over_lag": int(lag.any(axis=1).sum()),
    }
    if lead.any():
        i = int(np.flatnonzero(lead.any(axis=1))[0])
        report["first_over_lead"] = {
            "step": i + 1,
            "gap_ticks": {JOINTS[j]: int(gap[i, j]) for j in np.flatnonzero(lead[i])},
        }
    for step, value in enumerate(actions, 1):
        try:
            check_workspace(value)
        except RuntimeError as err:
            report["first_outside_workspace"] = {"step": step, "reason": str(err)}
            break
    return report


def run_after_reset(controller, observer, consume):
    """Keep the original reader throughout. The caller owns the session and its output sink."""
    import robot_console as console

    if controller.arms or controller.normalized:
        raise ValueError("This handoff requires a port-free controller in degrees")
    task = console.TASKS["lift"]
    robots = {"right_arm": observer}
    first = True

    def require_reset(state):
        if not classify(state["right_arm"])[0].all():
            raise RuntimeError("Left strict Reset before first policy action")

    def observe():
        controller.gate.check()
        obs = controller.observation("lift", task, robots, require_home=first)
        if first:
            require_reset(obs["state"])
        return obs

    def deliver(target):
        nonlocal first
        controller.gate.check()
        controller.camera_samples(task)
        # A camera or inference stall can outlast the observation. Each reader
        # rechecks its own torque state. Never try to recover a lost hold here.
        state = controller.read_state(robots)
        if first:
            require_reset(state)
        controller.gate.check()
        consume(target)
        first = False

    controller.gate.check()
    require_reset(controller.read_state(robots))
    controller.policy.reset(task_name="lift", normalized=False)
    console.run_lift(
        observe,
        lambda observation: controller.action(observation, 1)[0],
        deliver,
        controller.gate.latched.wait,
        seconds=console.TASK_RUN_SECONDS,
    )
    controller.gate.check()
