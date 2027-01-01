"""Quarter-speed SO-101 Lift and Stack teacher.

The direction field chooses a physically viable maneuver from a read-only
snapshot. The motion law defines the local equilibrium using calibrated
directional rates, loading, clearance, measured velocities and braking.
The motion law generates the executable targets. Jaw decisions and safety stops
remain immediate. No prior target or hidden motor state is available.

Rates are paired against 061. A 0.25 speed objective does not imply an
exact fourfold time scaling in contact, under disturbances, or at rest.
"""

from dataclasses import dataclass
from math import atan2, cos, degrees, hypot, pi, radians, sin, sqrt
import numpy as np
from geometry import face_angle, ik, solve, wrap
from observation import View, Decision


@dataclass(frozen=True, slots=True)
class Tuning:
    initial_stack_width: float = 8.0
    initial_stack_z: float = 60.0
    transit_floor: float = 20.0
    transit_buffer: float = 12.0
    transit_width: float = 45.0
    transit_foot: float = 0.9
    transit_drive: float = 0.45
    transit_pitch: float = -8.0
    transit_clear: float = 0.0
    transit_lateral: float = 1.0
    transit_look: float = 0.0
    transit_zone: float = 24.0
    transit_rise: float = 0.0
    rise_share: float = 0.5
    catch_clearance: float = 35.0
    catch_lead: float = 0.0
    catch_blend: float = 0.85
    catch_margin: float = 3.0
    lift_incline: float = 39.0
    lift_curvature: float = 27.0
    grasp_lift: float = 0.6
    grasp_stack: float = 1.0
    grasp_width: float = 12.0
    grasp_gain: float = 0.6
    grasp_height: float = 60.0
    grasp_lead: float = 0.0
    grasp_risk: float = 1.0
    lift_span: float = 38.0
    hold_clear: float = 10.0
    hold_rate: float = 16.0
    hold_lean: float = 26.0
    arm_calm: float = 10.0
    exit_press: float = 0.0
    exit_rise: float = 0.55
    exit_buffer: float = 25.0
    exit_look: float = 0.08
    exit_tilt: float = 0.55
    exit_hold: float = 1.0
    vertical_progress: float = 1.15
    forward_progress: float = 1.15
    vertical_room: float = 15.0
    forward_room: float = 8.0
    yaw_near: float = 34.0
    yaw_price: float = 0.35
    yaw_center: float = 0.0
    yaw_look: float = 0.0
    edge_stop: float = 1.0
    twist_law: float = 3.0
    twist_length: float = 17.0
    spin_velocity: float = 0.0
    twist_drag: float = 0.0
    top_contact: float = 3.0
    top_relief: float = 0.55
    top_height: float = 42.0
    top_center: float = 23.0
    top_motion: float = 16.0
    top_drive: float = 0.5
    jaw_turn: float = 34.0
    jaw_recover: float = 16.0
    reopen_goal: float = 36.0
    reopen_spring: float = 0.35
    recover_yaw: float = 0.0
    hover_distance: float = 37.0
    hover_base: float = 15.0
    hover_bend: float = 1.0
    hover_look: float = 0.0
    stabilize_xy: float = 0.2
    stabilize_lead: float = 0.0
    correct_z: float = 0.0
    soft_grip: float = 0.6
    soft_edge: float = 11.0
    soft_width: float = 6.0
    soft_span: float = 18.0
    soft_drive: float = 0.3
    soft_damping: float = 0.01
    soft_wrist: float = 92.0
    soft_height: float = 76.0
    soft_speed: float = 1.0
    soft_reach: float = 0.0
    approach: float = 23.0
    precision: float = 1.05
    speed_damping: float = 0.005
    load_motion: float = 21.0
    load_precision: float = 0.9
    hover: float = 60.0
    depth: float = 22.0
    capture: float = 20.0
    side: float = 15.0
    release: float = 11.8
    seat: float = 17.5
    wrist: float = 92.0
    power: float = 0.85
    hold_gain: float = 0.9
    descend: float = 63.0
    descent_band: float = 23.0
    pitch_off: float = 0.39
    close_h: float = 14.9
    vel: float = 0.0
    sweep: float = 2.4
    high: float = 92.0
    prelift: float = 24.0
    seat_alt: float = 50.0
    smooth: float = 12.0
    place_width: float = 11.0
    velocity_scale: float = 36.0
    spring: float = 2.8
    kick: float = 6.0
    retreat: float = 15.0
    load_spring: float = 0.0
    load_kick: float = 7.0
    pinch: float = 1.5
    pace: float = 13.0
    base_roll: float = 0.29
    up: float = 16.0
    attack: float = 24.0
    load_span: float = 12.0
    eligible_speed: float = 125.0
    relief: float = 4.0
    early: float = 0.08
    alpha: float = 1.1
    rise: float = 10.0
    withdraw_height: float = 91.0
    support: float = 13.0
    brake: float = 0.013
    margin: float = 3.0
    re_raise: float = 0.0
    min_capture: float = 6.0
    retreat_jaw: float = 22.0
    min_pass: float = 28.0
    prefer: float = 90.0
    tuck: float = 0.0
    jaw_gain: float = 0.0
    hand_speed: float = 0.0
    blend: float = 1.0
    opened: float = 1.0
    opening_z: float = 4.0
    back: float = 2.0
    cutoff: float = 28.0
    max_gap: float = 25.0
    arm_rise: float = 18.0
    lift_anchor: float = -17.0
    support_gain: float = 1.0
    phi_gain: float = 0.95
    damping_hold: float = 0.008
    height_p: float = 0.26
    lift_pace: float = 30.0
    raise_guard: float = 1.5
    pitch_up: float = 0.85
    pitch_down: float = 0.75
    fast_band: float = 22.0
    min_hand: float = 56.0
    arrest: float = 0.19
    start_rise: float = 0.03
    horizon: float = 48.0
    lead_z: float = 0.035
    inner_radius: float = 116.0
    inner_reach: float = 155.0
    turn_arc: float = 116.0
    turn_dz: float = 72.0
    turn_angle: float = 107.0
    turn_beta: float = 0.115
    turn_gain: float = 0.35
    land_tilt: float = -10.0
    land_alt: float = 46.0
    land_speed: float = 12.0
    land_gain: float = 1.55
    land_pull: float = 5.0
    land_damp: float = 0.012
    land_scale: float = 30.0
    guide: float = 0.0
    land_open: float = 1.0
    land_out: float = 0.0
    land_clear: float = 8.0
    orbit: float = 75.0
    lift_gain_arm: float = 0.026
    angle_mix: float = 0.18
    entry_bias: float = 0.0
    retract: float = 0.0
    seat_slope: float = 0.45
    pan_slope: float = 0.92
    wrist_slope: float = 0.92
    flight: float = 96.0
    lift_flex: float = 78.0
    shoulder_ref: float = -10.0
    pad_offset: float = 1.0
    pad_height: float = 3.0
    load_vel: float = 0.0
    hand_seat: float = 0.5
    jaw_adv: float = 0.0
    exit_speed: float = 9.0
    max_withdraw: float = 80.0
    pre_share: float = 0.37
    ground: float = 13.0
    close_depth: float = 35.0
    close_side: float = 18.0
    close_lift: float = 20.0
    min_close: float = 12.0
    squeeze_force: float = 0.45
    surface: float = 0.45
    surface_goal: float = 29.0
    surface_mix: float = 0.6
    surface_pitch: float = 0.65
    twist: float = 121.0
    secure: float = 1.0
    clearance: float = 50.0
    high_zone: float = 82.0
    balance_range: float = 52.0
    calm: float = 32.0
    steady: float = 0.024
    tilt_allow: float = 23.0
    turn_mode: float = 0.0
    yaw_gain: float = 0.3
    carry_wrist: float = 83.0
    preserve_yaw: float = 0.43
    p_grip: float = 16.0
    carry_velocity: float = 80.0
    kinetic: float = 0.9
    hold_period: float = 116.0
    flight_open: float = 1.0
    extension: float = 15.0
    flat_clear: float = 10.0
    project_time: float = 0.075
    projected: float = 12.0
    angular_risk: float = 6.0
    descending: float = 80.0
    peak_speed: float = 600.0
    restitution: float = 0.00
    open_widen: float = 0.0
    arrival_z: float = 0.0
    tuck_radius: float = 158.0
    tilt_rate: float = 0.55
    tuck_limit: float = 37.0
    avoid_yaw: float = 3.0
    near_green: float = 0.0
    clear_pull: float = 0.28
    reserve_space: float = 4.0
    protect: float = 0.65
    react: float = 0.0
    radar: float = 35.0
    projection_time: float = 0.04
    pass_margin: float = 20.0
    shoulder_clear: float = 0.0
    pitch_balance: float = 0.65
    floor_span: float = 35.0
    support_raise: float = 0.45
    boost_angle: float = 0.0
    lift_damp: float = 260.0
    earliest: float = 0.025
    early_radius: float = 14.0


def norm(v):
    return sqrt(float(v @ v))


def bearing(r):
    return atan2(-r[1, 0], -r[0, 0])


def sag(gravity):
    # Nominal compliance of the native PILOT servo, in physical degrees.
    _, b, c, d, _ = gravity
    return np.array(
        [
            0.06,
            3.388 * b - 0.291 * c - 0.04,
            3.19 * c - 0.463 * d + 0.08,
            4.977 * d + 0.08,
            0.04,
        ]
    )


def reach(base, p, yaw, depth, side, dz, wrist, tune=None):
    r = hypot(p[0] - base[0], p[1] - base[1])
    if tune is not None and r < tune.tuck_radius:
        # Fold the wrist inward to clear the shoulder at short reach. The
        # cube is still the IK target. Positive tilt would move the wrist
        # center back toward the robot base.
        t = radians(-min(tune.tuck_limit, (tune.tuck_radius - r) * tune.tilt_rate))
        return ik(base, p, yaw, depth, side, dz, t)[0]
    if r < 122:
        t = radians(max(-32.0, (r - 122) * 0.59))
        q, _ = ik(base, p, yaw, depth, side, dz, t)
        return q
    if r > 288.0:
        # For a pushed block, use a diagonal line of reach. Re-solve the IK
        # along the arc to retain native wrist room, even past the start area.
        tilt = radians(min(59.0, max(0.0, (r - 279.0) * 0.32)))
        for _ in range(10):
            q, slack = ik(base, p, yaw, depth, side, dz, tilt)
            if slack > 0.45 and q[3] <= wrist + 0.1 or tilt >= radians(62.0):
                return q
            tilt += radians(
                min(6.0, max(0.4, (0.75 - slack) / 2.6, (q[3] - wrist) * 0.65))
            )
        return q
    return solve(base, p, yaw, depth, side, dz, wrist)[0]


def pickup_yaw(v, tuning=Tuning()):
    red = v.red[:3, 3]
    face = face_angle(v.red[:3, :3])

    def cost(yaw):
        q, t, slack = solve(v.base, red, yaw, 18, 0, 1)
        # A nearly aligned jaw is valuable. When both opposed approaches
        # require a long turn, prefer geometric clearance and the better
        # conditioned wrist. Otherwise the lagging servo can alternate
        # between the two choices without ever reaching either one.
        turn = abs(q[4] - v.q[4] - tuning.yaw_look * v.dq[4])
        if tuning.yaw_near:
            turn = tuning.yaw_near * np.tanh(turn / tuning.yaw_near)
        loss = (
            tuning.yaw_price * turn
            + 1.8 * abs(abs(q[4]) - tuning.prefer)
            + 0.1 * abs(q[0] - v.q[0])
        )
        loss += tuning.yaw_center * abs(q[4])
        if v.green is not None:
            x, y = v.green[:2, 3] - red[:2]
            a, b = x * cos(yaw) + y * sin(yaw), -x * sin(yaw) + y * cos(yaw)
            gap = min(
                max(abs(a + 23.5) - 27, abs(b) - 25), max(abs(a - 37) - 41, abs(b) - 26)
            )
            # Reserve room for the full projected corner of the support
            # while roll is still converging on a new approach.
            loss += max(0, 7.5 - gap) * 28
        loss += max(0, -slack) * 10 + degrees(t) * 3 + max(0, abs(q[4]) - 145) * 20
        if tuning.avoid_yaw:
            near = max(0.0, min(1.0, (170.0 - norm(red[:2] - v.base[:2])) / 40.0))
            loss += near * tuning.avoid_yaw * max(0.0, 100.0 - abs(q[4]))
        if tuning.preserve_yaw:
            loss += (
                tuning.preserve_yaw
                * abs(q[4] - v.q[4])
                * max(0.0, min(1.0, (85.0 - v.hand[2, 3]) / 40.0))
            )
        return loss

    return min([wrap(face + k * pi / 2) for k in range(4)], key=cost)


def steer(v, goal, span, gain, damping):
    # Interpolate toward the geometric goal over the native response interval.
    delta = goal - v.q
    d2 = (delta[:4] @ delta[:4] + 0.19 * delta[4] ** 2) / (span * span)
    weight = (1.0 + gain) / (1.0 + d2) ** 0.43
    return v.q + weight * delta + sag(v.gravity) - damping * v.dq


def palm_orientation(q):
    # Wrist twist about the tool, corrected for the mounting angle.
    return wrap(radians(q[4] + 3.0 - q[0] - 9.26) - 0.0486795), radians(
        98.64 - q[1] - q[2] - q[3]
    )


def release_ok(v, t):
    if v.green is None:
        return False
    delta = v.red[:3, 3] - v.green[:3, 3]
    if not (19.0 < delta[2] < 76.0):
        return False
    gap = norm(delta[:2])
    e = v.contact
    if (
        (v.jaw_speed > 9 or not e.grip and v.jaw > 18)
        and gap < t.max_gap
        and delta[2] < 59
    ):
        return True
    if not e.green_table:
        return False
    if e.on_green and not e.grip:
        return True
    if e.grip and t.flight_open and coasting(v, t, delta):
        return True
    rate = v.rv - v.gv + t.hand_seat * (v.hv - v.rv)
    runout = delta[:2] + t.early * rate[:2]
    face = v.green[:3, :3]
    location = max(abs(face[0, :] * delta[0] + face[1, :] * delta[1]))
    footprint = max(abs(face[0, :] * runout[0] + face[1, :] * runout[1]))
    if e.on_green and (
        not e.grip or (location < t.support and footprint < t.support + t.margin)
    ):
        return True
    return (
        footprint < t.release
        and location < t.release + t.margin
        and v.red_bottom - v.green_top < t.seat
        and rate[2] < 55
        and norm(rate[:2]) < t.eligible_speed
    )


def coasting(v, t, offset):
    # Estimate the position of the center of mass as opposed load comes
    # off. A level, inward-moving block can start opening over the edge.
    dz = v.red_bottom - v.green_top
    rate = v.rv + t.hand_seat * (v.hv - v.rv) - v.gv
    if t.earliest and norm(offset[:2] + t.earliest * rate[:2]) > t.early_radius:
        return False
    if rate[2] > t.descending or norm(rate[:2]) > t.peak_speed:
        return False
    normal = v.red[2, :3]
    tilt = degrees(np.arccos(min(1.0, float(max(abs(normal))))))
    if tilt > t.flat_clear:
        return False
    # At large angular speed the center alone is a poor prediction of the
    # landing contact. Reserve margin for the corner moving into the support.
    up = v.green[:3, :3]
    axes = up[:2, [i for i in range(3) if i != int(abs(up[2, :]).argmax())]]
    coord = offset[:2] @ axes
    vel = rate[:2] @ axes
    h = max(0.03, t.project_time + t.restitution * sqrt(max(0.0, 2.0 * dz / 9810.0)))
    span = max(abs(coord))
    rotation = radians(tilt) * t.angular_risk
    forecast = coord + h * vel
    slack = t.projected - max(abs(forecast)) - rotation
    if dz > t.seat + t.extension + t.arrival_z * max(0.0, -rate[2]):
        return False
    if span > 14.5 and coord @ vel >= 0:
        return False
    return slack > 0.0 and span < 29.0 + t.open_widen


def upright(v, t):
    if t.secure and v.red_bottom >= t.clearance:
        launch = norm(v.dq) / t.calm
        roll = abs(v.q[4]) / t.twist
        center = abs(v.q[0] + 9.26) / t.balance_range
        lean = abs(98.64 - sum(v.q[1:4])) / t.tilt_allow
        height = v.red_bottom / t.high_zone
        strain = max(center, roll, launch, height, lean)
        # A raised load near full wrist extension need not be moved to
        # any reference height. Brake it locally. A nearly vertical grasp
        # can similarly hold throughout its available reach.
        extended = v.upper[3] - v.q[3] <= t.hold_clear
        aligned = abs(98.64 - sum(v.q[1:4])) < t.hold_lean
        quiet = t.arm_calm and norm(v.rv) < t.arm_calm and norm(v.rw) < 0.2
        balanced = norm(v.dq) < t.hold_rate and (extended or aligned or quiet)
        if strain < 1.0 or balanced:
            return v.q + sag(v.gravity) - t.steady * v.dq
    # The normal mode is elbow-in lift. At elevation, settle the three
    # independent attitude axes into local equilibria so tiny physical
    # tracking errors cannot accumulate through successive stateless calls.
    q = v.q
    d = np.zeros(5)
    d[0] = t.pan_slope * (-9.26 - q[0])
    h = t.hold_period
    if t.twist_law == 1.0:
        d[4] = -t.wrist_slope * h / (2.0 * pi) * sin(2.0 * pi * q[4] / h)
    elif t.twist_law == 2.0:
        d[4] = -t.wrist_slope * h * np.tanh(q[4] / h)
    elif t.twist_law == 3.0:
        dst = (
            0.5
            * h
            * (
                np.tanh((q[4] - 0.5 * h) / t.twist_length)
                + np.tanh((q[4] + 0.5 * h) / t.twist_length)
            )
        )
        d[4] = t.wrist_slope * (dst - q[4])
    elif t.twist_law == 4.0:
        d[4] = -t.wrist_slope * q[4]
    else:
        d[4] = t.wrist_slope * (h * round(q[4] / h) - q[4])
    z = v.red_bottom
    diff = q[1] - q[2]
    axis = t.shoulder_ref + 30.0 * np.tanh((diff - t.shoulder_ref) / t.orbit)
    trim = (axis - diff) * t.hold_gain * 0.5
    # Stabilize the combined pitch of the upper arm and forearm to avoid
    # a moving wrist limit. Interpolate over the distance to the target.
    total = q[1] + q[2]
    pitch = t.lift_anchor - total
    restoring = (
        0.5 * t.support_gain * pitch / (1 + (pitch / (2 * t.lift_pace)) ** 2) ** 0.34
    )
    dz = max(0.0, t.flight - z)
    extra = t.height_p * dz / (1 + (dz / 27.0) ** 2) ** 0.48
    d[1:4] = [
        restoring + trim - extra,
        restoring - trim - extra,
        t.phi_gain * (t.lift_flex - q[3]),
    ]
    if t.lift_incline:
        # In a moving lift preserve room to flex the wrist as the two
        # proximal joints straighten. This adds clearance when the load
        # has vertical speed and avoids using the wrist as a hard stop.
        deficit = max(0.0, total + t.lift_flex + t.lift_incline - 98.64)
        bend = t.lift_curvature * np.tanh(deficit / t.lift_curvature)
        blend = min(1.0, max(0.0, z / 45.0))
        d[3] -= t.phi_gain * bend * blend
    f = 1 / (1 + (norm(d) * t.lift_gain_arm) ** 2) ** 0.33
    cmd = q + sag(v.gravity) + f * d - t.damping_hold * v.dq
    cmd[4] += t.twist_drag * (1.0 - f) * d[4] - t.spin_velocity * v.dq[4]
    if t.reserve_space:
        # Additional clearance is valuable near the table. Reduce effort
        # continuously toward upper reach to arrest a fast-moving lift.
        reserve = 1.0 / (1.0 + (max(0.0, z) / 115.0) ** 4)
        cmd[1:3] -= t.reserve_space * reserve
    return cmd


def lever_arms(v):
    """Instantaneous translational Jacobian at the gripped center, mm/degree."""
    b = radians(v.q[1] - 1.34)
    f = radians(v.q[1] + v.q[2] - 7.9)
    a = radians(v.q[0] + 9.26)
    x, y, z = v.red[:3, 3] - v.base
    u, w = cos(a), -sin(a)
    radius = x * u + y * w
    elbow = 30.3992 + 28.0 * cos(b) + 112.57 * sin(b)
    forearm = elbow + 134.9 * cos(f) + 5.2 * sin(f)
    elbow_z = 112.57 * cos(b) - 28.0 * sin(b)
    forearm_z = elbow_z + 5.2 * cos(f) - 134.9 * sin(f)
    return np.array(
        [
            [y, u * z, u * (z - elbow_z), u * (z - forearm_z)],
            [-x, w * z, w * (z - elbow_z), w * (z - forearm_z)],
            [0.0, 30.3992 - radius, elbow - radius, forearm - radius],
        ]
    ) * (pi / 180.0)


def progress(v, t, arm):
    """Add task feedback when a bent-arm IK solution would initially retreat."""
    lift = v.green is None
    height = v.red_bottom
    if lift:
        if height >= 50 or not t.vertical_progress:
            return arm
    else:
        g = v.green[:2, 3] - v.red[:2, 3]
        distance = norm(g)
        if distance < 32:
            return arm
    j = lever_arms(v)
    z = j[2]
    d = arm[:4] - v.q[:4] - sag(v.gravity)[:4]
    up = v.hv[2]
    if lift or height < 22:
        remaining = max(0.0, (50.0 if lift else 34.0) - height)
        need = (
            t.vertical_room
            * remaining
            / (remaining + 15.0)
            / (1.0 + (max(0.0, up) / 180.0) ** 2)
        )
        error = max(0.0, need - z @ d)
        if error > 0:
            arm[:4] += t.vertical_progress * error * z / (z @ z + 0.15)
    elif height > 31 and t.forward_progress:
        toward = (g @ j[:2]) / distance
        advance = toward @ d
        moving = max(0.0, float(v.hv[:2] @ g / distance))
        need = t.forward_room / (1.0 + (moving / 165.0) ** 2)
        error = max(0.0, need - advance)
        if error > 0:
            # Correct horizontal motion in a direction tangent to the
            # table, preserving the clearance supplied by the lift.
            tangent = toward - z * ((toward @ z) / (z @ z + 0.01))
            arm[:4] += t.forward_progress * error * tangent / (toward @ tangent + 0.15)
    return arm


def raise_load(v, t, arm, amount):
    # Transport the contact point vertically during initial engagement.
    # A shallow grasp has less capacity for lateral acceleration. The
    # height target is recomputed from the hull on this same control tick.
    if not amount:
        return arm
    e = v.contact
    rel = v.hand[:3, :3].T @ (v.red[:3, 3] - v.hand[:3, 3])
    lift = (t.grasp_height if v.green is None else t.initial_stack_z) - v.red_bottom
    engagement = min(1.0, max(0.0, (t.lift_span - v.red_bottom) / t.lift_span)) ** 0.6
    area = hypot(rel[1], rel[2])
    held = min(e.fixed, e.moving) * 240.0
    weak = max(
        0.0,
        min(1.0, (5.0 - held) / 3.0, (-v.jaw_speed - 8.0) / 60.0, (1.8 - v.flex) / 1.8),
    )
    vulnerable = min(1.0, max(0.0, (area - 7.0) / 8.0))
    quality = max(weak, vulnerable)
    factor = amount * engagement * (1.0 - t.grasp_risk * (1.0 - quality))
    if factor > 0:
        p = v.red[:3, 3].copy()
        p[2] += max(4.0, lift - t.grasp_lead * v.hv[2])
        angle = bearing(v.hand)
        goal = reach(v.base, p, angle, -rel[0], rel[1], rel[2], t.wrist, t)
        up = steer(
            v,
            goal,
            t.grasp_width if v.green is None else t.initial_stack_width,
            t.grasp_gain,
            0.006,
        )
        arm += factor * (up - arm)
    return arm


def grip_risk(v, rel, t):
    # The far corner of a loaded block can ride on a fraction of a pad.
    # Derive remaining purchase from the instantaneous footprint. Avoid
    # shearing this contact with a large lateral acceleration.
    edge = hypot(rel[1], rel[2])
    return min(1.0, max(0.0, (edge - t.soft_edge) / t.soft_width))


def transit_path(v, t):
    # Blend the transit and seating solutions by instantaneous clearance.
    # Include a fingertip that sits below the object after a deep grasp.
    red = v.red[:3, 3]
    goal = v.green[:3, 3]
    d = goal[:2] - red[:2]
    distance = norm(d)
    lowest = min(z[2] for z in finger_positions(v))
    z = v.red_bottom + t.transit_foot * min(0.0, lowest - v.red_bottom)
    z += t.transit_look * min(300.0, max(-350.0, v.hv[2]))
    slack = v.green_top + t.transit_floor - z
    lateral = min(1.0, max(0.0, (distance - t.transit_buffer) / t.transit_zone))
    blocked = min(1.0, max(0.0, slack / t.transit_width))
    low = blocked * blocked * (3.0 - 2.0 * blocked) * lateral
    p = goal.copy()
    p[:2] -= d * t.transit_lateral * low
    alt = seated_alt(v, t, distance)
    p[2] = alt + (t.high - alt) * low
    return p, low


def transport(v, p, t, phase, blend_lift=None):
    yaw = bearing(v.hand)
    red = v.red[:3, 3]
    rel = v.hand[:3, :3].T @ (red - v.hand[:3, 3])
    depth, side, dz = -rel[0], rel[1], rel[2]
    dist = norm(v.green[:2, 3] - red[:2])
    heading = atan2(p[1] - v.base[1], p[0] - v.base[0])
    want = heading + radians(round(v.q[4] / 72.0) * 72)
    carry_yaw = wrap(yaw + t.base_roll * wrap(want - yaw))
    if t.turn_mode == 1.0:
        carry_yaw = heading + radians(
            v.q[4] - t.yaw_gain * 45.0 * sin(radians(4.0 * v.q[4]))
        )
    elif t.turn_mode == 2.0:
        carry_yaw = heading + radians((1.0 - t.yaw_gain) * v.q[4])
    elif t.turn_mode == 3.0:
        carry_yaw = heading + radians(
            v.q[4] - t.yaw_gain * 60.0 * np.tanh(v.q[4] / 60.0)
        )
    fragile = (
        t.soft_grip * grip_risk(v, rel, t) if t.soft_grip and v.contact.grip else 0.0
    )
    if t.edge_stop:
        fragile *= 1.0 - t.edge_stop / (1.0 + (dist / 34.0) ** 4)
    flex = t.carry_wrist or t.wrist
    if fragile:
        flex += fragile * (t.soft_wrist - flex)
        p = p.copy()
        if p[2] > t.soft_height:
            p[2] += fragile * (t.soft_height - p[2])
        p += fragile * t.soft_reach * (red - p)
    goal = reach(
        v.base, p, carry_yaw, depth, side, dz, flex, t if t.near_green else None
    )
    if abs(goal[4] - v.q[4]) > 135:
        # Favor the reachable yaw continuous with the held wrist.
        phi = atan2(p[1] - v.base[1], p[0] - v.base[0])
        goal = reach(
            v.base,
            p,
            phi + radians(0.77 * v.q[4]),
            depth,
            side,
            dz,
            flex,
            t if t.near_green else None,
        )
    speed = norm(v.dq[:4])
    diff = norm(goal - v.q)
    near = 1 / (1 + (diff / t.load_span) ** 2)
    weight = float(phase == "lift") if blend_lift is None else blend_lift
    if blend_lift is not None:
        near *= 1.0 - 0.93 * weight
    elif phase == "lift":
        near *= 0.07
    gain = t.load_precision + near * (
        t.sweep / (1.0 + (speed / t.velocity_scale) ** 2)
        + t.load_spring / (1.0 + (speed / t.load_kick) ** 2)
    )
    span = (1 - weight) * t.load_motion + weight * t.smooth
    # Follow the center of the grasped body. Protect the contact from
    # high-energy reversals while closing the last gap to the support.
    if fragile:
        span += fragile * (t.soft_span - span)
        gain += fragile * (t.soft_drive - gain)
    arm = steer(
        v, goal, span, gain, t.speed_damping + t.load_vel + t.soft_damping * fragile
    )
    if t.kinetic and weight < 1.0:
        goal - v.q
        speed = norm(v.dq[:4])
        w = (
            (1.0 - weight)
            * (1.0 - fragile * t.soft_speed)
            * t.kinetic
            * speed**2
            / (t.carry_velocity**2 + speed**2)
        )
        arm += w * (goal + sag(v.gravity) - arm)
    if blend_lift is None and v.red_bottom < t.prelift and dist > t.min_pass:
        arm[1:3] -= (
            t.up
            * ((t.prelift - v.red_bottom) / t.prelift) ** 1.4
            / (1 + (norm(v.rv) / 125.0) ** 2)
        )
    return arm


def seated_alt(v, t, dist):
    # Target a small free settling gap. Allow the lowest jaw to clear green
    # at the actual pitch and grasp offset, then unload as the jaw opens.
    lo = t.seat_alt
    if t.pad_offset:
        a = v.finger[2] @ np.array([-12.0, 0.0, -104.41, 1.0])
        b = v.pad[2] @ np.array([-9.0, -81.98, 19.0, 1.0])
        need = v.green_top + v.red[2, 3] - min(a, b) + t.pad_height
        lo += t.pad_offset * max(0.0, need - lo)
    dz = max(0.0, dist - t.place_width) * t.seat_slope
    if t.hover_distance:
        future = v.red[:2, 3] + t.hover_look * v.hv[:2]
        offset = norm(future - v.green[:2, 3])
        dz += t.hover_bend * (
            t.hover_base / (1.0 + (t.hover_distance / max(1.0, offset)) ** 2) - dz
        )
    return min(t.high, lo + dz)


def inward(v, t):
    """Approach a support under the wrist with the pad offset facing inward."""
    green = v.green[:3, 3]
    red = v.red[:3, 3]
    norm(green[:2] - v.base[:2])
    rel = v.hand[:3, :3].T @ (red - v.hand[:3, 3])
    y, tilt = palm_orientation(v.q)
    direction = atan2(green[1] - v.base[1], green[0] - v.base[0])
    # Keep a near-aligned useful orientation even when there is little offset.
    sign = 1.0 if rel[1] > 1.5 or rel[1] >= -1.5 and v.q[4] > 0.0 else -1.0
    roll = sign * t.turn_arc
    aligned = v.q[4] * sign
    if aligned < t.turn_angle:
        # Turn about the loaded block where the wrist can sweep freely.
        p = v.base.copy()
        p[:2] += np.array([cos(direction), sin(direction)]) * t.inner_reach
        p[2] = t.turn_dz
        target = y + t.turn_beta * radians(roll - v.q[4])
        goal = reach(v.base, p, target, -rel[0], rel[1], rel[2], t.wrist)
        goal[4] = v.q[4] + t.turn_beta * (roll - v.q[4])
        arm = steer(v, goal, 14.0, t.turn_gain, 0.012)
        return Decision(arm, True, "carry")
    gap = norm(red[:2] - green[:2])
    p = green.copy()
    p[2] = t.land_alt + t.guide * min(33.0, max(0.0, gap - 11.0))
    goal = ik(
        v.base,
        p,
        direction + radians(roll),
        -rel[0],
        rel[1],
        rel[2],
        radians(t.land_tilt),
    )[0]
    gain = t.land_gain + t.land_pull / (1 + (norm(v.dq[:4]) / t.land_scale) ** 2)
    arm = steer(v, goal, t.land_speed, gain, t.land_damp)
    return Decision(arm, True, "carry" if gap > 18 else "place")


def exit_arm(v, t, arm):
    # Open fingers can catch the new tower if the arm follows through
    # downward. Prioritize increasing clearance in the direction normal
    # to the table. Retain the measured roll and pan during withdrawal.
    e = v.contact
    if e.grip:
        return arm
    if t.exit_press or t.exit_rise:
        # Track the lower of the two real fingertips. Crossing the red
        # top once is insufficient if the arm is already falling toward it.
        floor = min(x[2] for x in finger_positions(v))
        top = 2 * v.red[2, 3] - v.red_bottom
        gap = floor - top
        pressure = e.fixed_down + e.moving_down + e.green_force
        need = max(0.0, t.exit_buffer - gap - t.exit_look * min(0.0, v.hv[2]))
        demand = (
            t.exit_press * pressure / (1.0 + pressure / 26.0)
            + t.exit_rise * need / (1.0 + (need / 38.0) ** 2) ** 0.5
        )
        arm[1] -= 0.55 * demand
        arm[2] -= 0.45 * demand
        arm[3] += t.exit_tilt * demand
    if t.clear_pull:
        d = max(0.0, v.red[2, 3] + 41.0 - v.hand[2, 3])
        arm[1:3] -= t.clear_pull * d / (1.0 + d / 40.0)
    return arm


def open_and_retreat(v, t):
    """Follow the loaded cube through jaw opening and clear the fixed pad."""
    e = v.contact
    red = v.red[:3, 3]
    hand = v.hand[:3, 3]
    yy, tt = palm_orientation(v.q)
    if v.jaw < t.cutoff or e.grip:
        # Give the fixed finger clearance as the moving pad recedes.
        p = hand.copy()
        p[:2] += v.hand[:2, 0] * t.relief
        p[:2] += t.alpha * (v.green[:2, 3] - red[:2]) if e.grip else 0.0
        p[2] += t.rise * (1.0 if v.jaw > 20 or not e.grip else 0.0)
        goal = ik(v.base, p, yy, 0, 0, 0, tt)[0]
        release_command = steer(v, goal, 8.0, 0.0, t.brake)
        if not e.grip and t.opened == 0:
            return Decision(release_command, False, "release")
        p = v.green[:3, 3].copy()
        p[2] = seated_alt(v, t, norm(red[:2] - p[:2])) + t.opening_z
        if not e.grip:
            p[:2] += t.back * v.hand[:2, 0]
            p[2] += t.arm_rise + t.jaw_adv * (v.jaw - 18.0)
        if norm(v.green[:2, 3] - v.base[:2]) < t.inner_radius:
            support = inward(v, t).arm
            if not e.grip:
                support = support + np.array([0.0, -t.land_clear, 0.0, 0.0, 0.0])
            value = t.land_open if e.grip else t.land_out
            return Decision(
                (1.0 - value) * release_command + value * support, False, "release"
            )
        if e.grip:
            p[:2] += t.stabilize_xy * (p[:2] - red[:2]) - t.stabilize_lead * v.hv[:2]
            p[2] += t.correct_z * max(0.0, v.green_top + 8.0 - v.red_bottom)
        support = transport(v, p, t, "place")
        weight = t.blend if e.grip else t.opened
        arm = (1.0 - weight) * release_command + weight * support

        return Decision(exit_arm(v, t, arm), False, "release")
    if hand[2] < t.max_withdraw:
        p = hand.copy()
        p[2] = t.withdraw_height
        p[:2] += v.hand[:2, 0] * t.relief
        goal = reach(v.base, p, yy, 0, 0, 0, t.wrist)
        arm = steer(v, goal, t.exit_speed, 0.0, 0.005)
        if norm(v.green[:2, 3] - v.base[:2]) >= t.inner_radius:
            arm = exit_arm(v, t, arm)
        return Decision(arm, False, "withdraw")
    arm = v.q + sag(v.gravity)
    if t.exit_hold and norm(v.green[:2, 3] - v.base[:2]) >= t.inner_radius:
        arm += t.exit_hold * (exit_arm(v, t, arm.copy()) - arm)
    return Decision(arm, False, "settle")


def finger_positions(v):
    return (
        v.finger[:3] @ np.array([-12.0, 0.0, -104.41, 1.0]),
        v.pad[:3] @ np.array([-9.0, -81.98, 19.0, 1.0]),
    )


def swing_clear(v, t, arm):
    # A moving finger can reach green before an otherwise sound pickup.
    # Find the closest point on each swept tip and lift over the obstacle.
    if v.green is None or not (t.protect or t.react or t.shoulder_clear):
        return arm
    effort = 0.0
    if t.protect:
        for tip in finger_positions(v):
            rel = tip[:2] - v.green[:2, 3]
            dr = tip - v.hand[:3, 3]
            a, b, c = v.hw
            dx = v.hv[0] + b * dr[2] - c * dr[1] - v.gv[0]
            dy = v.hv[1] + c * dr[0] - a * dr[2] - v.gv[1]
            dz = v.hv[2] + a * dr[1] - b * dr[0] - v.gv[2]
            tau = min(
                t.projection_time,
                max(0.0, -(dx * rel[0] + dy * rel[1]) / (dx * dx + dy * dy + 10.0)),
            )
            closest = hypot(rel[0] + tau * dx, rel[1] + tau * dy)
            margin = t.pass_margin + v.green_top - (tip[2] + tau * min(0.0, dz))
            risk = max(0.0, margin) / (1.0 + (closest / t.radar) ** 6)
            effort = max(effort, risk)
    safety = effort * t.protect / (1.0 + effort / 60.0)
    safety += t.react * v.contact.green_force / (1.0 + v.contact.green_force / 40.0)
    arm[1] -= 0.54 * safety
    arm[2] -= 0.46 * safety
    arm[3] += t.pitch_balance * safety
    return arm


def landing_window(v, pace):
    """Check current overlap and projected center until the load clears the pads."""
    if v.green is None or not v.contact.grip or not v.contact.green_table:
        return False
    delta = v.red[:3, 3] - v.green[:3, 3]
    if not 19.0 < delta[2] < 66.0 or norm(delta[:2]) > pace.fringe:
        return False
    height = v.red_bottom - v.green_top
    if height > pace.ballistic:
        return False
    vel = v.rv + pace.lead_rate * (v.hv - v.rv) - v.gv
    if vel[2] > pace.descend_limit or norm(vel[:2]) > 275.0:
        return False
    tilt = degrees(np.arccos(min(1.0, float(max(abs(v.red[2, :3]))))))
    if tilt > pace.carry_tilt:
        return False
    axis = v.green[:3, :3]
    d = axis[:2, :].T @ delta[:2]
    u = axis[:2, :].T @ vel[:2]
    # Propagate the block through nominal jaw opening and gravitational
    # descent. Both the near and far edges of this window must be viable.
    coast = (vel[2] + sqrt(vel[2] ** 2 + 2.0 * 9810.0 * max(height, 0.0))) / 9810.0
    near = pace.lead_time + pace.trajectory * coast
    far = near + 0.038
    first = d + near * u
    last = d + far * u
    edge = max(abs(first))
    forecast = max(abs(last))
    if max(abs(d)) > pace.release_radius + 11.0:
        return False
    if max(abs(d)) > 14.5 and d @ u >= 0:
        return False
    # Horizontal continuity across the two jaws also matters. Release
    # should unload the block onto the face, without sweeping it away.
    if pace.contact_span and norm(delta[:2] + near * vel[:2]) > pace.contact_span:
        return False
    return (
        edge < pace.release_radius
        and forecast + pace.angle_budget * tilt < pace.release_margin
    )


def geometric_field(v: View, t, pace):
    e = v.contact
    red = v.red[:3, 3]
    hand = v.hand[:3, 3]
    rel = v.hand[:3, :3].T @ (red - hand)
    depth, side, dz = -rel[0], rel[1], rel[2]
    yaw = bearing(v.hand)
    if (
        not np.all(np.isfinite(v.q))
        or not np.all(np.isfinite(red))
        or red[2] < -40
        or v.green is not None
        and (not np.all(np.isfinite(v.green)) or v.green[2, 3] < -40)
    ):
        return Decision(v.q, e.grip, "stop", "invalid state or fallen block")
    if 240 * max(e.fixed, e.moving) > 250:
        return Decision(v.q, e.grip, "stop", "jaw load outside simulation guard")
    releasing = release_ok(v, t) or (pace.ballistic > 0 and landing_window(v, pace))
    if not releasing and pace.catch_open and v.green is not None and e.green_table:
        delta = v.red[:3, 3] - v.green[:3, 3]
        # A jaw that is already opening can briefly lose both its loaded
        # contacts. Follow the real gap and clearance through that event.
        fast_open = v.jaw_speed > 9.0 and v.jaw > 13.0
        receding = not e.grip and v.jaw >= 16.0 and v.jaw_speed >= -3.0
        if (
            19.0 < delta[2] < 76.0
            and norm(delta[:2]) < pace.catch_open
            and (fast_open or receding)
        ):
            releasing = True
    if releasing:
        return open_and_retreat(v, t)
    if e.grip:
        if v.green is None:
            arm = raise_load(v, t, upright(v, t), t.grasp_lift)
            return Decision(
                progress(v, t, arm), True, "hold" if v.red_bottom >= 50 else "lift"
            )
        green = v.green[:3, 3]
        dist = norm(red[:2] - green[:2])
        if norm(green[:2] - v.base[:2]) < t.inner_radius and (red[2] > 30 or dist < 50):
            return inward(v, t)
        ground = v.red_bottom
        if ground < t.prelift and dist > t.min_pass:
            p = red.copy()
            # Accelerate to positive clearance while beginning to carry.
            share = t.pre_share * min(1.0, max(0.0, ground / 27))
            p[:2] += share * (green[:2] - red[:2])
            p[2] = t.high
            phase = "lift"
        else:
            p = green.copy()
            p[2] = seated_alt(v, t, dist)
            phase = "carry" if dist > 18 else "place"
        blend_lift = None
        arm = transport(v, p, t, phase, blend_lift)
        if t.transit_drive or t.transit_rise:
            if blend_lift is None:
                _, blend_lift = transit_path(v, t)
            # The sum of shoulder and elbow bends controls the combined
            # pitch of the forearm. Direct vertical effort is strongest
            # when the lower pad or object is about to hit the support.
            pull = t.transit_drive * max(0.0, arm[1] + arm[2] - t.transit_pitch)
            pull = blend_lift * (pull + t.transit_rise)
            arm[1] -= pull * t.rise_share
            arm[2] -= pull * (1.0 - t.rise_share)
            arm[3] += pull * t.transit_clear
        if t.support_raise:
            # Act on actual clearance, even when the block has not yet
            # reached the edge of the support.
            room = max(0.0, t.floor_span - v.red_bottom)
            leverage = min(1.0, max(0.0, (dist - 10.0) / 24.0))
            push = t.support_raise * leverage * room / (1.0 + (room / 42.0) ** 2) ** 0.5
            if t.lift_damp:
                push /= 1.0 + (max(0.0, v.hv[2]) / t.lift_damp) ** 2
            arm[1] -= 0.55 * push
            arm[2] -= 0.45 * push
            arm[3] += t.boost_angle * push
        arm = raise_load(v, t, arm, t.grasp_stack)
        return Decision(progress(v, t, arm), True, phase)
    if v.green is not None and e.green_table and e.red_table:
        # A wide jaw closing over green can be physically prevented from
        # reaching red. Unload that jaw and rotate to a clear face instead
        # of repeatedly squeezing the obstruction.
        separation = v.green[:2, 3] - red[:2]
        gap = norm(separation)
        if gap < 92.0 and v.jaw > 31.0 and hand[2] < 53.0 and not e.grip:
            across = abs(-sin(yaw) * separation[0] + cos(yaw) * separation[1])
            along = cos(yaw) * separation[0] + sin(yaw) * separation[1]
            trapped = not e.green_clear and e.green_force > 2.5
            if trapped or (24.0 < along < 75.0 and across < 23.0 and abs(side) > 10.0):
                preferred = pickup_yaw(v, t)
                if trapped and abs(wrap(preferred - yaw)) < 0.45:
                    # Use a perpendicular red face when the current open
                    # finger is pinned against the support.
                    sign = (
                        1.0
                        if sin(yaw) * separation[0] - cos(yaw) * separation[1] > 0.0
                        else -1.0
                    )
                    preferred = wrap(preferred + sign * pi / 2)
                pt = red.copy()
                pt[2] = 65.0
                target = reach(v.base, pt, preferred, t.depth, 0.0, 1.0, t.wrist, t)
                arm = steer(v, target, 17.0, 0.65, 0.016)
                arm[1:3] -= min(6.0, e.green_force * 0.35)
                return Decision(arm, False, "reopen")
    # A pad pushing onto red from above cannot close around it. Relieve
    # compression while steering to the nearest useful opening. Ordinary side
    # contact is still a reason to close immediately when capture is viable.
    down = max(e.fixed_down, e.moving_down)
    if t.top_contact and down > t.top_contact and e.red_table and dz > 7.0:
        p = red.copy()
        p[2] = t.top_height
        aim = yaw
        goal = reach(v.base, p, aim, t.top_center, 0.0, 1.0, t.wrist, t)
        arm = steer(v, goal, t.top_motion, t.top_drive, 0.012)
        pull = t.top_relief * down / (1.0 + down / 22.0)
        arm[1] -= 0.6 * pull
        arm[2] -= 0.4 * pull
        arm[3] += 0.55 * pull
        return Decision(arm, False, "reopen")
    floating = not e.red_table and v.red_bottom > t.catch_margin
    near = (
        t.min_capture < depth < t.close_depth
        and abs(side) < t.side
        and -t.ground < dz < t.capture
    )
    # A blocked open finger above the block needs vertical clearance.
    # Red touching the stationary shoulder does not imply that a finger
    # is blocked. Only a pad in physical contact may force this retreat.
    perched = (
        max(e.fixed, e.moving) > 1.0e-8
        and (depth < 6 or depth > 38 or abs(side) > 17)
        and 5 < dz < 43
    )
    closing = v.jaw_speed < -12 and v.jaw < 43
    if (
        near
        and v.jaw > t.min_close
        and (v.jaw_speed < 18 or t.jaw_turn and v.jaw > t.jaw_turn)
    ) or (
        closing
        and v.jaw > t.min_close
        and 4 < depth < 39
        and abs(side) < t.close_side
        and -max(12.0, t.ground) < dz < t.close_lift
    ):
        p = red.copy()
        p[2] = 15.4 - t.tuck
        if floating and t.catch_blend:
            p[2] += t.catch_blend * (red[2] - p[2])
            p[:2] += t.catch_lead * v.rv[:2]
        goal = reach(
            v.base,
            p,
            yaw,
            t.p_grip + t.jaw_gain * (v.jaw - 18.0) / 26.0,
            0,
            1,
            t.wrist,
            t,
        )
        arm = steer(v, goal, t.pace, t.pinch, t.speed_damping + t.hand_speed)
        if t.squeeze_force:
            unloading = t.squeeze_force * e.table_force / (1.0 + e.table_force / 32.0)
            arm[1] -= 0.62 * unloading
            arm[2] -= 0.38 * unloading
        return Decision(arm, True, "close")
    pitch = v.q[1] + v.q[2] + v.q[3]
    if v.q[1] > -58 and (
        (v.jaw < t.retreat_jaw or v.jaw_speed > 35)
        and hand[2] < 40
        or e.hand_table
        and not near
        or perched
    ):
        if t.jaw_recover and not e.hand_table and not perched:
            p = red.copy()
            p[2] = t.reopen_goal
            aim = yaw + t.recover_yaw * wrap(pickup_yaw(v, t) - yaw)
            goal = reach(v.base, p, aim, t.depth, 0, 1, t.wrist, t)
            arm = steer(v, goal, t.jaw_recover, t.reopen_spring, 0.012)
            return Decision(swing_clear(v, t, arm), False, "reopen")
        sc = t.retreat * (1.0 + t.re_raise * float(e.hand_table))
        offset = np.array([0.0, -sc, -sc * 0.8, sc * 0.45, 0.0])
        # If the hand is being driven through the table, budget the retreat
        # over the motion that clears the fingertip vertically. Do not sweep
        # a table contact toward the red cube.
        dive = max(0.0, pitch - 106.0) + max(0.0, -v.hv[2]) * t.start_rise
        offset[1] -= 0.40 * dive * t.raise_guard
        offset[2] -= 0.36 * dive * t.raise_guard
        offset[3] -= 0.33 * dive * t.raise_guard
        if t.raise_guard and pitch > 115.0:
            xy = red.copy()
            xy[2] = t.min_hand
            target = reach(v.base, xy, pickup_yaw(v, t), t.depth, 0, 1, t.wrist, t)
            offset[0] += 0.65 * (target[0] - v.q[0])
            offset[4] += t.arrest * (target[4] - v.q[4])
            offset += t.retract * (target - v.q)
        if t.surface_mix and v.jaw > 25.0 and e.hand_table:
            xy = red.copy()
            xy[2] = t.surface_goal
            chosen = pickup_yaw(v, t)
            target = reach(v.base, xy, chosen, t.depth, 0, 1, t.wrist, t)
            soft = (
                steer(v, target, t.approach, t.surface_pitch, t.speed_damping)
                - v.q
                - sag(v.gravity)
            )
            offset += t.surface_mix * (soft - offset)
        if t.surface:
            f = t.surface * e.table_force / (1.0 + e.table_force / 32.0)
            offset[1] -= 0.65 * f
            offset[2] -= 0.35 * f
        return Decision(
            swing_clear(v, t, v.q + offset + sag(v.gravity)), False, "reopen"
        )
    chosen = pickup_yaw(v, t)
    # Unfold continuously into the target direction. In the original
    # controller the hover goal could snap through a large wrist yaw at
    # one height crossing. Both interpolation weights depend on pose.
    w_height = min(1.0, max(0.0, (hand[2] - pace.begin) / pace.spread))
    w_shoulder = min(1.0, max(0.0, (v.q[1] + 85.0) / 35.0))
    w_elbow = min(1.0, max(0.0, (82.0 - v.q[2]) / 30.0))
    blend = max(w_height, w_shoulder, w_elbow)
    blend = blend * blend * (3.0 - 2.0 * blend)
    tool = hand + v.hand[:3, :3] @ [-t.depth, 0, 1]
    gap = tool[:2] - red[:2]
    err = norm(gap + t.vel * v.hv[:2])
    if t.angle_mix and not e.hand_table:
        use = t.angle_mix * max(0.0, min(1.0, (90.0 - hand[2]) / 46.0))
        chosen = yaw + wrap(chosen - yaw) * (1.0 - use)
    angle = abs(wrap(chosen - yaw))
    p = red.copy()
    scale = min(
        1.0, max(0.0, (err - t.descend) / t.descent_band, (angle - t.pitch_off) / 0.65)
    )
    p[2] = (
        t.close_h
        + scale * (t.hover - t.close_h)
        - t.entry_bias * min(1.0, max(0.0, (hand[2] - 50.0) / 50.0))
    )
    if pace.sweep_room:
        # Keep the lower pad clear of the block until the approach cone
        # opens. Estimate lateral miss after a short physical coast.
        projected = norm(gap + pace.low_lead * (v.hv[:2] - v.rv[:2]))
        arc = 1.0 / (1.0 + (pace.sweep_range / max(0.1, projected)) ** 4)
        p[2] += pace.sweep_room * arc
    if floating and t.catch_clearance:
        p[2] = max(p[2], t.catch_clearance)
    phase = "approach" if scale > 0.62 else "descend"
    goal = reach(v.base, p, chosen, t.depth, 0, 1, t.wrist, t)
    speed = norm(v.dq[:4])
    diff = norm(goal - v.q)
    kp = t.precision + (
        t.power / (1.0 + (speed / t.velocity_scale) ** 2)
        + t.spring / (1.0 + (speed / t.kick) ** 2)
    ) / (1.0 + (diff / t.attack) ** 2)
    arm = steer(v, goal, t.approach, kp, t.speed_damping)
    # Restore near-vertical alignment when outside the finger approach cone.
    eta = hand[2] + t.lead_z * v.hv[2]
    down = max(0.0, 98.64 - pitch - t.fast_band) * min(
        1.0, max(0.0, (eta - t.horizon) / 50.0)
    )
    target_pitch = max(98.64, sum(goal[1:4]))
    up = max(0.0, pitch - target_pitch - t.fast_band * 0.5)
    k = t.pitch_down * down - t.pitch_up * up
    arm[1] += 0.5 * k
    arm[2] += 0.35 * k
    arm[3] += 0.15 * k
    if blend < 1.0:
        high = np.array([v.q[0], -37.0, 27.0, 89.0, v.q[4]])
        high[[0, 4]] += pace.turn * (goal[[0, 4]] - high[[0, 4]])
        unfolded = steer(v, high, 18.0, 0.0, t.speed_damping)
        arm = unfolded + blend * (arm - unfolded)
        if blend < 0.55:
            phase = "approach"
    return Decision(swing_clear(v, t, arm), False, phase)


@dataclass(frozen=True, slots=True)
class Pace:
    """Calibrated 0.25× profile. Movement rates are in degrees/s.
    The end-effector metric uses mm/s. Response and brake times are in
    seconds. Each phase is inferred afresh by geometric_field.
    """

    approach: float = 54.0
    descend: float = 60.0
    close: float = 20.0
    lift: float = 51.0
    carry: float = 79.0
    place: float = 23.0
    release: float = 38.0
    withdraw: float = 32.0
    reopen: float = 72.0
    response: float = 0.106
    brake: float = 0.012
    spring: float = 1.0
    friction: float = 0.32
    boost: float = 0.98
    leverage: float = 0.46
    sharp: float = 2.25
    floor: float = 0.42
    hold: float = 42.0
    hold_radius: float = 1.6
    blend: float = 0.65
    well: float = 1.0
    flank: float = 0.76
    accel: float = 0.78
    start: float = 0.95
    gravity_support: float = 1.0
    seating: float = 1.25
    seat_rate: float = 84.0
    stuck: float = 1.25
    cush: float = 0.35
    pull: float = 2.3
    final_speed: float = 0.22
    touchdown: float = 0.25
    loaded_calm: float = 25.0
    raise_start: float = 0.39
    damp_load: float = 0.004
    feedback: float = 0.56
    brake_height: float = 0.4
    alpha: float = 0.7
    damp: float = 0.009
    soft: float = 0.32
    turn: float = 0.18
    begin: float = 46.0
    spread: float = 40.0
    launch: float = 0.22
    place_gain: float = 1.0
    lateral: float = 0.1
    pan: float = 0.32
    drive: float = 0.25
    press: float = 7.0
    floor_z: float = 3.0
    sink: float = 0.045
    safe_z: float = 1.45
    roll: float = 0.42
    unwind: float = 0.73
    slide: float = 0.85
    kick: float = 2.0
    slide_velocity: float = 50.0
    shelf: float = 0.45
    settle: float = 1.5
    work_radius: float = 45.0
    protect_z: float = 0.038
    cross_rate: float = 36.0
    anchor: float = 0.72
    static_gain: float = 0.82
    lean: float = 2.0
    quiet_shelf: float = 0.95
    roll_limit: float = 0.33
    sweep_room: float = 12.0
    sweep_range: float = 43.0
    slide_brake: float = 0.015
    low_lead: float = 0.0
    soft_rise: float = 0.11
    lift_curve: float = 23.0
    fall_check: float = 0.058
    hold_motion: float = 0.74
    hold_depth: float = 1.5
    hold_reach: float = 0.14
    stall_lift: float = 3.5
    carry_ready: float = 0.86
    catch_open: float = 28.0
    landing: float = 0.53
    axial_release: float = 0.72
    open_clear: float = 6.0
    upward: float = 0.024
    relief_arm: float = 4.0
    raise_clear: float = 2.2
    hold_clearance: float = 0.35
    release_rise: float = 4.0
    linear_rate: float = 0.42
    linear_scale: float = 180.0
    pre_turn: float = 7.0
    contact_arc: float = 0.47
    contact_turn: float = 0.42
    loaded_ramp: float = 0.18
    slow_release: float = 0.38
    onset: float = 0.77
    lift_force: float = 0.86
    rise_damping: float = 0.007
    carry_rate: float = 0.87
    ballistic: float = 19.0
    lead_time: float = 0.079
    release_radius: float = 14.4
    release_margin: float = 13.0
    carry_tilt: float = 14.0
    descend_limit: float = 91.0
    angle_budget: float = 0.13
    lead_rate: float = 0.46
    trajectory: float = 0.19
    fringe: float = 26.0
    contact_span: float = 13.0
    overrun: float = 0.03
    pull_release: float = 0.45
    safety_lift: float = 19.0
    resistance: float = 25.0
    corrective: float = 1.2
    brake_lateral: float = 0.02
    vel_scale: float = 52.0
    recovery_drive: float = 0.42
    sweep_cost: float = 0.33
    thrust: float = 170.0
    upturn: float = 0.1
    foot_relief: float = 3.0
    side_return: float = 0.52
    close_center: float = 0.16
    yaw_brake: float = 0.013
    stabilizer: float = 2.5
    grip_brake: float = 0.045
    seat_height: float = 21.0
    grip_stiffness: float = 0.75
    brake_jaw: float = 30.0
    grip_axis: float = 0.82
    tracking_brake: float = 0.0
    turn_cost: float = 0.69


def decide(v: View, t=Tuning(), pace=Pace()):
    return motion(v, geometric_field(v, t, pace), t, pace)


def motion(v, guide, t, pace):
    """Follow a geometric goal at quarter pace using only current measurements."""
    if guide.stop:
        return guide
    phase = guide.phase
    neutral = v.q + pace.gravity_support * sag(v.gravity)
    if phase == "settle":
        arm = neutral - 0.016 * v.dq
        if pace.hold_clearance:
            difference = max(0.0, 110.0 - v.hand[2, 3])
            demand = pace.hold_clearance * difference / (1.0 + difference / 18.0)
            arm[1:3] -= 0.5 * demand
        return Decision(arm, guide.close, phase)
    e = guide.arm - neutral
    # A compliant equilibrium must still have a restoring derivative.
    # A floating reference at the measured pose alone drifts under load.
    lifting = v.green is None and phase in ("hold", "lift")
    elevated = 0.0
    if lifting:
        # Let a mechanically quiet loaded grip remain where it is if it
        # already satisfies the height requirement with adequate clearance.
        calm = norm(v.rv) < pace.settle and norm(v.rw) < 0.2 and norm(v.dq) < 10.0
        if calm and v.red_bottom > 52.0:
            return Decision(neutral - 0.014 * v.dq, True, phase)
        # Keep the grasp at its current yaw branch. Every reference is
        # reconstructed from the pose and the fixed calibration.
        h = v.red_bottom
        anchor = np.array(
            [-9.26, -13.5 - pace.hold_depth, -3.5 - pace.hold_depth, 78.0, 0.0]
        )
        restore = anchor - v.q
        restore[4] = 0.65 * pace.anchor * (round(v.q[4] / 116.0) * 116.0 - v.q[4])
        if h < 65.0:
            restore[1:3] -= (65.0 - h) * 0.18
        if pace.lean and h < 80.0:
            restore[1:3] -= pace.lean * (80.0 - h) / 30.0
        elevated = 1.0 if phase == "hold" else 0.0
        if pace.lift_curve:
            elev = min(1.0, max(0.0, (h - 50.0) / pace.lift_curve + 1.0))
            elevated = elev * elev * (3.0 - 2.0 * elev)
        e = e + elevated * (restore - e)
    if phase == "approach" and pace.pre_turn:
        # Shape a smooth arc leaving the folded arm. The same local
        # computation works after a recovery near the base.
        clearance = max(0.0, min(1.0, (-v.q[1] - 42.0) / 40.0))
        e[2] -= pace.pre_turn * clearance
        e[3] += pace.pre_turn * clearance * 0.55
    if phase in ("approach", "descend") and pace.pan:
        # Align with the radial bearing of the pickup. A folded shoulder
        # otherwise leaves the pan axis with no geometric error signal.
        red = v.red[:3, 3]
        aim = -degrees(atan2(red[1] - v.base[1], red[0] - v.base[0])) - 9.26
        weight = max(0.0, min(1.0, (-v.q[1] - 40.0) / 22.0))
        e[0] += weight * pace.pan * (aim - v.q[0] - e[0])
    if pace.side_return and phase in ("descend", "close"):
        rel = v.hand[:3, :3].T @ (v.red[:3, 3] - v.hand[:3, 3])
        sideways = rel[1]
        if abs(sideways) > 7.0:
            jac = lever_arms(v)[:2]
            delta = sideways * v.hand[:2, 1]
            weight = pace.side_return / (1.0 + (sideways / 25.0) ** 4)
            e[:4] += (
                weight * jac.T @ np.linalg.solve(jac @ jac.T + np.eye(2) * 0.9, delta)
            )
    # Calibrated separately by phase on matched 061 trajectories.
    # Do not rescale the angles, the physical clock, or the native jaw.
    speed = getattr(pace, phase)
    if phase == "reopen":
        # Avoid swinging an extended wrist into a blocked pad.
        e[4] *= pace.roll_limit
    if phase in ("approach", "descend") and pace.roll:
        e[4] *= 1.0 - pace.roll / (
            1.0 + (norm(v.hand[:3, 3] - v.red[:3, 3]) / 44.0) ** 4
        )
    length = sqrt(e[:4] @ e[:4] + pace.turn_cost * e[4] ** 2 + 1.0e-9)
    proj = (e[:4] @ v.dq[:4] + pace.turn_cost * e[4] * v.dq[4]) / length
    moving = phase in ("approach", "descend", "reopen")
    height = v.hand[2, 3]
    if phase in ("approach", "descend") and pace.contact_arc:
        lateral = norm(v.red[:2, 3] - v.hand[:2, 3])
        weight = 1.0 / (
            1.0
            + (max(0.0, height - 20.0) / 22.0) ** 4
            + (max(0.0, lateral - 22.0) / 26.0) ** 4
        )
        speed *= 1.0 - pace.contact_arc * weight
    if phase == "descend":
        # Blend into the capture velocity only as the fingers approach
        # the work surface. Keep lateral alignment active throughout.
        red = v.red[:3, 3]
        gap = norm(red - v.hand[:3, 3])
        speed *= 1.0 - pace.brake_height / (
            1.0 + (max(height - 15.0, gap - 22.0, 0.0) / 17.0) ** 2
        )
    stack_contact = phase in ("lift", "carry", "place") and v.green is not None
    if stack_contact:
        dist = norm(v.green[:2, 3] - v.red[:2, 3])
        near = 1.0 / (1.0 + (dist / 30.0) ** 4)
        speed *= 1.0 - pace.final_speed * near
        if phase == "lift":
            speed *= pace.carry_rate
    if pace.linear_rate and phase in ("lift", "carry", "place", "release", "withdraw"):
        # Interpolate angular and point-space motion effort, using the
        # carried load as the lever about the arm pivots.
        leverage = norm(lever_arms(v) @ e[:4]) / length
        ratio = leverage * speed / pace.linear_scale
        speed /= sqrt((1.0 - pace.linear_rate) + pace.linear_rate * ratio**2)
    cruise = (pace.response + pace.brake) * speed
    effort = 1.0 / sqrt((length / cruise) ** 2 + (1.0 / pace.spring) ** 2)
    cross = v.dq - proj * e / length
    if phase == "hold":
        # Smooth stiffness at the gravitational equilibrium. A wider
        # basin helps arrest an approaching load without wrist wind-up.
        effort = (
            pace.well
            / (1.0 + (pace.well * length / (cruise * pace.hold_radius)) ** 4) ** 0.25
        )
        value = pace.drive
    else:
        value = pace.boost
        if phase == "close":
            value *= pace.soft
        if phase in ("lift", "carry", "place"):
            value *= pace.blend
        if phase in ("withdraw", "release"):
            value *= pace.lateral
    # A force field offers stronger recovery from poor progress when
    # lateral motion, contact forces or the actual pose justify correction.
    # Its stiffness goes down near cruising velocity.
    align = max(0.0, proj) / (speed * pace.leverage)
    away = max(0.0, -proj)
    slip = norm(cross)
    err2 = (slip**2 + 4.0 * away**2) / (speed * pace.alpha) ** 2
    low = 1.0 / (1.0 + align**4)
    response = pace.accel + (1.0 - pace.accel) * err2 / (1.0 + err2)
    # A nearly folded arm has plenty of distance to accelerate.
    if phase == "approach":
        start = max(0.0, min(1.0, (44.0 - v.jaw) / 13.0))
        response *= 1.0 - pace.start * start
    spring = value * response * low / (1.0 + (length / pace.sharp / 23.0) ** 2)
    side = pace.flank * err2 / (1.0 + err2)
    if not moving:
        side *= pace.feedback
    effort += (spring + side * (1.0 - spring)) * (1.0 - effort)
    if phase in ("approach", "descend") and not v.contact.hand_table:
        # For a folded wrist use measured pitch error and free space to
        # fade from gentle startup to full lateral tracking.
        height_term = 1.0 / (1.0 + (max(0.0, v.q[1] + 62.0) / 18.0) ** 4)
        keep = 1.0 - pace.launch * height_term
        effort = keep * effort + (1.0 - keep) / sqrt(
            (length / cruise) ** 2 + (1.0 / pace.spring) ** 2
        )
    if phase == "close" and not v.contact.hand_table:
        quiet = 1.0 / (1.0 + (norm(v.hv) / 42.0) ** 2)
        effort *= 1.0 - pace.contact_turn * (1.0 - quiet)
    if moving and v.contact.hand_table:
        effort += pace.floor * (1.0 - effort)
    if stack_contact:
        # Use the measured relative motion, the jaw plane and the contact
        # state to engage firmer alignment when the load has stopped short.
        relative = v.rv - v.gv
        magnitude = norm(relative)
        quiet = 1.0 / (
            1.0
            + (magnitude / pace.seat_rate) ** 4
            + (norm(v.dq) / pace.loaded_calm) ** 4
        )
        vertical = min(1.0, max(0.0, (-v.jaw_speed - 2.0) / 20.0))
        stiffness = pace.stuck + (pace.seating - pace.stuck) * near
        effort += quiet * (stiffness - effort) * (1.0 - vertical)
        if pace.cush:
            effort *= 1.0 - pace.cush * vertical
        if pace.soft_rise and phase == "lift":
            effort *= 1.0 - pace.soft_rise / (1.0 + (v.red_bottom / 12.0) ** 2)
        if pace.pull:
            # Resolve positional error at the actual gripped point.
            jac = lever_arms(v)[:2]
            gap = v.green[:2, 3] - v.red[:2, 3]
            e[:4] += (
                pace.pull
                * quiet
                * near
                * jac.T
                @ np.linalg.solve(jac @ jac.T + np.eye(2) * 0.6, gap)
            )
    if phase == "lift" and v.green is None:
        damping = min(1.0, max(0.0, (-v.jaw_speed - 1.0) / 20.0))
        effort *= 1.0 - pace.raise_start * damping
    if phase == "close" and pace.touchdown:
        effort *= 1.0 - pace.touchdown / (
            1.0 + (max(0.0, v.hand[2, 3] - 15.0) / 11.0) ** 2
        )
    # Derive the speed from an elastic potential that is quadratic
    # close to the goal, and decreases in stiffness over a large tracking
    # excursion. Prevent the recovery terms from launching a long sweep.
    # This is an equilibrium law about sensed pose, not a command limiter.
    if pace.work_radius:
        nominal = 1.0 / sqrt((length / cruise) ** 2 + (1.0 / pace.spring) ** 2)
        scale = pace.work_radius / (pace.work_radius + length**2 / pace.work_radius)
        if phase == "hold":
            scale = 0.75 + 0.25 * scale
        effort = nominal + scale * (effort - nominal)
    if pace.static_gain and phase in ("close", "reopen", "descend"):
        force = 1.0 / (1.0 + (norm(v.dq) / pace.cross_rate) ** 4)
        effort += (
            pace.static_gain * (1.0 - effort) * force / (1.0 + (length / 14.0) ** 2)
        )
    travel = e * effort
    if phase != "hold":
        travel += pace.friction * np.tanh(travel / 1.1)
    if pace.press and phase in ("approach", "descend", "close", "reopen"):
        force = v.contact.table_force
        relief = pace.press * force / (force + 4.0)
        travel[1] -= 0.6 * relief
        travel[2] -= 0.4 * relief
    if phase == "place" and pace.place_gain:
        gap = v.green[:2, 3] - v.red[:2, 3]
        J = lever_arms(v)[:2]
        travel[:4] += (
            pace.place_gain
            * J.T
            @ np.linalg.solve(J @ J.T + np.eye(2), gap)
            / (1.0 + (norm(v.rv) / 50.0) ** 2)
        )
    if moving or phase == "close":
        # Bias the travel field away from an impending tabletop crossing.
        # Project vertical effort at the hand onto the actual joints.
        if pace.floor_z or pace.sink or pace.safe_z:
            tip = min(z[2] for z in finger_positions(v))
            down = max(0.0, -v.hv[2])
            margin = min(v.hand[2, 3] - 9.0, tip)
            intercept = margin - pace.sink * down
            deficit = max(0.0, pace.floor_z - intercept)
            if deficit > 0:
                z = lever_arms(v)[2]
                travel[:4] += (
                    z * (pace.safe_z * deficit / (1.0 + deficit / 17.0)) / (z @ z + 0.2)
                )
        if pace.slide and phase in ("descend", "close"):
            # Follow a displaced face along the tabletop even when the
            # moving pad is deflected. The jaw intent remains immediate.
            rel = v.hand[:3, :3].T @ (v.red[:3, 3] - v.hand[:3, 3])
            gap = v.red[:2, 3] - (v.hand[:2, 3] - v.hand[:2, 0] * t.depth)
            jac = lever_arms(v)[:2]
            slow = 1.0 / (1.0 + (norm(v.hv) / pace.slide_velocity) ** 2)
            near_r = 1.0 / (1.0 + (norm(gap) / 28.0) ** 4)
            travel[:4] += (
                pace.slide
                * near_r
                * slow
                * jac.T
                @ np.linalg.solve(jac @ jac.T + np.eye(2) * 0.8, gap)
            )
        if pace.kick and v.contact.hand_table:
            travel[1] -= 0.6 * pace.kick
            travel[2] -= 0.4 * pace.kick
        if pace.unwind and phase == "descend":
            slow = 1.0 / (1.0 + (norm(v.dq) / 15.0) ** 2)
            travel += pace.unwind * slow * (e - travel)
    if moving and pace.protect_z:
        z = lever_arms(v)[2]
        a = radians(v.q[0] + 9.26)
        target = v.red[:2, 3] - v.hand[:2, 3]
        z[1:] += radians(target[0] * cos(a) - target[1] * sin(a))
        down = max(0.0, -v.hv[2])
        risk = 1.0 / (1.0 + (max(0.0, height - 17.0) / 24.0) ** 4)
        press = pace.protect_z * risk * down
        travel[:4] += press * z / (z @ z + 0.25)
    if moving and pace.foot_relief:
        force = v.contact.table_force + v.contact.green_force
        press = pace.foot_relief * force / (force + 9.0)
        travel[1:3] -= press
        travel[3] += 0.7 * press
    if phase == "close" and pace.close_center:
        travel += pace.close_center * (e - travel) / (1.0 + (length / 14.0) ** 2)
    if moving and pace.slide_brake:
        down = max(0.0, -v.hv[2])
        near_table = 1.0 / (1.0 + (max(0.0, height - 17.0) / 31.0) ** 4)
        travel -= pace.slide_brake * near_table * down / (down + 80.0) * v.dq
    if moving and pace.recovery_drive:
        # Drive toward the open capture pose when the jaw is impeded.
        stuck = 1.0 / (1.0 + (norm(v.dq) / 32.0) ** 2)
        turning = v.dq[4] ** 2 / (v.dq[4] ** 2 + 80.0**2)
        room = 1.0 / (1.0 + (length / 28.0) ** 2)
        travel += pace.recovery_drive * stuck * room * (e - travel)
        travel[4] /= 1.0 + pace.sweep_cost * turning
    if stack_contact and pace.loaded_ramp:
        # Build load only as the gripper seats. A jaw already at rest
        # with a supported block still receives full corrective authority.
        engage = max(0.0, -v.jaw_speed)
        rising = max(0.0, v.rv[2])
        early = 1.0 / (1.0 + (max(0.0, v.red_bottom - 9.0) / 12.0) ** 4)
        factor = (
            pace.loaded_ramp
            * early
            * (1.0 - 1.0 / (1.0 + (engage / 12.0) ** 2 + (rising / 60.0) ** 2))
        )
        travel *= 1.0 - factor
    if lifting and pace.hold_motion:
        # Independent springs in an elevated grasp keep one disturbed
        # axis from attenuating the restoring forces on other joints.
        relative = restore / (cruise * pace.hold_radius)
        stiffness = (
            pace.hold_reach + (1.0 - pace.hold_reach) / (1.0 + relative**4) ** 0.25
        )
        travel += pace.hold_motion * elevated * (restore * stiffness - travel)
    if lifting and pace.fall_check:
        # Correct a sinking load continuously from height and vertical speed.
        sink = max(0.0, 90.0 - v.red_bottom)
        push = (
            pace.fall_check
            * sink
            / (1.0 + sink / 30.0)
            / (1.0 + (max(0.0, v.rv[2]) / 65.0) ** 2)
        )
        travel[1:3] -= push
    if stack_contact and pace.stall_lift:
        rise = 1.0 / (1.0 + (max(0.0, v.rv[2]) / 65.0) ** 2)
        gate = 1.0 / (1.0 + (max(0.0, v.red_bottom - 12.0) / 16.0) ** 4)
        gap_factor = 1.0 / (1.0 + (29.0 / max(1.0, dist)) ** 4)
        need = pace.stall_lift * gate * rise * gap_factor * (1.0 - vertical)
        travel[1:3] -= need
        travel[3] += pace.carry_ready * need
    if stack_contact and pace.safety_lift:
        # Keep the loaded block off the near edge of green. If the pad
        # starts bearing against the support or the table, unload upward
        # from this measured configuration before attempting more travel.
        pad = min(z[2] for z in finger_positions(v))
        z = lever_arms(v)[2]
        floor = min(pad, v.red_bottom)
        distance = max(0.0, v.green_top + 11.0 - floor)
        lateral = 1.0 / (1.0 + (28.0 / max(0.1, dist)) ** 6)
        opening = max(0.0, v.rv[2])
        load = v.contact.green_force + v.contact.table_force + v.contact.support_force
        stuck = 1.0 / (1.0 + (opening / 54.0) ** 2)
        impulse = pace.resistance * load / (load + 5.0)
        restoring = pace.safety_lift * distance / (distance + 21.0)
        engagement = min(1.0, max(0.0, (v.jaw_speed + 26.0) / 25.0))
        vertical_push = stuck * lateral * (restoring * engagement + impulse)
        travel[:4] += vertical_push * z / (z @ z + 0.55)
        travel[3] += pace.upturn * vertical_push
    if stack_contact and pace.shelf:
        # Restore clearance over the green cube in a low carry.
        low = max(0.0, v.green_top + 11.0 - v.red_bottom)
        reach_weight = 1.0 / (1.0 + (26.0 / max(dist, 0.01)) ** 4)
        z = lever_arms(v)[2]
        slow = 1.0 / (1.0 + (norm(v.rv) / pace.seat_rate) ** 4)
        pres = (1.0 - pace.quiet_shelf * (1.0 - slow)) * (1.0 - vertical * pace.cush)
        travel[:4] += (
            pace.shelf
            * reach_weight
            * low
            * z
            * pres
            / (z @ z + 0.4)
            / (1.0 + (max(0.0, v.rv[2]) / 90.0) ** 2)
        )
    if phase in ("release", "withdraw"):
        rel = v.green[:2, 3] - v.red[:2, 3]
        gap = norm(rel)
        strength = 1.0 / (1.0 + (gap / 22.0) ** 4)
        jac = lever_arms(v)
        # Keep the fixed pad out of the settling path. Resolve the
        # lateral and vertical axes at the block rather than at the wrist.
        min(1.0, max(0.0, (v.jaw - 15.0) / 9.0))
        slipping = not v.contact.grip
        if phase == "release" and not slipping and pace.landing:
            sideways = rel - 0.048 * (v.rv[:2] - v.gv[:2])
            drop = max(0.0, v.red_bottom - v.green_top - 3.0)
            delta = np.array([*sideways, -drop * 0.35])
            desired = jac.T @ np.linalg.solve(jac @ jac.T + np.eye(3) * 0.9, delta)
            travel[:4] += pace.landing * strength * (desired - travel[:4])
        if not slipping and pace.pull_release:
            lead = rel - (v.rv[:2] - v.gv[:2]) * pace.overrun
            travel[:4] += (
                pace.pull_release
                * jac[:2].T
                @ np.linalg.solve(jac[:2] @ jac[:2].T + np.eye(2) * 1.0, lead)
            )
        if slipping and pace.axial_release:
            lateral = pace.relief_arm * v.hand[:2, 0]
            gap_z = max(
                0.0,
                (2 * v.red[2, 3] - v.red_bottom)
                + 18.0
                - min(z[2] for z in finger_positions(v)),
            )
            demand = pace.raise_clear * gap_z / (1.0 + gap_z / 24.0)
            flight = np.array([*lateral, demand]) - pace.upward * v.hv
            desired = jac.T @ np.linalg.solve(jac @ jac.T + np.eye(3) * 0.85, flight)
            travel[:4] += pace.axial_release * strength * (desired - travel[:4])
        if pace.open_clear and slipping:
            pressure = (
                240.0 * max(v.contact.fixed, v.contact.moving) + v.contact.green_force
            )
            demand = pace.open_clear * pressure / (2.0 + pressure)
            travel[1:3] -= demand * 0.5
    if phase == "release" and pace.release_rise:
        opened = min(1.0, max(0.0, (v.jaw - 16.0) / 10.0))
        rise = pace.release_rise * opened / (1.0 + (max(0.0, v.hv[2]) / 90.0) ** 2)
        travel[1] -= 0.62 * rise
        travel[2] -= 0.38 * rise
    if stack_contact and phase == "lift":
        # Around the change of contact, suppress both the quiet-state
        # force boost and any accumulated kinetic energy in the approach.
        # Velocity and jaw movement identify physical seating.
        rise = max(0.0, v.rv[2])
        start = pace.onset / (1.0 + (v.red_bottom / 22.0) ** 4)
        pressure = 1.0 - min(1.0, max(0.0, (v.jaw_speed + 20.0) / 34.0))
        if start:
            launch = e / sqrt((length / cruise) ** 2 + (1.0 / pace.spring) ** 2)
            launch[1:3] -= pace.lift_force / (1.0 + (rise / 65.0) ** 2)
            weight = start * (1.0 - 0.2 * pressure)
            travel += weight * (launch - travel)
        if pace.rise_damping:
            energy = rise**2 / (rise**2 + 140.0**2)
            travel -= pace.rise_damping * energy * v.dq
    if stack_contact and pace.corrective:
        # A lateral rebound must not sweep red across the landing face.
        delta = v.green[:2, 3] - v.red[:2, 3]
        rate = v.rv[:2] - v.gv[:2]
        speed2 = rate @ rate
        toward = (rate @ delta) / max(dist, 0.1)
        stalled = 1.0 / (1.0 + (max(0.0, toward) / pace.vel_scale) ** 2)
        low = 1.0 / (1.0 + (max(0.0, v.green_top + 5.0 - v.red_bottom) / 15.0) ** 4)
        restore = pace.corrective * low * stalled
        if pace.thrust:
            restore *= 1.0 / (1.0 + speed2 / pace.thrust**2)
        jac = lever_arms(v)[:2]
        travel[:4] += (
            restore
            * jac.T
            @ np.linalg.solve(
                jac @ jac.T + np.eye(2) * 0.75,
                (delta - pace.brake_lateral * rate) / (1.0 + (dist / 23.0) ** 2),
            )
        )
    if phase in ("release", "withdraw") and pace.slow_release:
        magnitude = norm(v.hv)
        travel *= 1.0 - pace.slow_release * (magnitude**2 / (magnitude**2 + 50.0**2))
    if phase in ("approach", "descend", "reopen") and pace.yaw_brake:
        # Rapid direction changes during recovery are damped by the actual
        # wrist velocity. Keep the rest of the hand motion independent.
        rotation = v.dq[4]
        travel[4] -= pace.yaw_brake * rotation**3 / (rotation**2 + 120.0**2)
    if lifting and pace.stabilizer:
        reach = max(0.0, 80.0 - v.red_bottom)
        height_term = reach / (reach + 10.0)
        sink = max(0.0, -v.rv[2])
        travel[1:3] -= pace.stabilizer * height_term * sink / (sink + 90.0)
    if stack_contact and pace.damp_load:
        travel -= pace.damp_load * near * v.dq
    if phase == "close" and pace.grip_brake:
        # Brake before the moving jaw reaches the red face. Use only the
        # opposing-pad geometry, instantaneous velocity, and jaw opening.
        # A relative height spring seats the grip without driving the hand
        # further into the tabletop as the jaw reaches the block.
        z = lever_arms(v)[2]
        clearance = v.hand[2, 3] - max(0.0, v.red_bottom)
        closure_weight = 1.0 / (1.0 + (max(0.0, v.jaw - pace.brake_jaw) / 4.5) ** 4)
        motion_error = (pace.seat_height - clearance) * pace.grip_stiffness
        desired = motion_error - pace.grip_brake * (v.hv[2] - v.rv[2])
        change = (desired - pace.grip_axis * (z @ travel[:4])) * closure_weight
        travel[:4] += z * change / (z @ z + 0.25)
        travel -= pace.tracking_brake * closure_weight * v.dq
    return Decision(
        neutral + travel - pace.brake * v.dq - pace.damp * cross, guide.close, phase
    )


class Expert:
    __slots__ = ()

    def act(self, v: View) -> Decision:
        return decide(v)
