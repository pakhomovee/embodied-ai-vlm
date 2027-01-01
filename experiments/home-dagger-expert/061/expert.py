"""Deterministic geometric control using the current mechanical state only."""
from dataclasses import dataclass
from math import atan2, cos, degrees, hypot, pi, radians, sin, sqrt
import numpy as np
from geometry import face_angle, ik, solve, wrap
from observation import View, Decision

@dataclass(frozen=True, slots=True)
class Tuning:
    initial_stack_width:float=8.
    initial_stack_z:float=60.
    transit:float=0.
    transit_floor:float=20.
    transit_buffer:float=12.
    transit_width:float=45.
    transit_foot:float=0.9
    transit_drive:float=0.45
    transit_pitch:float=-8.0
    transit_clear:float=.0
    transit_damping:float=.0
    transit_lateral:float=1.
    transit_look:float=.0
    transit_turn:float=0.
    transit_velocity:float=0.
    transit_zone:float=24.
    transit_rise:float=0.
    transit_span:float=0.
    cushion_pressure:float=0.
    center_bias:float=0.
    anchor_carry:float=0.
    recover_lift:float=0.
    prepare_load:float=0.
    lifted_spin:float=0.
    grip_travel:float=0.
    rise_share:float=.5
    anti_overrun:float=0.
    pad_jacobian:float=0.
    intercept:float=0.
    catch_speed:float=0.
    catch_clearance:float=35.0
    catch_lead:float=0.
    catch_guide:float=0.
    catch_blend:float=0.85
    catch_tilt:float=0.
    slide_lead:float=0.
    carry_catch:float=0.
    close_speed:float=0.
    slip_range:float=0.
    slip_return:float=0.
    roll_prediction:float=0.
    swing_damping:float=0.
    drift_clear:float=0.
    catch_margin:float=3.
    lift_incline:float=39.0
    lift_curvature:float=27.0
    carry_restore:float=.0
    priority_lift:float=.0
    load_axis:float=.0
    fold_lever:float=.0
    fold_angle:float=.0
    lift_balanced:float=.0
    shoulder_clearance:float=.0
    center_lift:float=.0
    high_return:float=.0
    extra_brake:float=.0
    range_margin:float=.0
    grasp_lift:float=0.6
    grasp_stack:float=1.0
    grasp_width:float=12.0
    grasp_gain:float=.6
    grasp_height:float=60.0
    grasp_lead:float=.0
    grasp_risk:float=1.0
    grasp_motion:float=.0
    grasp_weak:float=.0
    grasp_level:float=.0
    grasp_clearance:float=.0
    lift_braking:float=0.
    lift_gravity:float=0.
    lift_span:float=38.
    lift_power:float=.0
    rising_speed:float=225.
    grip_turn:float=.0
    grip_roll:float=.0
    capture_rate:float=.0
    near_hold:float=.0
    lean_risk:float=.0
    upright_risk:float=.0
    depth_recovery:float=0.
    hold_shift:float=.0
    momentum:float=.0
    load_grip:float=.0
    hold_clear:float=10.0
    hold_rate:float=16.0
    hold_lean:float=26.0
    arm_calm:float=10.0
    low_tilt:float=.0
    steady_all:float=.0
    high_clear:float=.0
    gravity_only:float=.0
    limit_open:float=.0
    spare:float=.0
    low_elbow:float=.0
    rise_force:float=0.
    slow_tip:float=0.
    line_up:float=0.
    face_offset:float=0.
    pad_boost:float=.0
    pad_mix:float=.0
    pad_preload:float=0.
    pad_safety:float=.0
    pad_floor:float=11.
    pad_radius:float=13.
    pad_damping:float=0.
    lift_tip:float=0.
    goal_tip:float=0.
    touch_rise:float=0.
    obstructed_raise:float=0.
    lip_radius:float=.0
    load_early:float=.0
    align_clearance:float=.0
    bias_direction:float=0.
    radial_pad:float=0.
    pose_angle:float=0.
    face_servo:float=0.
    face_bearing:float=0.
    transit_phase:float=0.
    phase_area:float=0.
    position_boost:float=0.
    pad_low:float=0.
    target_over:float=0.
    contact_power:float=0.
    rescue_gap:float=0.
    vertical_grip:float=0.
    exit_press:float=0.
    exit_rise:float=0.55
    exit_buffer:float=25.
    exit_look:float=0.08
    exit_tilt:float=0.55
    clear_wrist:float=0.
    contact_wrist:float=0.
    exit_hold:float=1.0
    exit_min:float=.0
    quick:float=0.
    normal_press:float=0.
    escape_offset:float=0.
    clear_safe:float=0.
    leave_height:float=0.
    velocity_margin:float=0.
    avoid_impact:float=.0
    down_pressure:float=.0
    upright_zone:float=0.
    yaw_swing:float=0.
    grip_arc:float=0.
    vertical_progress:float=1.15
    forward_progress:float=1.15
    vertical_room:float=15.
    forward_room:float=8.
    kinematic_balance:float=0.
    gain_adjust:float=0.
    room_max:float=.0
    clearance_motion:float=0.
    gain_height:float=0.
    vertical_reserve:float=.0
    tangent_force:float=.0
    self_relief:float=0.
    yaw_near:float=34.
    yaw_rate:float=0.
    yaw_price:float=.35
    yaw_center:float=.0
    yaw_margin:float=0.
    yaw_look:float=0.
    yaw_brake:float=0.
    spin_energy:float=0.
    spin_region:float=0.
    swing_path:float=0.
    pivot:float=0.
    tilt_grip:float=0.
    rolling:float=0.
    roll_zone:float=190.
    roll_width:float=36.
    roll_reference:float=0.
    roll_side:float=.0
    roll_delta:float=1.
    roll_timescale:float=45.
    flat_drive:float=0.
    reach_projection:float=0.
    edge_stop:float=1.0
    forward_motion:float=0.
    reach_curve:float=.0
    block_protect:float=0.
    block_normal:float=.0
    reach_velocity:float=.0
    contact_press:float=.0
    open_orbit:float=0.
    pass_lift:float=0.
    pass_look:float=.05
    pass_floor:float=13.
    pass_start:float=12.
    pass_reach:float=25.
    pass_lean:float=.45
    pass_pad:float=.7
    pass_vel:float=.0
    pass_drive:float=.0
    inward_force:float=.0
    arm_torque:float=.0
    drop_room:float=.0
    rise_min:float=.0
    low_lock:float=.0
    upper_jaw:float=.0
    softer_side:float=0.
    low_soft:float=.0
    reachable:float=.0
    land_force:float=.0
    land_width:float=5.
    land_range:float=55.
    land_velocity:float=.0
    land_twist:float=.0
    land_flex:float=.46
    land_pan:float=.35
    land_pivot:float=.0
    land_z:float=44.
    land_mix:float=1.
    land_zone:float=0.
    land_span:float=16.
    land_attract:float=0.
    land_flow:float=.0
    land_continue:float=1.
    land_offset:float=.0
    land_near:float=.0
    approach_speed:float=0.
    falling:float=0.
    jaw_cone:float=0.
    posture_level:float=0.
    vertical_feed:float=.0
    early_plane:float=.0
    early_approach:float=.0
    align_velocity:float=0.
    steady_pull:float=0.
    settle_load:float=0.
    descent_pull:float=.0
    radial_pull:float=.0
    swing_pull:float=.0
    pull_floor:float=13.
    pull_rise:float=16.
    pull_reach:float=52.
    pull_rate:float=.0
    pull_limit:float=31.
    pull_lean:float=.0
    pull_look:float=.0
    pitch_share:float=.56
    load_damp:float=0.
    slip_ratio:float=0.
    near_correction:float=0.
    joint_twist:float=0.
    pull_cross:float=.0
    kin_blend:float=.0
    push_away:float=.0
    slide_off:float=.0
    high_pose:float=0.
    soft_active:float=.0
    slope_rate:float=.0
    pull_stop:float=0.
    axis_up:float=0.
    lead_down:float=0.
    angular_speed:float=0.
    twist_law:float=3.0
    twist_length:float=17.
    twist_center:float=0.
    spin_velocity:float=.0
    twist_drag:float=0.0
    top_contact:float=3.
    top_relief:float=.55
    top_height:float=42.
    top_center:float=23.
    top_motion:float=16.
    top_angle:float=.0
    top_drive:float=.5
    finger_shadow:float=.0
    jaw_turn:float=34.0
    jaw_recover:float=16.0
    reopen_goal:float=36.0
    reopen_spring:float=.35
    close_cont:float=.0
    slow_velocity:float=.0
    jaw_delay:float=0.
    contact_rate:float=.0
    recover_yaw:float=0.
    close_lower:float=0.
    cart_gain:float=0.
    cart_xy:float=.7
    cart_z:float=.7
    cart_vertical:float=30.
    cart_radial:float=35.
    cart_error:float=75.
    cart_damping:float=.004
    cart_rate:float=150.
    cart_blend:float=1.
    cart_way:float=0.
    cart_push:float=0.
    cart_down:float=0.
    cart_lift:float=0.
    cart_catch:float=0.
    cart_onset:float=.0
    hover_distance:float=37.0
    hover_base:float=15.0
    hover_bend:float=1.0
    hover_look:float=0.
    exit_path:float=0.
    finger_lift:float=15.
    finger_gap:float=6.
    finger_travel:float=3.
    finger_increment:float=0.
    finger_center:float=.0
    finger_depth:float=.0
    finger_safe:float=.0
    stabilize_xy:float=0.2
    stabilize_lead:float=.0
    release_drive:float=.0
    ball_xy:float=.0
    open_brake:float=.0
    unload_angle:float=.0
    role:float=0.
    correct_z:float=0.
    center_risk:float=0.
    pressured:float=0.
    soft_grip:float=0.6
    soft_edge:float=11.
    soft_width:float=6.
    soft_span:float=18.0
    soft_drive:float=0.3
    soft_damping:float=.01
    soft_wrist:float=92.
    soft_height:float=76.
    soft_speed:float=1.0
    edge_quality:float=.0
    soft_reach:float=0.
    soft_lift:float=0.
    slipping:float=.0
    approach_stability:float=.0
    approach:float=23.
    precision:float=1.05
    speed_damping: float = .005
    load_motion: float = 21.
    load_precision: float = .9
    hover:float=42.0
    depth: float = 22.
    capture:float=20.0
    side:float=15.0
    release:float=11.8
    seat:float=17.5
    wrist: float = 92.
    power: float = .85
    hold_gain: float = .9
    descend:float=80.0
    descent_band: float = 23.
    pitch_off: float = .39
    close_h: float = 14.9
    vel: float = .0
    sweep:float=2.4
    high:float=92.0
    prelift: float = 24.
    seat_alt:float=50.0
    smooth:float=12.
    place_width:float=11.
    velocity_scale:float=36.
    spring:float=2.8
    kick:float=6.
    retreat:float=15.
    load_spring:float=0.0
    load_kick:float=7.
    pinch:float=1.5
    pace:float=13.
    base_roll:float=.29
    up:float=16.
    attack:float=24.
    load_span:float=12.0
    eligible_speed:float=125.
    relief:float=4.
    early:float=.08
    alpha:float=1.1
    rise:float=10.
    withdraw_height:float=91.
    support:float=13.
    brake:float=.013
    margin:float=3.
    re_raise:float=0.
    min_capture:float=6.0
    retreat_jaw:float=22.
    min_pass:float=28.
    prefer:float=90.
    tuck:float=0.
    jaw_gain:float=0.
    hand_speed:float=0.
    blend:float=1.
    opened:float=1.
    opening_z:float=4.0
    back:float=2.
    cutoff:float=28.
    max_gap:float=25.
    arm_rise:float=18.
    lift_anchor:float=-17.0
    support_gain:float=1.0
    phi_gain:float=.95
    damping_hold:float=.008
    height_p:float=0.26
    lift_pace:float=30.
    raise_guard:float=1.5
    pitch_up:float=.85
    pitch_down:float=.75
    fast_band:float=22.
    min_hand:float=56.
    arrest:float=.19
    start_rise:float=.03
    horizon:float=48.
    lead_z:float=.035
    inner_radius:float=116.
    inner_reach:float=155.
    turn_arc:float=116.
    turn_dz:float=72.
    turn_angle:float=107.
    turn_beta:float=.115
    turn_gain:float=.35
    land_tilt:float=-10.
    land_alt:float=46.
    land_speed:float=12.
    land_gain:float=1.55
    land_pull:float=5.
    land_damp:float=.012
    land_scale:float=30.
    guide:float=.0
    land_open:float=1.
    land_out:float=.0
    land_clear:float=8.
    orbit:float=75.
    lift_gain_arm:float=0.026
    angle_mix:float=0.18
    entry_bias:float=0.
    retract:float=0.
    seat_slope:float=0.45
    pan_slope:float=0.92
    wrist_slope:float=0.92
    flight:float=96.0
    lift_flex:float=78.0
    shoulder_ref:float=-10.
    pad_offset:float=1.0
    pad_height:float=3.0
    load_vel:float=.0
    hand_seat:float=0.5
    jaw_adv:float=.0
    exit_speed:float=9.
    max_withdraw:float=80.
    pre_share:float=.37
    ground:float=13.0
    close_depth:float=35.
    close_side:float=18.
    close_lift:float=20.
    min_close:float=12.
    squeeze_force:float=0.45
    surface:float=0.45
    surface_goal:float=29.0
    surface_mix:float=0.6
    surface_pitch:float=0.65
    on_table:float=0.0
    cone:float=0.
    twist:float=121.0
    secure:float=1.0
    clearance:float=50.
    high_zone:float=82.0
    balance_range:float=52.
    calm:float=32.0
    steady:float=0.024
    tilt_allow:float=23.0
    turn_mode:float=0.
    yaw_gain:float=.3
    align_yaw:float=.0
    unfolding:float=0.
    approach_kinetic:float=0.
    carry_wrist:float=83.0
    preserve_yaw:float=0.
    brake_pan:float=0.
    p_grip:float=16.
    carry_velocity:float=80.0
    kinetic:float=0.9
    hold_period:float=116.0
    flight_open:float=1.0
    extension:float=15.0
    flat_clear:float=10.0
    project_time:float=0.075
    projected:float=12.0
    angular_risk:float=6.
    descending:float=80.0
    peak_speed:float=600.
    restitution:float=.00
    open_widen:float=.0
    arrival_z:float=.0
    tuck_radius:float=158.0
    tilt_rate:float=0.55
    tuck_limit:float=37.
    avoid_yaw:float=3.0
    near_green:float=0.
    squeeze_guard:float=0.
    clear_pull:float=0.28
    fall_brake:float=0.
    release_buffer:float=0.
    guard_pressure:float=0.
    prevent_hit:float=0.
    reserve_space:float=4.0
    protect:float=0.65
    react:float=0.
    radar:float=35.0
    projection_time:float=0.04
    pass_margin:float=20.
    shoulder_clear:float=0.
    pitch_balance:float=.65
    extra_height:float=0.
    carry_slope:float=0.
    carry_clear:float=0.
    bridge:float=0.
    floor_lift:float=0.
    floor_span:float=35.
    plane_low:float=8.
    plane_high:float=43.
    forward_share:float=.05
    support_raise:float=0.45
    boost_angle:float=.0
    lift_damp:float=260.0
    flex_clear:float=0.
    earliest:float=0.025
    latest:float=.0
    short_margin:float=0.
    early_radius:float=14.
    late_radius:float=14.
    tilt_span:float=0.
    lift_wrist:float=0.

def norm(v):
    return sqrt(float(v@v))

def bearing(r):
    return atan2(-r[1,0],-r[0,0])

def sag(gravity):
    # Nominal compliance of the native PILOT servo, in physical degrees.
    _,b,c,d,_=gravity
    return np.array([.06,3.388*b-.291*c-.04,3.19*c-.463*d+.08,4.977*d+.08,.04])

def reach(base,p,yaw,depth,side,dz,wrist,tune=None):
    r=hypot(p[0]-base[0],p[1]-base[1])
    if tune is not None and r<tune.tuck_radius:
        # Fold the wrist inward to clear the shoulder at short reach. The
        # cube is still the IK target. Positive tilt would move the wrist
        # center back toward the robot base.
        t=radians(-min(tune.tuck_limit,(tune.tuck_radius-r)*tune.tilt_rate))
        return ik(base,p,yaw,depth,side,dz,t)[0]
    if r<122:
        t=radians(max(-32.,(r-122)*.59))
        q,_=ik(base,p,yaw,depth,side,dz,t)
        return q
    if r>288.:
        # For a pushed block, use a diagonal line of reach. Re-solve the IK
        # along the arc to retain native wrist room, even past the start area.
        tilt=radians(min(59.,max(0.,(r-279.)*.32)))
        for _ in range(10):
            q,slack=ik(base,p,yaw,depth,side,dz,tilt)
            if slack>.45 and q[3]<=wrist+.1 or tilt>=radians(62.):return q
            tilt+=radians(min(6.,max(.4,(.75-slack)/2.6,(q[3]-wrist)*.65)))
        return q
    return solve(base,p,yaw,depth,side,dz,wrist)[0]

def pickup_yaw(v,tuning=Tuning()):
    red=v.red[:3,3]
    face=face_angle(v.red[:3,:3])
    def cost(yaw):
        q,t,slack=solve(v.base,red,yaw,18,0,1)
        # A nearly aligned jaw is valuable. When both opposed approaches
        # require a long turn, prefer geometric clearance and the better
        # conditioned wrist. Otherwise the lagging servo can alternate
        # between the two choices without ever reaching either one.
        turn=abs(q[4]-v.q[4]-tuning.yaw_look*v.dq[4])
        if tuning.yaw_near:
            turn=tuning.yaw_near*np.tanh(turn/tuning.yaw_near)
        if tuning.yaw_rate:turn/=1.+(v.dq[4]/tuning.yaw_rate)**2
        loss=tuning.yaw_price*turn+1.8*abs(abs(q[4])-tuning.prefer)+.1*abs(q[0]-v.q[0])
        loss+=tuning.yaw_center*abs(q[4])
        if v.green is not None:
            x,y=v.green[:2,3]-red[:2]
            a,b=x*cos(yaw)+y*sin(yaw),-x*sin(yaw)+y*cos(yaw)
            gap=min(max(abs(a+23.5)-27,abs(b)-25),max(abs(a-37)-41,abs(b)-26))
            loss+=max(0,3-gap)*28
        loss+=max(0,-slack)*10+degrees(t)*3+max(0,abs(q[4])-145)*20
        if tuning.avoid_yaw:
            near=max(0.,min(1.,(170.-norm(red[:2]-v.base[:2]))/40.))
            loss+=near*tuning.avoid_yaw*max(0.,100.-abs(q[4]))
        if tuning.preserve_yaw:
            loss+=tuning.preserve_yaw*abs(q[4]-v.q[4])*max(0.,min(1.,(85.-v.hand[2,3])/40.))
        return loss
    return min([wrap(face+k*pi/2) for k in range(4)],key=cost)

def steer(v,goal,span,gain,damping):
    # Interpolate toward the geometric goal over the native response interval.
    delta=goal-v.q
    d2=(delta[:4]@delta[:4]+.19*delta[4]**2)/(span*span)
    weight=(1.+gain)/(1.+d2)**.43
    return v.q+weight*delta+sag(v.gravity)-damping*v.dq

def palm_orientation(q):
    # Wrist twist about the tool, corrected for the mounting angle.
    return wrap(radians(q[4]+3.-q[0]-9.26)-.0486795),radians(98.64-q[1]-q[2]-q[3])

def release_ok(v,t):
    if v.green is None:return False
    delta=v.red[:3,3]-v.green[:3,3]
    if not (19.<delta[2]<76.):return False
    gap=norm(delta[:2])
    e=v.contact
    if (v.jaw_speed>9 or not e.grip and v.jaw>18) and gap<t.max_gap and delta[2]<59:
        return True
    if not e.green_table:return False
    if e.on_green and not e.grip:return True
    if e.grip and t.flight_open and coasting(v,t,delta):return True
    rate=v.rv-v.gv+t.hand_seat*(v.hv-v.rv)
    runout=delta[:2]+t.early*rate[:2]
    face=v.green[:3,:3]
    location=max(abs(face[0,:]*delta[0]+face[1,:]*delta[1]))
    footprint=max(abs(face[0,:]*runout[0]+face[1,:]*runout[1]))
    if e.on_green and (not e.grip or (location<t.support and footprint<t.support+t.margin)):

        return True
    return (footprint<t.release and location<t.release+t.margin
            and v.red_bottom-v.green_top<t.seat and rate[2]<55 and norm(rate[:2])<t.eligible_speed)



def coasting(v,t,offset):
    # Estimate the position of the center of mass as opposed load comes
    # off. A level, inward-moving block can start opening over the edge.
    dz=v.red_bottom-v.green_top
    e=v.contact
    rate=v.rv+t.hand_seat*(v.hv-v.rv)-v.gv
    if t.earliest and norm(offset[:2]+t.earliest*rate[:2])>t.early_radius:return False
    if t.latest and norm(offset[:2]+t.latest*rate[:2])>t.late_radius:return False
    if rate[2]>t.descending or norm(rate[:2])>t.peak_speed:
        return False
    normal=v.red[2,:3]
    tilt=degrees(np.arccos(min(1.,float(max(abs(normal))))))
    if tilt>t.flat_clear:return False
    if t.short_margin:
        # A block high above the surface has more time to slide toward
        # an edge. Only start early when the lower face is well aligned.
        dtilt=max(0.,tilt-t.short_margin)
        if dz>t.seat and dtilt*(dz-t.seat)>t.tilt_span:return False
    # At large angular speed the center alone is a poor prediction of the
    # landing contact. Reserve margin for the corner moving into the support.
    up=v.green[:3,:3]
    axes=up[:2,[i for i in range(3) if i!=int(abs(up[2,:]).argmax())]]
    coord=offset[:2]@axes
    vel=rate[:2]@axes
    h=max(.03,t.project_time+t.restitution*sqrt(max(0.,2.*dz/9810.)))
    span=max(abs(coord))
    rotation=radians(tilt)*t.angular_risk
    forecast=coord+h*vel
    slack=t.projected-max(abs(forecast))-rotation
    if dz>t.seat+t.extension+t.arrival_z*max(0.,-rate[2]):return False
    if span>14.5 and coord@vel>=0:return False
    return slack>0. and span<29.+t.open_widen

def upright(v,t):
    if t.secure and v.red_bottom>=t.clearance:
        launch=norm(v.dq)/t.calm
        roll=abs(v.q[4])/t.twist
        center=abs(v.q[0]+9.26)/t.balance_range
        lean=abs(98.64-sum(v.q[1:4]))/t.tilt_allow
        height=v.red_bottom/t.high_zone
        strain=max(center,roll,launch,height,lean)
        # A raised load near full wrist extension need not be moved to
        # any reference height. Brake it locally. A nearly vertical grasp
        # can similarly hold throughout its available reach.
        extended=v.upper[3]-v.q[3] <= t.hold_clear
        aligned=abs(98.64-sum(v.q[1:4]))<t.hold_lean
        quiet=t.arm_calm and norm(v.rv)<t.arm_calm and norm(v.rw)<.2
        balanced=norm(v.dq)<t.hold_rate and (extended or aligned or quiet)
        if strain<1. or balanced:
            return v.q+sag(v.gravity)-t.steady*v.dq
    # The normal mode is elbow-in lift. At elevation, settle the three
    # independent attitude axes into local equilibria so tiny physical
    # tracking errors cannot accumulate through successive stateless calls.
    q=v.q
    d=np.zeros(5)
    d[0]=t.pan_slope*(-9.26-q[0])
    h=t.hold_period
    if t.twist_law==1.:
        d[4]=-t.wrist_slope*h/(2.*pi)*sin(2.*pi*q[4]/h)
    elif t.twist_law==2.:
        d[4]=-t.wrist_slope*h*np.tanh(q[4]/h)
    elif t.twist_law==3.:
        dst=.5*h*(np.tanh((q[4]-.5*h)/t.twist_length)+np.tanh((q[4]+.5*h)/t.twist_length))
        d[4]=t.wrist_slope*(dst-q[4])
    elif t.twist_law==4.:
        d[4]=-t.wrist_slope*q[4]
    else:d[4]=t.wrist_slope*(h*round(q[4]/h)-q[4])
    z=v.red_bottom
    diff=q[1]-q[2]
    axis=t.shoulder_ref+30.*np.tanh((diff-t.shoulder_ref)/t.orbit)
    trim=(axis-diff)*t.hold_gain*.5
    # Stabilize the combined pitch of the upper arm and forearm to avoid
    # a moving wrist limit. Interpolate over the distance to the target.
    total=q[1]+q[2]
    pitch=t.lift_anchor-total
    restoring=.5*t.support_gain*pitch/(1+(pitch/(2*t.lift_pace))**2)**.34
    dz=max(0.,t.flight-z)
    extra=t.height_p*dz/(1+(dz/27.)**2)**.48
    d[1:4]=[restoring+trim-extra,restoring-trim-extra,t.phi_gain*(t.lift_flex-q[3])]
    if t.lift_incline:
        # In a moving lift preserve room to flex the wrist as the two
        # proximal joints straighten. This adds clearance when the load
        # has vertical speed and avoids using the wrist as a hard stop.
        deficit=max(0.,total+t.lift_flex+t.lift_incline-98.64)
        bend=t.lift_curvature*np.tanh(deficit/t.lift_curvature)
        blend=min(1.,max(0.,z/45.))
        d[3]-=t.phi_gain*bend*blend
    if t.carry_restore:
        tilt=98.64-q[1]-q[2]-q[3]
        miss=max(0.,t.fold_angle-tilt)
        d[1:3]-=t.carry_restore*miss/(1.+miss/17.)
    f=1/(1+(norm(d)*t.lift_gain_arm)**2)**.33
    cmd=q+sag(v.gravity)+f*d-t.damping_hold*v.dq
    cmd[4]+=t.twist_drag*(1.-f)*d[4]-t.spin_velocity*v.dq[4]
    if t.reserve_space:
        # Additional clearance is valuable near the table. Reduce effort
        # continuously toward upper reach to arrest a fast-moving lift.
        reserve=1./(1.+(max(0.,z)/115.)**4)
        cmd[1:3]-=t.reserve_space*reserve
    return cmd

def lever_arms(v):
    """Instantaneous translational Jacobian at the gripped center, mm/degree."""
    b=radians(v.q[1]-1.34)
    f=radians(v.q[1]+v.q[2]-7.9)
    a=radians(v.q[0]+9.26)
    x,y,z=v.red[:3,3]-v.base
    u,w=cos(a),-sin(a)
    radius=x*u+y*w
    elbow=30.3992+28.*cos(b)+112.57*sin(b)
    forearm=elbow+134.9*cos(f)+5.2*sin(f)
    elbow_z=112.57*cos(b)-28.*sin(b)
    forearm_z=elbow_z+5.2*cos(f)-134.9*sin(f)
    return np.array([[y,u*z,u*(z-elbow_z),u*(z-forearm_z)],
        [-x,w*z,w*(z-elbow_z),w*(z-forearm_z)],
        [0.,30.3992-radius,elbow-radius,forearm-radius]])*(pi/180.)

def progress(v,t,arm):
    """Add task feedback when a bent-arm IK solution would initially retreat."""
    lift=v.green is None
    height=v.red_bottom
    if lift:
        if height>=50 or not t.vertical_progress:return arm
    else:
        g=v.green[:2,3]-v.red[:2,3]
        distance=norm(g)
        if distance<32:return arm
    j=lever_arms(v)
    z=j[2]
    d=arm[:4]-v.q[:4]-sag(v.gravity)[:4]
    up=v.hv[2]
    if lift or height<22:
        remaining=max(0.,(50. if lift else 34.)-height)
        need=t.vertical_room*remaining/(remaining+15.)/(1.+(max(0.,up)/180.)**2)
        error=max(0.,need-z@d)
        if error>0:
            arm[:4]+=t.vertical_progress*error*z/(z@z+.15)
    elif height>31 and t.forward_progress:
        toward=(g@j[:2])/distance
        advance=toward@d
        moving=max(0.,float(v.hv[:2]@g/distance))
        need=t.forward_room/(1.+(moving/165.)**2)
        error=max(0.,need-advance)
        if error>0:
            # Correct horizontal motion in a direction tangent to the
            # table, preserving the clearance supplied by the lift.
            tangent=toward-z*((toward@z)/(z@z+.01))
            arm[:4]+=t.forward_progress*error*tangent/(toward@tangent+.15)
    return arm

def raise_load(v,t,arm,amount):
    # Transport the contact point vertically during initial engagement.
    # A shallow grasp has less capacity for lateral acceleration. The
    # height target is recomputed from the hull on this same control tick.
    if not amount:return arm
    e=v.contact
    rel=v.hand[:3,:3].T@(v.red[:3,3]-v.hand[:3,3])
    lift=(t.grasp_height if v.green is None else t.initial_stack_z)-v.red_bottom
    engagement=min(1.,max(0.,(t.lift_span-v.red_bottom)/t.lift_span))**.6
    area=hypot(rel[1],rel[2])
    held=min(e.fixed,e.moving)*240.
    weak=max(0.,min(1.,(5.-held)/3.,(-v.jaw_speed-8.)/60.,(1.8-v.flex)/1.8))
    vulnerable=min(1.,max(0.,(area-7.)/8.))
    quality=max(weak,vulnerable)
    factor=amount*engagement*(1.-t.grasp_risk*(1.-quality))
    if t.grasp_weak:factor*=1.-t.grasp_weak*(1.-weak)
    if factor>0:
        p=v.red[:3,3].copy()
        p[2]+=max(4.,lift-t.grasp_lead*v.hv[2])
        angle=bearing(v.hand)
        goal=reach(v.base,p,angle,-rel[0],rel[1],rel[2],t.wrist,t)
        up=steer(v,goal,t.grasp_width if v.green is None else t.initial_stack_width,t.grasp_gain,.006)
        if t.grip_turn:up[4]+=t.grip_turn*(v.q[4]-up[4])
        arm+=factor*(up-arm)
    return arm

def arrest(v,t,arm):
    if t.lift_braking and v.hv[2]>0:
        altitude=min(1.,max(.0,(v.red_bottom-20.)/35.))
        moving=v.hv[2]**2/(v.hv[2]**2+t.rising_speed**2)
        gain=t.lift_braking*altitude*moving
        arm+=gain*(v.q+sag(v.gravity)-t.steady*v.dq-arm)
    return arm

def grip_risk(v,rel,t):
    # The far corner of a loaded block can ride on a fraction of a pad.
    # Derive remaining purchase from the instantaneous footprint. Avoid
    # shearing this contact with a large lateral acceleration.
    edge=hypot(rel[1],rel[2])
    return min(1.,max(0.,(edge-t.soft_edge)/t.soft_width))

def seating_spring(v,t,arm,open_now=False):
    # A vertical seating spring retains contact pressure until the moving
    # jaw actually unloads. Center the load using its current offset. Slow
    # the engagement outside the support region and near contact.
    red=v.red[:3,3]
    g=v.green[:3,3]
    diff=red-g
    dist=norm(diff[:2])
    gap=v.red_bottom-v.green_top
    if dist>t.land_range*1.8 or norm(g[:2]-v.base[:2])<t.inner_radius:return arm
    sight=1./(1.+(dist/t.land_range)**6)
    if t.land_zone:
        h=max(0.,gap-t.land_zone)
        sight*=min(1.,h/t.land_span)
    if t.land_velocity:
        sight/=1.+(norm(v.hv)/t.land_velocity)**2
    if t.land_attract:
        # Keep the field active over a stationary opening and reduce
        # pressure once contact is established.
        sight*=max(0.,min(1.,gap/t.land_attract))
    if t.land_flow:
        sight/=1.+(max(0.,-v.hv[2])/t.land_flow)**2
    if open_now:sight*=t.land_continue
    goal=g.copy();goal[2]=t.land_z+(g[2]-14.5)
    rel=v.hand[:3,:3].T@(red-v.hand[:3,3])
    yaw=bearing(v.hand)
    if t.land_twist:
        direct=atan2(g[1]-v.base[1],g[0]-v.base[0])
        want=direct+radians(round(v.q[4]/72.)*72.)
        yaw+=t.land_twist*wrap(want-yaw)
    q=reach(v.base,goal,yaw,-rel[0],rel[1],rel[2],t.carry_wrist or t.wrist)
    delta=q-v.q
    correction=t.land_force*np.tanh((delta-t.land_pivot*v.dq)/t.land_width)
    correction[3]*=t.land_flex
    correction[0]*=t.land_pan
    aimed=q+sag(v.gravity)+correction-t.land_damp*v.dq
    aimed[4]=arm[4]
    return arm+sight*t.land_mix*(aimed-arm)

def over_support(v,t,arm):
    # Control vertical separation and the two horizontal axes independently
    # once the gripped block is over the destination. A finite settling gap
    # is deliberate. Continue to track the physical support if it moves.
    r=v.red[:3,3];g=v.green[:3,3]
    delta=r-g+t.pull_look*(v.hv-v.gv)
    height=v.red_bottom-v.green_top+t.pull_look*(v.hv[2]-v.gv[2])
    d=norm(delta[:2])
    err=max(0.,height-t.pull_floor)
    zone=min(1.,err/t.pull_rise)/(1.+(d/t.pull_reach)**4)
    if t.pull_rate:
        zone/=1.+(norm(v.hv)/t.pull_rate)**2
    b=radians(v.q[0]+9.26)
    u,w=cos(b),-sin(b)
    dr=u*delta[0]+w*delta[1]
    lateral=u*delta[1]-w*delta[0]
    lever=max(80.,norm(r[:2]-v.base[:2]))
    down=t.descent_pull*err/(1.+(err/t.pull_limit)**2)**.5
    arm[1]+=zone*t.pitch_share*down
    arm[2]+=zone*(1.-t.pitch_share)*down
    arm[3]+=zone*(t.radial_pull*dr-t.pull_lean*down)
    arm[0]+=zone*t.swing_pull*degrees(atan2(lateral,lever))
    return arm

def Cartesian(v,t,arm,goal,p,yaw,depth,side,dz,flex,scale):
    # Solve for a reach along the measured Cartesian displacement. Move
    # the reference more slowly than a distant target to avoid a discontinuity
    # when the nominal and corrected wrist solutions differ.
    red=v.red[:3,3]
    offset=p-red
    distance=norm(offset)
    w=scale/(1.+(distance/t.cart_error)**4)
    speed=norm(v.dq[:4])
    drive=1./(1.+(speed/t.cart_rate)**2)**.5
    shift=offset.copy()
    shift[:2]*=t.cart_xy/(1.+(norm(offset[:2])/t.cart_radial)**2)**.5
    shift[2]*=t.cart_z/(1.+(offset[2]/t.cart_vertical)**2)**.5
    q=reach(v.base,p+drive*shift,yaw,depth,side,dz,flex)
    if abs(q[4]-v.q[4])>110.:return arm
    out=q+sag(v.gravity)-t.cart_damping*v.dq
    out[4]=arm[4]
    if t.cart_way:
        out[:4]+=t.cart_way*(goal[:4]-v.q[:4])
    return arm+w*(out-arm)

def transit_path(v,t):
    # Blend the transit and seating solutions by instantaneous clearance.
    # Include a fingertip that sits below the object after a deep grasp.
    red=v.red[:3,3];goal=v.green[:3,3];d=goal[:2]-red[:2]
    distance=norm(d)
    lowest=min(z[2] for z in finger_positions(v))
    z=v.red_bottom+t.transit_foot*min(0.,lowest-v.red_bottom)
    z+=t.transit_look*min(300.,max(-350.,v.hv[2]))
    slack=v.green_top+t.transit_floor-z
    lateral=min(1.,max(0.,(distance-t.transit_buffer)/t.transit_zone))
    blocked=min(1.,max(0.,slack/t.transit_width))
    low=blocked*blocked*(3.-2.*blocked)*lateral
    if t.transit_velocity:
        low/=1.+(max(0.,v.hv[2])/t.transit_velocity)**2
    p=goal.copy()
    p[:2]-=d*t.transit_lateral*low
    alt=seated_alt(v,t,distance)
    p[2]=alt+(t.high-alt)*low
    return p,low

def transport(v,p,t,phase,blend_lift=None):
    yaw=bearing(v.hand)
    red=v.red[:3,3]
    rel=v.hand[:3,:3].T@(red-v.hand[:3,3])
    depth,side,dz=-rel[0],rel[1],rel[2]
    dist=norm(v.green[:2,3]-red[:2])
    heading=atan2(p[1]-v.base[1],p[0]-v.base[0])
    want=heading+radians(round(v.q[4]/72.)*72)
    carry_yaw=wrap(yaw+t.base_roll*wrap(want-yaw))
    if t.turn_mode==1.:
        carry_yaw=heading+radians(v.q[4]-t.yaw_gain*45.*sin(radians(4.*v.q[4])))
    elif t.turn_mode==2.:
        carry_yaw=heading+radians((1.-t.yaw_gain)*v.q[4])
    elif t.turn_mode==3.:
        carry_yaw=heading+radians(v.q[4]-t.yaw_gain*60.*np.tanh(v.q[4]/60.))
    if t.rolling:
        # Spin the loaded hand about the held block when the wrist would
        # otherwise reach beyond it. An eccentric grip can buy radial reach
        # by bringing its offset in line with the forearm.
        radius=norm(v.green[:2,3]-v.base[:2])
        reach_weight=min(1.,max(0.,(radius-t.roll_zone)/t.roll_width))
        allowed=degrees(atan2(.218-side,max(1.,depth-7.9)))
        desired=t.roll_delta*allowed+t.roll_reference
        if t.roll_side:reach_weight*=min(1.,abs(side)/t.roll_side)
        seek=t.roll_timescale*np.tanh((desired-v.q[4])/t.roll_timescale)
        yaw_goal=heading+radians(v.q[4]+t.rolling*seek)
        carry_yaw+=reach_weight*wrap(yaw_goal-carry_yaw)
    if t.line_up:
        # The fixed pad should pass beside a flat face, not over a tall
        # corner of the support. Use the nearest equivalent alignment.
        edge=face_angle(v.green[:3,:3])+radians(t.face_offset)
        carried=.25*sin(4.*(edge-yaw))
        aim=yaw+t.line_up*carried
        q=t.face_servo if t.face_servo else 1.
        carry_yaw+=q*wrap(aim-carry_yaw)
    if t.align_yaw:
        diff=wrap(face_angle(v.green[:3,:3])-face_angle(v.red[:3,:3]))
        carry_yaw+=t.align_yaw*(diff-round(diff/(.5*pi))*(.5*pi))
    fragile=t.soft_grip*grip_risk(v,rel,t) if t.soft_grip and v.contact.grip else 0.
    if t.pad_mix:
        fragile*=1.-t.pad_mix*min(1.,max(0.,(-dz-1.)/10.))
    if t.edge_stop:fragile*=1.-t.edge_stop/(1.+(dist/34.)**4)
    flex=t.carry_wrist or t.wrist
    if fragile:
        flex+=fragile*(t.soft_wrist-flex)
        p=p.copy()
        if p[2]>t.soft_height:p[2]+=fragile*(t.soft_height-p[2])
        p+=fragile*t.soft_reach*(red-p)
    if phase=='lift' and t.lift_wrist:flex=t.lift_wrist
    if t.flat_drive:
        flex+=t.flat_drive*(v.upper[3]-flex)*min(1.,max(0.,(55.-dist)/28.))
    goal=reach(v.base,p,carry_yaw,depth,side,dz,flex,t if t.near_green else None)
    if abs(goal[4]-v.q[4])>135:
        # Favor the reachable yaw continuous with the held wrist.
        phi=atan2(p[1]-v.base[1],p[0]-v.base[0])
        goal=reach(v.base,p,phi+radians(.77*v.q[4]),depth,side,dz,flex,t if t.near_green else None)
    speed=norm(v.dq[:4])
    diff=norm(goal-v.q)
    near=1/(1+(diff/t.load_span)**2)
    weight=float(phase=='lift') if blend_lift is None else blend_lift
    if blend_lift is not None:near*=1.-.93*weight
    elif phase=="lift":near*=.07
    gain=t.load_precision+near*(t.sweep/(1.+(speed/t.velocity_scale)**2)+t.load_spring/(1.+(speed/t.load_kick)**2))
    span=(1-weight)*t.load_motion+weight*t.smooth
    # Follow the center of the grasped body. Protect the contact from
    # high-energy reversals while closing the last gap to the support.
    if fragile:
        span+=fragile*(t.soft_span-span)
        gain+=fragile*(t.soft_drive-gain)
    arm=steer(v,goal,span,gain,t.speed_damping+t.load_vel+t.soft_damping*fragile)
    if t.kinetic and weight<1.:
        delta=goal-v.q
        speed=norm(v.dq[:4])
        w=(1.-weight)*(1.-fragile*t.soft_speed)*t.kinetic*speed**2/(t.carry_velocity**2+speed**2)
        arm+=w*(goal+sag(v.gravity)-arm)
    if t.cart_gain and phase!='lift':
        arm=Cartesian(v,t,arm,goal,p,carry_yaw,depth,side,dz,flex,t.cart_gain)
    if blend_lift is None and v.red_bottom<t.prelift and dist>t.min_pass:
        arm[1:3]-=t.up*((t.prelift-v.red_bottom)/t.prelift)**1.4/(1+(norm(v.rv)/125.)**2)
    return arm

def seated_alt(v,t,dist):
    # Target a small free settling gap. Allow the lowest jaw to clear green
    # at the actual pitch and grasp offset, then unload as the jaw opens.
    lo=t.seat_alt
    if t.pad_offset:
        a=v.finger[2]@np.array([-12.,0.,-104.41,1.])
        b=v.pad[2]@np.array([-9.,-81.98,19.,1.])
        need=v.green_top+v.red[2,3]-min(a,b)+t.pad_height
        lo+=t.pad_offset*max(0.,need-lo)
    dz=max(0.,dist-t.place_width)*t.seat_slope
    if t.hover_distance:
        future=v.red[:2,3]+t.hover_look*v.hv[:2]
        offset=norm(future-v.green[:2,3])
        dz+=t.hover_bend*(t.hover_base/(1.+(t.hover_distance/max(1.,offset))**2)-dz)
    return min(t.high,lo+dz)

def inward(v,t):
    """Approach a support under the wrist with the pad offset facing inward."""
    green=v.green[:3,3];red=v.red[:3,3]
    r=norm(green[:2]-v.base[:2])
    rel=v.hand[:3,:3].T@(red-v.hand[:3,3])
    y,tilt=palm_orientation(v.q)
    direction=atan2(green[1]-v.base[1],green[0]-v.base[0])
    # Keep a near-aligned useful orientation even when there is little offset.
    sign=1. if rel[1]>1.5 or rel[1]>=-1.5 and v.q[4]>0. else -1.
    roll=sign*t.turn_arc
    aligned=v.q[4]*sign
    if aligned<t.turn_angle:
        # Turn about the loaded block where the wrist can sweep freely.
        p=v.base.copy()
        p[:2]+=np.array([cos(direction),sin(direction)])*t.inner_reach
        p[2]=t.turn_dz
        target=y+t.turn_beta*radians(roll-v.q[4])
        goal=reach(v.base,p,target,-rel[0],rel[1],rel[2],t.wrist)
        goal[4]=v.q[4]+t.turn_beta*(roll-v.q[4])
        arm=steer(v,goal,14.,t.turn_gain,.012)
        return Decision(arm,True,'carry')
    gap=norm(red[:2]-green[:2])
    p=green.copy()
    p[2]=t.land_alt+t.guide*min(33.,max(0.,gap-11.))
    goal=ik(v.base,p,direction+radians(roll),-rel[0],rel[1],rel[2],radians(t.land_tilt))[0]
    gain=t.land_gain+t.land_pull/(1+(norm(v.dq[:4])/t.land_scale)**2)
    arm=steer(v,goal,t.land_speed,gain,t.land_damp)
    return Decision(arm,True,'carry' if gap>18 else 'place')

def exit_arm(v,t,arm):
    # Open fingers can catch the new tower if the arm follows through
    # downward. Prioritize increasing clearance in the direction normal
    # to the table. Retain the measured roll and pan during withdrawal.
    e=v.contact
    if t.guard_pressure:
        push=e.green_force+e.support_force
        lift=push/(1.+push/16.)*t.guard_pressure
        arm[1]-=lift*.62
        arm[2]-=lift*.38
    if e.grip:
        if t.release_buffer:
            knee=max(0.,v.green_top+14.-v.hand[2,3])
            arm[1:3]-=t.release_buffer*knee/(1.+knee/12.)
        return arm
    if t.exit_press or t.exit_rise:
        # Track the lower of the two real fingertips. Crossing the red
        # top once is insufficient if the arm is already falling toward it.
        floor=min(x[2] for x in finger_positions(v))
        top=2*v.red[2,3]-v.red_bottom
        gap=floor-top
        pressure=e.fixed_down+e.moving_down+e.green_force
        need=max(0.,t.exit_buffer-gap-t.exit_look*min(0.,v.hv[2]))
        demand=t.exit_press*pressure/(1.+pressure/26.)+t.exit_rise*need/(1.+(need/38.)**2)**.5
        arm[1]-=.55*demand
        arm[2]-=.45*demand
        arm[3]+=t.exit_tilt*demand
    if t.fall_brake:
        delta=max(0.,-v.hv[2])
        arm[1:3]-=t.fall_brake*delta/(1+delta/300.)
    if t.clear_pull:
        d=max(0.,v.red[2,3]+41.-v.hand[2,3])
        arm[1:3]-=t.clear_pull*d/(1.+d/40.)
    return arm

def clearing(v,t):
    # The first few millimeters of opening are the tightest. Let the moving
    # finger provide lateral room before the fixed pad leaves vertically.
    rel=v.hand[:3,:3].T@(v.red[:3,3]-v.hand[:3,3])
    yaw,tilt=palm_orientation(v.q)
    margin=max(0.,v.jaw-16.)
    space=t.finger_gap*margin/(margin+t.finger_travel)
    target=v.hand[:3,3].copy()
    target[:2]+=space*v.hand[:2,0]+t.finger_center*(v.green[:2,3]-v.red[:2,3])
    target[2]+=t.finger_lift+t.finger_increment*margin
    if t.finger_depth:
        # Solve a clearance target at the actual height of the supported
        # body, including its overhang and the remaining fixed-pad contact.
        idea=v.red[:3,3].copy()
        idea[2]+=t.finger_lift
        goal=reach(v.base,idea,yaw,t.finger_depth+space,rel[1],0,t.wrist)
    else:
        goal=ik(v.base,target,yaw,0,0,0,tilt)[0]
    return steer(v,goal,13.,.35,t.brake)

def open_and_retreat(v,t):
    """Follow the loaded cube through jaw opening and clear the fixed pad."""
    e=v.contact; red=v.red[:3,3];hand=v.hand[:3,3]
    yy,tt=palm_orientation(v.q)
    if v.jaw<t.cutoff or e.grip:
        # Give the fixed finger clearance as the moving pad recedes.
        p=hand.copy()
        p[:2]+=v.hand[:2,0]*t.relief
        p[:2]+=t.alpha*(v.green[:2,3]-red[:2]) if e.grip else 0.
        p[2]+=t.rise*(1. if v.jaw>20 or not e.grip else .0)
        goal=ik(v.base,p,yy,0,0,0,tt)[0]
        release_command=steer(v,goal,8.,.0,t.brake)
        if not e.grip and t.opened==0:
            return Decision(release_command,False,'release')
        p=v.green[:3,3].copy()
        p[2]=seated_alt(v,t,norm(red[:2]-p[:2]))+t.opening_z
        if not e.grip:
            p[:2]+=t.back*v.hand[:2,0]
            p[2]+=t.arm_rise+t.jaw_adv*(v.jaw-18.)
        if norm(v.green[:2,3]-v.base[:2])<t.inner_radius:
            support=inward(v,t).arm
            if not e.grip:
                support=support+np.array([0.,-t.land_clear,0.,0.,0.])
            value=t.land_open if e.grip else t.land_out
            return Decision((1.-value)*release_command+value*support,False,'release')
        if e.grip:
            p[:2]+=t.stabilize_xy*(p[:2]-red[:2])-t.stabilize_lead*v.hv[:2]
            p[2]+=t.correct_z*max(0.,v.green_top+8.-v.red_bottom)
        support=transport(v,p,t,'place')
        weight=t.blend if e.grip else t.opened
        arm=(1.-weight)*release_command+weight*support
        if not e.grip and t.exit_path:
            arm+=t.exit_path*(clearing(v,t)-arm)
        if e.grip:
            if t.land_force:arm=seating_spring(v,t,arm,True)
            if t.descent_pull or t.radial_pull or t.swing_pull:arm=over_support(v,t,arm)
        return Decision(exit_arm(v,t,arm),False,'release')
    if hand[2]<t.max_withdraw:
        p=hand.copy(); p[2]=t.withdraw_height;p[:2]+=v.hand[:2,0]*t.relief
        goal=reach(v.base,p,yy,0,0,0,t.wrist)
        arm=steer(v,goal,t.exit_speed,.0,.005)
        if norm(v.green[:2,3]-v.base[:2])>=t.inner_radius:
            arm=exit_arm(v,t,arm)
        return Decision(arm,False,'withdraw')
    arm=v.q+sag(v.gravity)
    if t.exit_hold and norm(v.green[:2,3]-v.base[:2])>=t.inner_radius:
        arm+=t.exit_hold*(exit_arm(v,t,arm.copy())-arm)
    return Decision(arm,False,'settle')

def finger_positions(v):
    return (v.finger[:3]@np.array([-12.,0.,-104.41,1.]),
            v.pad[:3]@np.array([-9.,-81.98,19.,1.]))

def swing_clear(v,t,arm):
    # A moving finger can reach green before an otherwise sound pickup.
    # Find the closest point on each swept tip and lift over the obstacle.
    if v.green is None or not (t.protect or t.react or t.shoulder_clear):return arm
    effort=0.
    if t.protect:
        for tip in finger_positions(v):
            rel=tip[:2]-v.green[:2,3]
            dr=tip-v.hand[:3,3]
            a,b,c=v.hw
            dx=v.hv[0]+b*dr[2]-c*dr[1]-v.gv[0]
            dy=v.hv[1]+c*dr[0]-a*dr[2]-v.gv[1]
            dz=v.hv[2]+a*dr[1]-b*dr[0]-v.gv[2]
            tau=min(t.projection_time,max(0.,-(dx*rel[0]+dy*rel[1])/(dx*dx+dy*dy+10.)))
            closest=hypot(rel[0]+tau*dx,rel[1]+tau*dy)
            margin=t.pass_margin+v.green_top-(tip[2]+tau*min(0.,dz))
            risk=max(0.,margin)/(1.+(closest/t.radar)**6)
            effort=max(effort,risk)
    safety=effort*t.protect/(1.+effort/60.)
    safety+=t.react*v.contact.green_force/(1.+v.contact.green_force/40.)
    if t.shoulder_clear and v.q[1]>-58:
        safety+=t.shoulder_clear*v.contact.self_force/(1.+v.contact.self_force/40.)
    arm[1]-=.54*safety
    arm[2]-=.46*safety
    arm[3]+=t.pitch_balance*safety
    return arm

def decide(v:View,t=Tuning()):
    e=v.contact; red=v.red[:3,3];hand=v.hand[:3,3]
    rel=v.hand[:3,:3].T@(red-hand)
    depth,side,dz=-rel[0],rel[1],rel[2]
    yaw=bearing(v.hand)
    if (not np.all(np.isfinite(v.q)) or not np.all(np.isfinite(red)) or red[2]<-40
        or v.green is not None and (not np.all(np.isfinite(v.green)) or v.green[2,3]<-40)):
        return Decision(v.q,e.grip,'stop','invalid state or fallen block')
    if 240*max(e.fixed,e.moving)>250:
        return Decision(v.q,e.grip,'stop','jaw load outside simulation guard')
    releasing=release_ok(v,t)
    if releasing:
        return open_and_retreat(v,t)
    if e.grip:
        if v.green is None:
            arm=raise_load(v,t,upright(v,t),t.grasp_lift)
            arm=arrest(v,t,arm)
            return Decision(progress(v,t,arm),True,'hold' if v.red_bottom>=50 else 'lift')
        green=v.green[:3,3]
        dist=norm(red[:2]-green[:2])
        if norm(green[:2]-v.base[:2])<t.inner_radius and (red[2]>30 or dist<50):
            return inward(v,t)
        ground=v.red_bottom
        if t.lift_tip:
            tip=min(z[2] for z in finger_positions(v))
            ground+=t.lift_tip*(min(tip,ground)-ground)
        if ground<t.prelift and dist>t.min_pass:
            p=red.copy()
            # Accelerate to positive clearance while beginning to carry.
            share=t.pre_share*min(1.,max(0.,ground/27))
            p[:2]+=share*(green[:2]-red[:2])
            p[2]=t.high
            phase='lift'
        else:
            p=green.copy()
            p[2]=seated_alt(v,t,dist)
            phase='carry' if dist>18 else 'place'
        if t.bridge:
            # Blend continuously from gaining clearance to horizontal reach.
            # There is no phase switch in the reference surface.
            z=v.red_bottom
            if t.flex_clear:
                floor=min(z,*(tip[2] for tip in finger_positions(v)))
                z+=t.flex_clear*(floor-z)
            low=t.plane_low
            gain=min(1.,max(0.,(z-low)/(t.plane_high-low)))
            gate=min(1.,max(0.,(dist-15.)/20.))
            part=1.-(1.-gain)*(1.-t.forward_share)*gate
            p=green.copy()
            p[:2]=red[:2]+part*(green[:2]-red[:2])
            p[2]=seated_alt(v,t,dist)+(t.high-seated_alt(v,t,dist))*gate*(1.-gain)
            p[2]+=t.floor_lift*gate*(1.-gain)
            phase='lift' if part<.35 else 'carry' if dist>18 else 'place'
        if t.extra_height:
            pad=min(z[2] for z in finger_positions(v))
            gap=min(pad,v.red_bottom)-v.green_top
            p[2]+=t.extra_height*max(0.,10.-gap)*min(1.,max(0.,(dist-14.)/25.))
        if t.pad_boost:
            # Raise the transit surface to compensate for the real pad
            # height, not just the lower face of a centered red block.
            pad=min(z[2] for z in finger_positions(v))
            need=max(0.,v.red_bottom-pad)
            gate=min(1.,max(0.,(dist-13.)/23.))
            p[2]+=t.pad_boost*need*gate
        blend_lift=None
        if t.transit:
            bridge,blend_lift=transit_path(v,t)
            p+=t.transit*(bridge-p)
            phase='lift' if blend_lift>.62 else 'carry' if dist>18. else 'place'
        arm=transport(v,p,t,phase,blend_lift)
        if t.transit_drive or t.transit_rise:
            if blend_lift is None:_,blend_lift=transit_path(v,t)
            # The sum of shoulder and elbow bends controls the combined
            # pitch of the forearm. Direct vertical effort is strongest
            # when the lower pad or object is about to hit the support.
            pull=t.transit_drive*max(0.,arm[1]+arm[2]-t.transit_pitch)
            pull=blend_lift*(pull+t.transit_rise)
            arm[1]-=pull*t.rise_share
            arm[2]-=pull*(1.-t.rise_share)
            arm[3]+=pull*t.transit_clear
        if t.pad_safety or t.touch_rise:
            pad=min(z[2] for z in finger_positions(v))
            lowest=min(pad,v.red_bottom)
            margin=max(0.,v.green_top+t.pad_floor-lowest)
            exposure=min(1.,max(0.,(dist-t.pad_radius)/18.))
            relief=t.pad_safety*exposure*margin/(1.+(margin/32.)**2)**.5
            if t.pad_damping:
                relief/=1.+(max(0.,v.hv[2])/t.pad_damping)**2
            force=e.green_force+(e.support_force if not e.on_green else 0.)
            relief+=t.touch_rise*force/(1.+force/15.)
            arm[1]-=.63*relief
            arm[2]-=.37*relief
            arm[3]+=t.radial_pad*relief
        if t.pass_lift:
            z=v.red_bottom
            floor=z+t.pass_pad*(min(z,*(tip[2] for tip in finger_positions(v)))-z)
            descending=max(0.,-v.hv[2])
            clearance=floor-v.green_top
            need=max(0.,t.pass_floor-clearance+t.pass_look*descending)
            exposed=min(1.,max(0.,(dist-t.pass_start)/t.pass_reach))
            push=t.pass_lift*exposed*need/(1.+(need/30.)**2)**.5
            if t.pass_vel:push/=1.+(max(0.,v.hv[2])/t.pass_vel)**2
            arm[1]-=.55*push;arm[2]-=.45*push
            arm[3]+=t.pass_lean*push
        if t.carry_clear:
            floor=min(v.red_bottom,*(z[2] for z in finger_positions(v)))
            risk=max(0.,v.green_top+8.-floor)*min(1.,max(0.,(dist-12.)/20.))
            strength=t.carry_clear*risk/(1.+(risk/35.)**2)**.5
            arm[1]-=.55*strength;arm[2]-=.45*strength
            arm[3]+=t.carry_slope*strength
        if t.support_raise:
            # Act on actual clearance, even when the block has not yet
            # reached the edge of the support.
            room=max(0.,t.floor_span-v.red_bottom)
            leverage=min(1.,max(0.,(dist-10.)/24.))
            push=t.support_raise*leverage*room/(1.+(room/42.)**2)**.5
            if t.lift_damp:push/=1.+(max(0.,v.hv[2])/t.lift_damp)**2
            arm[1]-=.55*push
            arm[2]-=.45*push
            arm[3]+=t.boost_angle*push
        if t.prevent_hit:
            pressure=e.green_force+(e.support_force if not e.on_green else 0.)
            relief=t.prevent_hit*pressure/(1.+pressure/15.)
            arm[1:3]-=.5*relief
        if t.land_force:arm=seating_spring(v,t,arm)
        if t.descent_pull or t.radial_pull or t.swing_pull:
            arm=over_support(v,t,arm)
        arm=raise_load(v,t,arm,t.grasp_stack)
        return Decision(progress(v,t,arm),True,phase)
    # A pad pushing onto red from above cannot close around it. Relieve
    # compression while steering to the nearest useful opening. Ordinary side
    # contact is still a reason to close immediately when capture is viable.
    down=max(e.fixed_down,e.moving_down)
    if t.top_contact and down>t.top_contact and e.red_table and dz>7.:
        p=red.copy();p[2]=t.top_height
        aim=yaw
        if t.top_angle:aim+=t.top_angle*wrap(pickup_yaw(v,t)-yaw)
        goal=reach(v.base,p,aim,t.top_center,0.,1.,t.wrist,t)
        arm=steer(v,goal,t.top_motion,t.top_drive,.012)
        pull=t.top_relief*down/(1.+down/22.)
        arm[1]-=.6*pull
        arm[2]-=.4*pull
        arm[3]+=.55*pull
        return Decision(arm,False,'reopen')
    # The gripping frames can still surround a slipping block after one
    # face loses pressure. Keep the jaw closing if a real contact remains.
    floating=not e.red_table and v.red_bottom>t.catch_margin
    available=floating and not e.tower and max(e.fixed,e.moving)>1.e-8
    if available and t.slip_return and 10.<v.jaw<25. and 5.<depth<28. and abs(side)<19 and -20.<dz<23.:
        goal=red.copy()
        goal[2]+=min(15.,max(0.,-v.rv[2])*.04)
        target=reach(v.base,goal,yaw,15.,.65*side,.65*dz,t.wrist,t)
        return Decision(steer(v,target,t.slip_return,.3,.01),True,'close')
    near=(t.min_capture<depth<t.close_depth and abs(side)<t.side and -t.ground<dz<t.capture)
    if t.cone and v.jaw>20.:
        # With the red block within the projected sweep, a single pad can
        # already touch the block. Check that the opposite pad can get behind it.
        fringe=t.cone*max(0.,min(1.,(v.jaw-20.)/16.))
        near|=(6.<depth<t.close_depth+fringe and abs(side)<t.side and -t.ground<dz<t.capture)
    # A blocked open finger above the block needs vertical clearance.
    # Red touching the stationary shoulder does not imply that a finger
    # is blocked. Only a pad in physical contact may force this retreat.
    perched=(max(e.fixed,e.moving)>1.e-8 and (depth<6 or depth>38 or abs(side)>17) and 5<dz<43)
    closing=v.jaw_speed<-12 and v.jaw<43
    if (near and v.jaw>t.min_close and (v.jaw_speed<18 or t.jaw_turn and v.jaw>t.jaw_turn)) or (closing and v.jaw>t.min_close and 4<depth<39 and abs(side)<t.close_side and -max(12.,t.ground)<dz<t.close_lift):
        p=red.copy();p[2]=15.4-t.tuck
        if floating and t.catch_blend:
            p[2]+=t.catch_blend*(red[2]-p[2])
            p[:2]+=t.catch_lead*v.rv[:2]
        goal=reach(v.base,p,yaw,t.p_grip+t.jaw_gain*(v.jaw-18.)/26.,0,1,t.wrist,t)
        arm=steer(v,goal,t.pace,t.pinch,t.speed_damping+t.hand_speed)
        if t.squeeze_force:
            unloading=t.squeeze_force*e.table_force/(1.+e.table_force/32.)
            arm[1]-=.62*unloading
            arm[2]-=.38*unloading
        return Decision(arm,True,'close')
    pitch=v.q[1]+v.q[2]+v.q[3]
    if t.squeeze_guard and v.q[1]>-58. and e.self_force>t.squeeze_guard:
        # Unload a compressed shoulder and change the line of approach.
        p=red.copy();p[2]=max(37.,red[2]+18.)
        preferred=pickup_yaw(v,t)
        goal=ik(v.base,p,preferred,t.depth,0,1,radians(-22.))[0]
        return Decision(steer(v,goal,15.,.45,.013),False,'reopen')
    if v.q[1]>-58 and ((v.jaw<t.retreat_jaw or v.jaw_speed>35) and hand[2]<40 or e.hand_table and not near or perched):
        if t.jaw_recover and not e.hand_table and not perched:
            p=red.copy();p[2]=t.reopen_goal
            aim=yaw+t.recover_yaw*wrap(pickup_yaw(v,t)-yaw)
            goal=reach(v.base,p,aim,t.depth,0,1,t.wrist,t)
            arm=steer(v,goal,t.jaw_recover,t.reopen_spring,.012)
            return Decision(swing_clear(v,t,arm),False,'reopen')
        sc=t.retreat*(1.+t.re_raise*float(e.hand_table))
        offset=np.array([0.,-sc,-sc*.8,sc*.45,0.])
        # If the hand is being driven through the table, budget the retreat
        # over the motion that clears the fingertip vertically. Do not sweep
        # a table contact toward the red cube.
        dive=max(0.,pitch-106.)+max(0.,-v.hv[2])*t.start_rise
        offset[1]-=.40*dive*t.raise_guard
        offset[2]-=.36*dive*t.raise_guard
        offset[3]-=.33*dive*t.raise_guard
        if t.raise_guard and pitch>115.:
            xy=red.copy();xy[2]=t.min_hand
            target=reach(v.base,xy,pickup_yaw(v,t),t.depth,0,1,t.wrist,t)
            offset[0]+=.65*(target[0]-v.q[0])
            offset[4]+=t.arrest*(target[4]-v.q[4])
            offset+=t.retract*(target-v.q)
        if t.surface_mix and v.jaw>25. and e.hand_table:
            xy=red.copy();xy[2]=t.surface_goal
            chosen=pickup_yaw(v,t)
            target=reach(v.base,xy,chosen,t.depth,0,1,t.wrist,t)
            soft=steer(v,target,t.approach,t.surface_pitch,t.speed_damping)-v.q-sag(v.gravity)
            offset+=t.surface_mix*(soft-offset)
        if t.surface:
            f=t.surface*e.table_force/(1.+e.table_force/32.)
            offset[1]-=.65*f
            offset[2]-=.35*f
        if t.on_table and e.hand_table:
            correction=pitch-98.64
            offset[3]-=t.on_table*correction
        return Decision(swing_clear(v,t,v.q+offset+sag(v.gravity)),False,'reopen')
    chosen=pickup_yaw(v,t)
    if v.q[1]<-58 and hand[2]<65 and v.q[2]>60:
        goal=np.array([v.q[0],-37.,27.,89.,v.q[4]])
        if t.unfolding:
            pt=red.copy();pt[2]=71.
            clear=reach(v.base,pt,chosen,t.depth,0,1,t.wrist,t)
            rate=t.unfolding*min(1.,max(0.,(hand[2]-25.)/32.))
            goal[[0,4]]+=rate*(clear[[0,4]]-goal[[0,4]])
        return Decision(steer(v,goal,18.,.0,t.speed_damping),False,'approach')
    if floating and e.red_clear and t.intercept:
        # Time of flight to the physical support plane. Red is not attached.
        down=-v.rv[2]
        flight=(sqrt(down*down+2.*9810.*v.red_bottom)-down)/9810.
        aim=t.intercept*min(.20,flight)
        red=red.copy()
        red[:2]+=aim*v.rv[:2]
    if e.red_table and e.red_clear and t.slide_lead:
        red=red.copy()
        red[:2]+=t.slide_lead*v.rv[:2]
    tool=hand+v.hand[:3,:3]@[-t.depth,0,1]
    gap=tool[:2]-red[:2]
    err=norm(gap+t.vel*v.hv[:2])
    if t.angle_mix and not e.hand_table:
        use=t.angle_mix*max(0.,min(1.,(90.-hand[2])/46.))
        chosen=yaw+wrap(chosen-yaw)*(1.-use)
    angle=abs(wrap(chosen-yaw))
    p=red.copy()
    scale=min(1.,max(0.,(err-t.descend)/t.descent_band,(angle-t.pitch_off)/.65))
    p[2]=t.close_h+scale*(t.hover-t.close_h)-t.entry_bias*min(1.,max(0.,(hand[2]-50.)/50.))
    if floating and t.catch_clearance:
        p[2]=max(p[2],t.catch_clearance)
    if t.finger_shadow:
        # Keep the fixed tip above the top face while crossing it sideways.
        fingertip=v.finger[:3]@np.array([-12.,0.,-104.41,1.])
        footprint=max(abs(v.red[:2,:3].T@(fingertip[:2]-red[:2])))
        overlap=min(1.,max(0.,(19.-footprint)/10.))
        high=min(1.,max(0.,(fingertip[2]-red[2]-3.)/9.))
        p[2]+=t.finger_shadow*overlap*high*max(0.,t.top_height-p[2])
    phase='approach' if scale>.62 else 'descend'
    goal=reach(v.base,p,chosen,t.depth,0,1,t.wrist,t)
    speed=norm(v.dq[:4])
    diff=norm(goal-v.q)
    kp=t.precision+(t.power/(1.+(speed/t.velocity_scale)**2)+t.spring/(1.+(speed/t.kick)**2))/(1.+(diff/t.attack)**2)
    if t.approach_kinetic:
        kp=kp/(1+(speed/t.approach_kinetic)**2)**.42
    arm=steer(v,goal,t.approach,kp,t.speed_damping)
    if t.brake_pan:arm[0]-=t.brake_pan*v.dq[0]
    # Restore near-vertical alignment when outside the finger approach cone.
    eta=hand[2]+t.lead_z*v.hv[2]
    down=max(0.,98.64-pitch-t.fast_band)*min(1.,max(0.,(eta-t.horizon)/50.))
    target_pitch=max(98.64,sum(goal[1:4]))
    up=max(0.,pitch-target_pitch-t.fast_band*.5)
    k=t.pitch_down*down-t.pitch_up*up
    arm[1]+=.5*k
    arm[2]+=.35*k
    arm[3]+=.15*k
    return Decision(swing_clear(v,t,arm),False,phase)

class Expert:
    __slots__=()
    def act(self,v:View)->Decision:
        return decide(v)
