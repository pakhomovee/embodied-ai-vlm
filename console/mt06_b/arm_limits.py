"""Strict, immutable settings shared by the home tools and portable calibration."""

import math
import tomllib
from pathlib import Path
from typing import NamedTuple, get_args

PATH = Path(__file__).with_suffix(".toml")
Pair = tuple[float, float]
Axes = tuple[float, float, float, float, float, float]


class Drive(NamedTuple):
    velocity_raw: int
    bench_velocity_raw: int
    torque_raw: int
    voltage_dv: Pair
    temperature_c: Pair
    gripper_recheck_dv: int

    def healthy(self, voltage_dv, temperature_c):
        return (
            self.voltage_dv[0] <= voltage_dv <= self.voltage_dv[1]
            and self.temperature_c[0] < temperature_c < self.temperature_c[1]
        )


class Scan(NamedTuple):
    speed_deg_s: float
    max_step_deg: float
    rate_hz: int
    max_gap_s: float
    timeout_s: float
    stage_timeout_s: float
    diagnostic_s: float
    probe_deg: float
    lag_native: float
    advance_native: float
    abort_native: float
    stall_s: float
    settle_native: float
    still_native: float
    settle_s: float
    capture_delay_s: float
    wrist_age_s: float
    health_period_s: float


class Start(NamedTuple):
    target: Axes
    tolerance: Axes
    saved_native: float
    preflight_native: float
    readiness_native: float
    readiness_s: float
    readback_native: float
    hold_native: float
    engage_s: float
    drift_native: float
    poll_s: float
    rest_native: float
    rest_frame_delay_s: float


class Workspace(NamedTuple):
    lower: Axes
    upper: Axes
    tip_x_mm: Pair
    tip_y_mm: Pair
    tip_z_mm: Pair
    jaw_mm: float
    path_mm: float
    sample_deg: float


class Folded(NamedTuple):
    tolerance: Axes
    stage_timeout_s: float
    rest_mm: float
    moving_mm: float
    drop_mm: float
    lift_margin_ticks: int
    elbow_margin_ticks: int
    passive_native: float
    lift_drift_deg: float
    elbow_undershoot_deg: float
    elbow_reverse_deg: float
    bridge_deg: float


class Position(NamedTuple):
    center: Axes
    tolerance: Axes
    max_age_s: float
    stable_s: float
    stable_ticks: int
    camera_skew_s: float
    encoder_skew_s: float
    verified_s: float
    save_drift_native: float
    repeat_native: float
    repeat_mm: float
    repeat_deg: float
    review_deg: float
    preview_age_s: float
    refresh_s: float


class Wrist(NamedTuple):
    rms_px: float
    translation_mm: float
    angle_deg: float
    residual_change_mm: float
    contrast: int
    border_px: int
    clear_height_px: int
    min_corners: int
    match_contrast: int
    spread_ratio: float
    match_cells: float
    match_shift_px: float


class Front(NamedTuple):
    bar_mm: Pair
    square_mm: float
    center_mm: float
    yaw_cos: float
    p95_mm: float
    max_mm: float
    home_height_mm: Pair
    ta_height_mm: Pair
    prior_mm: float
    prior_rad: float
    span_mm: float
    opening_mm: Pair
    preview_change: float
    arrow_px: float
    shift_px: float
    patch_error: float
    return_px: float
    min_matches: int
    span_cells: int
    stale_s: float


class Fit(NamedTuple):
    min_views: int
    span_deg: tuple[float, float, float, float]
    separation_deg: float
    downward: float
    robust_mm: float
    iterations: int
    condition: float
    offset_deg: float
    convergence_deg: float
    snapshot_s: float
    frame_delay_s: float
    preview_timeout_s: float


class TaScan(NamedTuple):
    min_views: int
    front_contrast: int
    front_corners: int
    front_shift_px: float
    scale_error: float
    registration_mm: float
    registration_rad: float
    start_tolerance: Axes
    tracking: Axes
    clearance_mm: float
    gap_s: float
    timeout_s: float
    step_deg: float
    speed_deg_s: float
    settle_timeout_s: float
    still_deg: float
    settle_s: float
    capture_deg: float


class Lift(NamedTuple):
    stop_margin_ticks: int
    horizon_s: float
    rate_hz: int
    stride: int
    lead_ticks: int
    lag_ticks: int
    stall_ticks: int
    progress_ticks: int
    stall_s: float
    startup_ticks: int
    elbow_progress_ticks: int
    balance_ticks: int
    proposal_deg: float
    camera_age_s: float
    camera_skew_s: float
    decision_age_s: float
    chunk_age_s: float
    heartbeat_s: float
    write_s: float
    command_s: float
    hold_s: float
    confirm_s: float


class Bench(NamedTuple):
    start_ticks: int
    short_trial_s: float
    short_update_s: float
    pair_age_s: float
    progress_ticks: int
    stable_ticks: int
    margin_ticks: int
    drift_ticks: int
    passive_ticks: int
    hold_ticks: int
    step_ticks: int
    lag_ticks: int
    arrival_ticks: int
    wait_ticks: int
    goal_s: float
    enable_s: float
    initial_s: float
    step_s: float
    write_s: float
    shoulder_s: float
    pulse_s: float
    gap_s: float
    hold_timeout_s: float
    hold_verify_s: float
    pause_age_s: float
    dip_dv: int
    dip_s: float
    elbow_verify_s: float
    elbow_timeout_s: float
    elbow_rise_mm: float
    trial_s: float
    trial_stall_s: float
    wrist_timeout_s: float
    wrist_reverse_ticks: int
    wrist_lag_ticks: int
    shoulder_drop_mm: float


class Console(NamedTuple):
    camera_age_s: float
    camera_start_s: float
    task_s: int
    rate_hz: int
    home_tolerance: Axes
    reset_tolerance: Axes
    reset_step: Axes
    reset_progress: float
    reset_stall_reads: int
    reset_jaw_pct: float


class ArmLimits(NamedTuple):
    version: int
    drive: Drive
    scan: Scan
    start: Start
    workspace: Workspace
    folded: Folded
    position: Position
    wrist: Wrist
    front: Front
    fit: Fit
    ta_scan: TaScan
    lift: Lift
    bench: Bench
    console: Console


def _parse(name, kind, value):
    if hasattr(kind, "_fields"):
        if not isinstance(value, dict):
            raise ValueError(f"{name} must be a table")
        diff = set(value) ^ set(kind._fields)
        if diff:
            raise ValueError(f"{name} missing or unexpected fields: {sorted(diff)}")
        return kind(
            **{
                key: _parse(f"{name}.{key}", t, value[key])
                for key, t in kind.__annotations__.items()
            }
        )
    if kind in (float, int):
        if (
            type(value) not in (int, float)
            or not math.isfinite(value)
            or value <= 0
            or (kind is int and type(value) is not int)
        ):
            raise ValueError(f"{name} must be a positive finite {kind.__name__}")
        return kind(value)
    if (
        not isinstance(value, list)
        or len(value) != len(get_args(kind))
        or not all(type(v) in (int, float) and math.isfinite(v) for v in value)
    ):
        raise ValueError(f"{name} needs {len(get_args(kind))} finite numbers")
    if len(value) == 2 and value[0] >= value[1]:
        raise ValueError(f"{name} requires lower < upper")
    if (
        len(value) > 2
        and name.split(".")[-1] not in ("lower", "upper", "target", "center")
        and min(value) <= 0
    ):
        raise ValueError(f"{name} must have positive components")
    return tuple(value)


def load(path=PATH):
    """Validate before opening devices. No silent defaults or live reload."""
    try:
        values = _parse(
            "limits", ArmLimits, tomllib.loads(Path(path).read_text(encoding="utf-8"))
        )
        d, s, w, p, f = (
            values.drive,
            values.scan,
            values.workspace,
            values.position,
            values.front,
        )

        def check(ok, message):
            if not ok:
                raise ValueError(message)

        check(values.version == 1, "Unsupported arm limits version")
        check(
            max(d.velocity_raw, d.bench_velocity_raw) <= 32767 and d.torque_raw <= 1000,
            "Invalid drive register range",
        )
        check(
            0 < d.voltage_dv[0]
            and d.voltage_dv[1] <= 255
            and 0 <= d.temperature_c[0]
            and d.temperature_c[1] <= 255,
            "Invalid health thresholds",
        )
        check(s.diagnostic_s <= 5, "The five-second diagnostic cannot exceed 5 s")
        check(
            s.advance_native <= s.abort_native
            and s.lag_native <= s.abort_native
            and s.settle_native <= s.abort_native,
            "Tracking thresholds exceed abort_native",
        )
        check(
            s.capture_delay_s <= s.settle_s < s.stage_timeout_s <= s.timeout_s,
            "Inconsistent scan capture or timeout settings",
        )
        check(
            1 / s.rate_hz <= s.max_gap_s and values.start.poll_s < s.max_gap_s,
            "Polling interval exceeds scan timing window",
        )
        check(w.jaw_mm <= w.path_mm, "Path clearance must cover jaw clearance")
        for center, tol in [
            (p.center, p.tolerance),
            (values.start.target, values.start.tolerance),
        ]:
            check(
                all(
                    low <= mid - radius <= mid + radius <= high
                    for low, mid, radius, high in zip(
                        w.lower, center, tol, w.upper, strict=True
                    )
                ),
                "Position or start outside workspace",
            )
        check(
            0 <= w.lower[-1] < w.upper[-1] <= 100
            and values.console.reset_jaw_pct <= 100,
            "Jaw percentage outside 0 to 100",
        )
        check(
            p.center[2] - p.tolerance[2] - s.probe_deg >= w.lower[2],
            "Position elbow probe outside workspace",
        )
        check(
            f.min_matches <= 54
            and f.span_cells <= 5
            and f.yaw_cos <= 1
            and values.wrist.min_corners <= 54,
            "Impossible board limits",
        )
        check(
            values.wrist.clear_height_px <= 480
            and values.wrist.spread_ratio <= 1
            and values.wrist.border_px < 240,
            "Invalid wrist visibility parameters",
        )
        check(
            2 <= values.fit.min_views <= 12
            and values.fit.frame_delay_s <= values.fit.snapshot_s,
            "Invalid fit coverage or snapshot delay",
        )
        check(
            2 <= values.ta_scan.min_views <= 9
            and values.ta_scan.front_corners <= 54
            and values.ta_scan.front_contrast < 255
            and values.ta_scan.scale_error < 1,
            "Invalid TA coverage or contrast",
        )
        check(
            values.ta_scan.settle_s
            < values.ta_scan.settle_timeout_s
            <= values.ta_scan.timeout_s,
            "Invalid TA settling interval",
        )
        check(
            values.lift.stall_ticks < values.lift.lead_ticks <= values.lift.lag_ticks,
            "Invalid Lift tracking intervals",
        )
        check(
            values.bench.elbow_verify_s < values.bench.elbow_timeout_s,
            "Bench elbow verification must precede timeout",
        )
        return values
    except (ValueError, OSError, OverflowError) as exc:
        raise ValueError(f"Invalid arm limits in {path}: {exc}") from exc


def warnings_for(limits):
    s = limits.scan
    if s.lag_native >= s.abort_native:
        yield "Immediate tracking stop takes precedence over the stall timer."
    if s.settle_native >= s.probe_deg:
        yield "Settling tolerance can accept an elbow probe with zero travel."
    if s.speed_deg_s > limits.drive.velocity_raw * 360 / 4096:
        yield "Requested scan rate exceeds nominal servo speed."


LIMITS = load()


def snapshot(folder):
    """Record the values actually loaded, even if the TOML changed mid-session."""
    import json

    data = {
        name: group if name == "version" else group._asdict()
        for name, group in LIMITS._asdict().items()
    }
    (folder / "arm_limits.json").write_text(
        json.dumps(data, indent=2, allow_nan=False) + "\n"
    )


if __name__ == "__main__":
    print(f"Validated {PATH}")
    for warning in warnings_for(LIMITS):
        print(f"Warning: {warning}")
