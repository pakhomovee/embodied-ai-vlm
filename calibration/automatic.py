"""Fit two SO-101 followers from wrist RGB in the ta_refined simulator."""

import json
import sys
from dataclasses import dataclass
from functools import partial
from itertools import combinations
from pathlib import Path
from tempfile import NamedTemporaryFile, mkdtemp

import cv2
import numpy as np
import sapien
from lerobot.model.kinematics import RobotKinematics
from scipy.optimize import least_squares

from so101.config import compose_run
from so101.simulator.environment import TabletopEnv
from so101.simulator.wrist import OPTICAL

from .manual import NAMES, URDF
from .simulate import PRACTICE_BIAS

ROOT = Path(__file__).resolve().parents[1]
PROFILES = ROOT / "calibration/profiles/sim"
INITIAL = PROFILES / "default.json"
PROFILE = PROFILES / "automatic.json"
OUTPUT = ROOT / "runs/automatic_calibration"
FIT_COUNT, CHECK_COUNT = 18, 8
PARAMETER_LIMITS = np.array([25.0] * 5 + [50.0] * 3)
SIDES = ("right", "left")
PATCH_CORNERS = np.float32([[20, 20], [60, 20], [60, 60], [20, 60]])
PATCH_X, PATCH_Y = np.meshgrid(np.arange(80), np.arange(80))
PATCH_ARMS = ((PATCH_X > 24) & (PATCH_X < 56)) | ((PATCH_Y > 24) & (PATCH_Y < 56))
PATCH_TABLE = ((PATCH_X < 16) | (PATCH_X > 64)) & ((PATCH_Y < 16) | (PATCH_Y > 64))


@dataclass
class Junction:
    center: np.ndarray
    corners: np.ndarray


def grid_junctions(layout):
    """Four inside corners at each full crossing of the existing tape."""
    width = layout.tape_width_m
    # The tape and crossbar tops differ by 0.1 mm in the simulator. Use
    # the rail top as the shared plane for the visual pose solver.
    z = layout.tape_center_z_m + layout.tape_thickness_m / 2
    square = width / 2 * np.array([[-1, 1, 0], [1, 1, 0], [1, -1, 0], [-1, -1, 0]])
    junctions = {}
    for rail, y in enumerate(layout.rail_centers[1:-1], start=1):
        center = np.array([layout.near_boundary_m + width / 2, y, z])
        junctions[f"near-rail-{rail}"] = Junction(center, center + square)
    return junctions


def detect_junction(gray, predicted):
    """Find four corners enclosing a tape cross and associate them using the prior."""
    features = cv2.goodFeaturesToTrack(gray, 22, 0.04, 12, blockSize=7)
    if features is None or len(features) < 4:
        return None
    cv2.cornerSubPix(
        gray,
        features,
        (5, 5),
        (-1, -1),
        (cv2.TERM_CRITERIA_EPS | cv2.TERM_CRITERIA_MAX_ITER, 25, 0.01),
    )
    candidates = features[:, 0][np.array(list(combinations(range(len(features)), 4)))]
    centered = candidates - candidates.mean(axis=1, keepdims=True)
    order = np.argsort(np.arctan2(centered[:, :, 1], centered[:, :, 0]), axis=1)
    quads = candidates[np.arange(len(order))[:, None], order]
    edges = np.roll(quads, -1, axis=1) - quads
    lengths = np.linalg.norm(edges, axis=2)
    next_edges = np.roll(edges, -1, axis=1)
    turns = edges[:, :, 0] * next_edges[:, :, 1] - edges[:, :, 1] * next_edges[:, :, 0]
    quads = quads[
        (lengths.min(axis=1) > 24)
        & (lengths.max(axis=1) < 2.5 * lengths.min(axis=1))
        & (turns > 0.25 * lengths * np.roll(lengths, -1, axis=1)).all(axis=1)
    ]
    if not len(quads):
        return None
    if cv2.contourArea(predicted.astype(np.float32), oriented=True) < 0:
        quads = quads[:, ::-1]
    ordered = np.concatenate([np.roll(quads, shift, axis=1) for shift in range(4)])
    # Compare shape and orientation independently of the shift of the junction
    # in frame. The prior resolves the fourfold symmetry of a local tape cross.
    shape = ordered - ordered.mean(axis=1, keepdims=True)
    expected = predicted - predicted.mean(axis=0)
    error = np.mean((shape - expected) ** 2, axis=(1, 2))
    error += 0.02 * np.mean((ordered - predicted) ** 2, axis=(1, 2))
    for pixels in ordered[np.argsort(error)]:
        warp = cv2.getPerspectiveTransform(pixels, PATCH_CORNERS)
        patch = cv2.warpPerspective(gray, warp, (80, 80), borderValue=255)
        dark, light = np.median(patch[PATCH_ARMS]), np.median(patch[PATCH_TABLE])
        if light - dark < 65:
            continue
        cutoff = (dark + light) / 2
        if (
            np.mean(patch[PATCH_ARMS] > cutoff) < 0.035
            and np.mean(patch[PATCH_TABLE] < cutoff) < 0.035
        ):
            return pixels.astype(float)
    return None


class CalibrationScene(TabletopEnv):
    def spawn(self, seed):
        return {}


@dataclass
class Sample:
    q: np.ndarray
    points: np.ndarray
    pixels: np.ndarray
    visual: np.ndarray
    truth: np.ndarray


@dataclass
class Plan:
    q: np.ndarray
    target: str
    predicted: np.ndarray
    hand_prior: np.ndarray
    jacobian: np.ndarray


class Geometry:
    def __init__(self, nominal, mount, intrinsic, size):
        self.nominal = nominal
        self.mount = mount
        self.intrinsic = intrinsic
        self.size = np.array(size)
        self.model = RobotKinematics(
            str(URDF), target_frame_name="gripper_frame_link", joint_names=NAMES
        )

    def hand(self, raw, params):
        frame = self.nominal @ self.model.forward_kinematics(raw + params[:5])
        frame[:3, 3] += params[5:] / 1000
        return frame

    def project(self, raw, params, points):
        return self.project_from(self.hand(raw, params), points)

    def project_from(self, hand, points):
        eye = hand @ self.mount
        optical = (points - eye[:3, 3]) @ eye[:3, :3]
        pixels = optical @ self.intrinsic.T
        return pixels[:, :2] / np.maximum(optical[:, 2, None], 0.01), optical[:, 2]

    def visual_hand(self, points, pixels):
        """Estimate hand position from the image and the fixed optical mount."""
        ok, rvec, tvec = cv2.solvePnP(
            points, pixels, self.intrinsic, None, flags=cv2.SOLVEPNP_IPPE
        )
        if not ok or tvec[2, 0] <= 0:
            return None
        rvec, tvec = cv2.solvePnPRefineLM(
            points, pixels, self.intrinsic, None, rvec, tvec
        )
        image, _ = cv2.projectPoints(points, rvec, tvec, self.intrinsic, None)
        rms = np.sqrt(np.mean((image[:, 0] - pixels) ** 2))
        if not np.isfinite(rms) or rms > 0.6:
            return None
        optical_from_table = np.eye(4)
        optical_from_table[:3, :3] = cv2.Rodrigues(rvec)[0]
        optical_from_table[:3, 3] = tvec[:, 0]
        return np.linalg.inv(self.mount @ optical_from_table)[:3, 3]


def fit(geometry, samples, initial):
    def residual(params):
        return np.concatenate(
            [
                (geometry.project(s.q, params, s.points)[0] - s.pixels).ravel()
                for s in samples
            ]
        )

    result = least_squares(
        residual,
        initial,
        bounds=(-PARAMETER_LIMITS, PARAMETER_LIMITS),
        loss="soft_l1",
        f_scale=1.0,
        x_scale="jac",
    )
    singular = np.linalg.svd(result.jac, compute_uv=False)
    if (
        not result.success
        or singular[-1] < 0.005 * singular[0]
        or np.any(abs(result.x) >= PARAMETER_LIMITS - 0.01)
    ):
        raise ValueError(
            f"Fit failed: {result.message}; offsets {result.x.round(2)}, singular values {singular.round(2)}"
        )
    return result.x, singular


def plans(geometry, targets, params, limits, rng):
    """Aim at each target from different elevations and lateral viewpoints."""
    options = []
    base = geometry.nominal[:3, 3] + params[5:] / 1000
    for name, target in targets.items():
        if np.linalg.norm(target.center[:2] - base[:2]) > 0.32:
            continue
        bearing = target.center[:2] - base[:2]
        bearing /= np.linalg.norm(bearing)
        lateral = np.array([-bearing[1], bearing[0]])
        for _ in range(100):
            xy = target.center[:2] - bearing * rng.uniform(0.01, 0.105)
            xy += lateral * rng.uniform(-0.085, 0.085)
            tip = np.r_[xy, rng.uniform(0.065, 0.22)]
            center = target.center[None, :]

            def aim(q, center, tip):
                raw = q - params[:5]
                hand = geometry.hand(raw, params)
                px, depth = geometry.project_from(hand, center)
                return np.r_[
                    (hand[:3, 3] - tip) * 12,
                    (px[0] - geometry.intrinsic[:2, 2]) / 280,
                    min(depth[0] - 0.13, 0) * 12,
                ]

            seeds = (
                [-10, -44, 60, 50, roll]
                for roll in (rng.uniform(-70, 0), rng.uniform(0, 70))
            )
            for seed in seeds:
                solution = least_squares(
                    aim,
                    np.clip(seed, *limits),
                    bounds=limits,
                    args=(center, tip),
                    max_nfev=40,
                    diff_step=1e-4,
                )
                q = solution.x - params[:5]
                image, depth = geometry.project(q, params, target.corners)
                hand = geometry.hand(q, params)
                if (
                    hand[2, 3] < 0.065
                    or min(depth) < 0.12
                    or np.ptp(image, axis=0).min() < 36
                    or np.any(image < 45)
                    or np.any(image > geometry.size - 45)
                ):
                    continue
                # Scale degrees and millimetres comparably and score information
                # in the actual corner measurements used by the fit.
                jac = np.column_stack(
                    [
                        (
                            (
                                geometry.project(q, params + delta, target.corners)[0]
                                - image
                            )
                            / 0.1
                        ).ravel()
                        for delta in np.eye(8) * 0.1
                    ]
                )
                options.append(Plan(q, name, image, hand[:3, 3], jac))
                break
    return options


class SimFollower:
    def __init__(self, world, station, side):
        self.world, self.side = world, side
        self.arm = getattr(world, side)
        self.camera = world.wrist if side == "right" else world.left_wrist
        self.tool = next(
            link for link in self.arm.links if link.name == "gripper_frame_link"
        )
        self.home = self.arm.get_qpos().copy()
        self.limits = np.rad2deg(
            [joint.get_limits()[0] for joint in self.arm.active_joints[:5]]
        ).T
        layout = station.layout
        base_y = layout.mount_edge_margin_m + layout.mount_width_m / 2
        nominal = np.eye(4)
        nominal[:3, 3] = [
            layout.root_forward_m,
            base_y if side == "right" else layout.working_width_m - base_y,
            layout.root_height_m,
        ]
        # Only the fixed camera-to-hand transform is read from the simulator.
        mount = np.linalg.solve(
            self.tool.entity_pose.to_transformation_matrix(),
            self.camera.get_global_pose().to_transformation_matrix(),
        )
        mount[:3, :3] = mount[:3, :3] @ OPTICAL
        intrinsic = self.camera.get_intrinsic_matrix().astype(float)
        # Convert SAPIEN viewport coordinates to OpenCV pixel centers.
        intrinsic[:2, 2] -= 0.5
        self.geometry = Geometry(
            nominal, mount, intrinsic, (self.camera.width, self.camera.height)
        )
        self.targets = grid_junctions(layout)

        # The injected station and encoder errors belong to this simulator adapter.
        self.bias = (
            PRACTICE_BIAS if side == "right" else np.array([-4.0, 3.0, -5.0, 4.0, -6.0])
        )
        root = self.arm.get_root_pose().to_transformation_matrix()
        root[:3, 3] += np.array([5, -7, 3] if side == "right" else [-6, 8, 4]) / 1000
        self.arm.set_root_pose(sapien.Pose(root))
        self.true_offsets = np.r_[self.bias, 1000 * (root[:3, 3] - nominal[:3, 3])]

    def set_raw_pose(self, raw):
        physical = raw + self.bias
        if np.any(physical < self.limits[0]) or np.any(physical > self.limits[1]):
            return False
        # Static simulator captures avoid contaminating the experiment with servo lag.
        self.arm.set_qpos(np.r_[np.deg2rad(physical), self.home[-1]])
        return True

    def capture(self, plan):
        if not self.set_raw_pose(plan.q):
            return None, None, "joint limits"
        self.world.scene.update_render()
        self.camera.take_picture()
        rgb = np.rint(
            self.camera.get_picture("Color")[..., :3].clip(0, 1) * 255
        ).astype(np.uint8)
        gray = cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY)
        pixels = detect_junction(gray, plan.predicted)
        if pixels is None:
            return None, rgb, "complete tape junction not detected"
        points = self.targets[plan.target].corners
        visual = self.geometry.visual_hand(points, pixels)
        if visual is None:
            return None, rgb, "poor visual pose"
        # The two crossings look alike locally. Reject a registration that
        # disagrees with the prior by close to half their lateral separation.
        right, left = self.targets.values()
        if (
            abs(visual[1] - plan.hand_prior[1])
            >= (left.center[1] - right.center[1]) * 0.45
        ):
            return None, rgb, "ambiguous tape junction"
        raw = np.rad2deg(self.arm.get_qpos()[:5].astype(float)) - self.bias
        truth = self.tool.entity_pose.p.astype(float)
        return Sample(raw, points, pixels, visual, truth), rgb, "accepted"

    def park(self):
        self.arm.set_qpos(self.home)


def collect(follower, options, count, label, folder, occupied, information):
    samples, attempts = [], []
    while options and len(samples) < count:
        # Keep fit and holdout commands separated in joint space.
        options = [
            p for p in options if all(np.linalg.norm(p.q - q) >= 9 for q in occupied)
        ]
        if not options:
            break
        pick = max(
            range(len(options)),
            key=lambda i: np.linalg.slogdet(
                information + options[i].jacobian.T @ options[i].jacobian
            )[1],
        )
        plan = options.pop(pick)
        sample, rgb, status = follower.capture(plan)
        index = len(attempts) + 1
        image = None
        if rgb is not None:
            image = f"{label}_{index:02d}.png"
            if not cv2.imwrite(
                str(folder / image), cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR)
            ):
                raise OSError(f"Could not write {folder / image}")
        attempt = {
            "target": plan.target,
            "command_deg": plan.q.tolist(),
            "status": status,
            "image": image,
        }
        attempts.append(attempt)
        if sample is not None:
            samples.append(sample)
            occupied.append(sample.q)
            information += plan.jacobian.T @ plan.jacobian
            attempt.update({key: value.tolist() for key, value in vars(sample).items()})
    write_json(folder / f"{label}.json", attempts)
    return samples


def summary(errors_mm):
    return {
        "rms": float(np.sqrt(np.mean(errors_mm**2))),
        "p95": float(np.percentile(errors_mm, 95)),
        "max": float(np.max(errors_mm)),
    }


def calibrate(follower, initial, rng, folder):
    geometry = follower.geometry
    limits = follower.limits + np.array([[12], [-12]])
    folder.mkdir(parents=True, exist_ok=True)
    occupied = []
    scan = partial(collect, follower, folder=folder, occupied=occupied)
    plan = partial(plans, geometry, follower.targets, limits=limits, rng=rng)
    info = np.eye(8)
    pilot = scan(plan(initial), 8, "pilot", information=info)
    start = initial
    if len(pilot) < 8:
        # Recover from a prior that steers the junction entirely outside the frame.
        start = np.zeros(8)
        pilot += scan(plan(start), 8 - len(pilot), "recovery", information=info)
    if len(pilot) < 8:
        raise ValueError(f"{follower.side}: only {len(pilot)} usable pilot views")
    estimate, _ = fit(geometry, pilot, start)
    print(
        f"{follower.side}: planned refinement from {len(pilot)} pilot views", flush=True
    )
    training = pilot + scan(
        plan(estimate), FIT_COUNT - len(pilot), "fit", information=info
    )
    if len(training) < FIT_COUNT:
        raise ValueError(f"{follower.side}: only {len(training)} usable fit views")
    fitted, singular = fit(geometry, training, estimate)

    # Re-aim with the corrected geometry, but never pass these measurements to the fit.
    holdout = scan(plan(fitted), CHECK_COUNT, "validation", information=np.eye(8))
    if len(holdout) < CHECK_COUNT:
        raise ValueError(
            f"{follower.side}: only {len(holdout)} independent validation views"
        )
    before, after = [
        np.array([geometry.hand(s.q, p)[:3, 3] for s in holdout])
        for p in (initial, fitted)
    ]
    visual = np.array([s.visual for s in holdout])
    truth = np.array([s.truth for s in holdout])

    def error(a, b):
        return summary(1000 * np.linalg.norm(a - b, axis=1))

    measured = error(after, visual)
    reprojection = np.concatenate(
        [
            (geometry.project(s.q, fitted, s.points)[0] - s.pixels).ravel()
            for s in holdout
        ]
    )
    if measured["rms"] > 5 or np.sqrt(np.mean(reprojection**2)) > 2:
        raise ValueError(
            f"{follower.side}: validation failed ({measured['rms']:.2f} mm RMS)"
        )
    report = {
        "fit_samples": len(training),
        "validation_samples": len(holdout),
        "initial_joint_deg_and_base_mm": initial.tolist(),
        "fitted_joint_deg_and_base_mm": fitted.tolist(),
        "simulated_joint_deg_and_base_mm": follower.true_offsets.tolist(),
        "fit_jacobian_singular_values": singular.tolist(),
        "validation_reprojection_rms_px": float(np.sqrt(np.mean(reprojection**2))),
        "initial_vs_wrist_mm": error(before, visual),
        "estimated_position_error_mm": measured,
        "initial_vs_simulator_mm": error(before, truth),
        "fitted_vs_simulator_mm": error(after, truth),
        "wrist_vs_simulator_mm": error(visual, truth),
        "validation_positions_mm": [
            {
                "initial": (1000 * first).tolist(),
                "fitted": (1000 * corrected).tolist(),
                "wrist": (1000 * observed).tolist(),
                "simulator": (1000 * reference).tolist(),
            }
            for first, corrected, observed, reference in zip(
                before, after, visual, truth, strict=True
            )
        ],
        "camera_intrinsic": geometry.intrinsic.tolist(),
        "hand_from_optical": geometry.mount.tolist(),
        "nominal_table_from_arm": geometry.nominal.tolist(),
        "target_corners_m": {
            name: target.corners.tolist() for name, target in follower.targets.items()
        },
    }
    print(
        f"{follower.side}: wrist-based RMS {report['initial_vs_wrist_mm']['rms']:.2f} → "
        f"{measured['rms']:.2f} mm (p95 {measured['p95']:.2f} mm); "
        f"simulator RMS {report['fitted_vs_simulator_mm']['rms']:.2f} mm",
        flush=True,
    )
    return fitted, report


def write_json(path, values):
    with NamedTemporaryFile(
        mode="w", dir=path.parent, suffix=".tmp", delete=False
    ) as stream:
        temp = Path(stream.name)
    try:
        with temp.open("w") as stream:
            json.dump(values, stream, indent=2, allow_nan=False)
            stream.write("\n")
        temp.replace(path)
    finally:
        temp.unlink(missing_ok=True)


def make_scene():
    env = CalibrationScene(
        compose_run("sort_env", ["setup=ta_refined"]), SIDES, "calibrate followers"
    )
    env.capture_images = False
    return env


def main():
    prior = json.loads(INITIAL.read_text()) if INITIAL.exists() else {}
    OUTPUT.mkdir(parents=True, exist_ok=True)
    run = Path(mkdtemp(prefix="run-", dir=OUTPUT))
    print(f"Capture directory {run}", flush=True)
    rng = np.random.default_rng(3)
    env = make_scene()
    try:
        env.reset(seed=3)
        followers = [SimFollower(env.world, env.station, side) for side in SIDES]
        profile, report = {}, {}
        for follower in followers:
            side = follower.side
            initial = np.r_[
                prior.get(side + "_arm", [0.0] * 6)[:5],
                prior.get("root_delta_world_mm", {}).get(side, [0.0] * 3),
            ]
            if initial.shape != (8,) or not np.all(abs(initial) <= PARAMETER_LIMITS):
                raise ValueError(f"Invalid initial {side} offset profile: {INITIAL}")
            result, report[side] = calibrate(follower, initial, rng, run / side)
            follower.park()
            profile[side + "_arm"] = [*result[:5].tolist(), 0.0]
            profile.setdefault("root_delta_world_mm", {})[side] = result[5:].tolist()
        write_json(run / "report.json", {"reference": "tape_grid", **report})
        write_json(PROFILE, profile)
        print(f"Offset profile {PROFILE}\nValidation report {run / 'report.json'}")
    finally:
        env.close()


if __name__ == "__main__":
    sys.exit(main())
