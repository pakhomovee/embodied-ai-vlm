"""Stationary Lift input check. Disconnect USB and camera streams before model inference."""

import argparse
import hashlib
import json
import time
from contextlib import ExitStack
from pathlib import Path

import cv2 as cv
import numpy as np

from scripts import align_iphone as phone
from scripts.calibrate_wrist import DEVICE
from scripts.estimate_wrist_mount import rectify
from scripts.follower_ranges import normalized
from scripts.measure_follower import JOINTS, ROOT, SNAPSHOT, positions, verify
from scripts.phone_reseat import ShelfTape

D = SNAPSHOT.parent
LENS = D.parent / "wrist.json"
# Keep the historical joint/camera fit intact for reproducing the earlier replays.
HOME_FIT = ROOT / "configs/mt01_home_angles.json"
HOME_FIT_DIGEST = "c6537297e4f4b9cf7c377a7f05fabb289d040536aad3bbbd00ef832d10db8d16"


def front_map(st, *, calibration=None):
    """Project course pixels to a 14.5 mm plane and then to the original iPhone feed."""
    c = st.cameras
    K = np.array([[c.fx_px, 0.0, c.cx_px], [0.0, c.fy_px, c.cy_px], [0.0, 0.0, 1.0]])
    uv = np.indices((c.height_px, c.width_px), dtype=np.float32)[::-1].transpose(1, 2, 0).copy()
    norm = cv.undistortPoints(uv.reshape(-1, 1, 2), K, np.array(c.distortion)).reshape(-1, 2)
    y0 = (
        st.layout.working_width_m
        - c.front_from_left_m
        - st.layout.mount_edge_margin_m
        - st.layout.mount_width_m / 2
    )
    xy = norm[:, ::-1] * (c.front_height_m - 0.0145) + [c.front_from_near_m, y0]
    points = np.c_[xy * 1000, np.full(len(xy), 14.5)]
    cal = phone.shelf_calibration() if calibration is None else calibration
    return phone.project(points, cal).reshape(uv.shape).astype("float32")


def capture(port_name, grid, *, coverage=None):
    from scservo_sdk import PacketHandler, PortHandler

    reg = ShelfTape()
    ref = json.loads(SNAPSHOT.read_text())["registers"]
    lens = json.loads(LENS.read_text())
    frames = []
    with ExitStack() as stack:
        port, packet = PortHandler(port_name), PacketHandler(0)
        if not port.setBaudRate(1_000_000):
            raise OSError("USB port unavailable")
        stack.callback(port.closePort)
        verify(packet, port, ref)
        top = phone.IPhone("iPhone Camera")
        stack.callback(top.close)
        wrist = phone.LocalVideo(DEVICE, 640, 480, "uyvy422")
        stack.callback(wrist.close)
        start = time.monotonic()
        last = 0
        while time.monotonic() - start < 15 and len(frames) < 5:
            a, b = top.latest, wrist.latest
            if (
                not a
                or not b
                or min(a[0], b[0]) <= last
                or abs(a[0] - b[0]) > 0.06
                or time.monotonic() - min(a[0], b[0]) > 0.16
            ):
                time.sleep(0.005)
                continue
            last = max(a[0], b[0])
            reg.update(a[1], a[0])
            if not reg.valid:
                continue
            q = positions(packet, port)
            rgb = np.stack(
                [cv.cvtColor(im, cv.COLOR_BGR2RGB) for im in (reg.warp(a[1], grid), rectify(b[1], lens))]
            )
            frames.append((rgb, q, abs(a[0] - b[0])))
            if coverage is not None:
                # Warp ones separately to distinguish missing pixels from real black tape.
                coverage.append(reg.warp(np.ones(a[1].shape[:2], np.float32), grid))
            time.sleep(0.08)
        verify(packet, port, ref)
    if len(frames) < 5 or np.max(np.ptp([r[1] for r in frames], axis=0)) > 4:
        raise ValueError("Need five registered camera pairs and a stationary arm")
    return frames


def fill_border(front, alpha, crop=None):
    """Replace the zero contribution of missing source pixels, including partial pixels."""
    if front.shape[:2] != alpha.shape or not np.isfinite(alpha).all():
        raise ValueError("Invalid source coverage")
    color = np.array([187, 179, 168], np.float32)
    result = front + (1 - alpha[..., None]) * color
    if crop is not None:
        result = result * crop[..., None] + (1 - crop[..., None]) * color
    return np.clip(np.round(result), 0, 255).astype(np.uint8)


def estimated_angle_difference(profile, ticks, fit):
    """Difference between the geometric fit and the console, in degrees."""
    coord = normalized(profile, ticks)
    estimated = (np.array(ticks[:5]) - 2047.5) * (360 / 4095)
    estimated[:4] += np.asarray(fit["joint_bias_from_2047_5_degrees"])
    return np.r_[estimated - coord[:5], 0.0]


def home_correction(profile, ticks=None, *, fit_path=HOME_FIT):
    """Map home_right console angles to MT-01 using the two photographed poses."""
    data = fit_path.read_bytes()
    if hashlib.sha256(data).hexdigest() != HOME_FIT_DIGEST:
        raise RuntimeError("Home angle fit changed")
    fit = json.loads(data)
    if fit["joint_order"] != list(JOINTS):
        raise RuntimeError("Unexpected joint order for home angle fit")
    # Both frames have the same encoder scale, so the pose cancels out.
    if ticks is None:
        ticks = [(profile[j]["range_min"] + profile[j]["range_max"]) / 2 for j in JOINTS]
    offset = estimated_angle_difference(profile, ticks, fit)
    offset[4:] = 0.0  # Wrist roll and gripper are unchanged.
    if not np.allclose(offset[:4], fit["console_to_policy_deg"], atol=0.001, rtol=0):
        raise RuntimeError("Angle fit does not match the reviewed home_right calibration")
    return offset


def main():
    from so101.config import compose_run

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--port", required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--compare-pickup", action="store_true", help="Compare joint references offline")
    parser.add_argument(
        "--compare-border", action="store_true", help="Compare missing front pixels offline"
    )
    args = parser.parse_args()
    cv.setNumThreads(2)
    st = compose_run("lift_env").setup
    coverage = [] if args.compare_border else None
    pairs = capture(args.port, front_map(st), coverage=coverage)
    print("Capture closed. Beginning offline inference.", flush=True)
    import torch

    from scripts.check_mt01_stack_inputs import color_region, load_model
    from scripts.finetune_mt01_wrist import adapted
    from scripts.mt01_home_scene import balance, cfg, course_map
    from scripts.mt01_wrist_rollout import MODEL, resized

    torch.set_num_threads(3)
    policy = adapted(load_model(MODEL), D.parent / "home-corrected.safetensors")
    profile = json.loads((D / "installed-home-right.json").read_text())
    correction = None
    if args.compare_pickup:
        correction = home_correction(profile, pairs[0][1])
    if args.compare_border:
        sim_crop = cv.remap(np.ones((480, 640), np.float32), course_map(st, cfg), None, cv.INTER_LINEAR)
    rows = []
    with torch.inference_mode():
        for index, (rgb, ticks, skew) in enumerate(pairs):
            q = normalized(profile, ticks)
            _, red = color_region(rgb[0], "red")
            _, hand = color_region(rgb[1], "red")
            if red is None or hand is None:
                raise ValueError("No visible red component in both images")
            item = {
                "ticks": ticks,
                "skew_ms": skew * 1000,
                "state": q.tolist(),
                "front_red_px": red.tolist(),
                "wrist_red_px": hand.tolist(),
            }
            variants = [("rgb", rgb, q), ("balanced", [balance(f) for f in rgb], q)]
            if correction is not None:
                variants += [
                    ("fixed_rgb", rgb, q + correction),
                    ("fixed_balanced", variants[1][1], q + correction),
                ]
            if coverage is not None:
                alpha = coverage[index]
                item["missing_fraction"] = float(1 - alpha.mean())
                for label, crop in [("neutral", None), ("sim_crop", sim_crop)]:
                    front = fill_border(rgb[0], alpha, crop)
                    images = [front, rgb[1]]
                    variants.append((label, images, q))
                    if correction is not None:
                        variants.append(("fixed_" + label, images, q + correction))
            for name, images, state in variants:
                states = (
                    torch.tensor([*state, 0.0], dtype=torch.float32).reshape(1, 1, 1, 7).repeat(1, 4, 1, 1)
                )
                im = torch.from_numpy(np.stack([resized(frame) for frame in images]))
                pred, xy, _ = policy(im[None, None].repeat(1, 4, 1, 1, 1, 1), states, torch.tensor([0]))
                if (
                    not torch.isfinite(pred).all()
                    or tuple(pred.shape) != (1, 30, 1, 6)
                    or not torch.isfinite(xy).all()
                ):
                    raise ValueError("Invalid prediction")
                found = xy[0, 0, 0].numpy() * [640, 480]
                # Subtract in the same angle convention so the constant offsets cancel.
                differences = pred[0, :5, 0, :5].numpy() - state[:5]
                item[name] = {
                    "front_red_model_px": found.tolist(),
                    "distance_px": float(np.linalg.norm(found - red)),
                    "first_step_max_abs_joint_delta_deg": float(np.max(np.abs(differences[0]))),
                    "first_five_peak_abs_joint_delta_deg": float(np.max(np.abs(differences))),
                    "first_five_close_votes": int((pred[0, :5, 0, 5] > 0).sum()),
                }
            rows.append(item)
    q = np.median([r["state"] for r in rows], axis=0)
    # Reference console Lift pose and check tolerances, arm degrees and gripper percent.
    diff = q - [8.16, -89.46, 88.48, 71.62, 7.98, 22.41]
    report = {
        "description": "Stationary Lift, padded initial history. Serial port closed before inference.",
        "sent_commands": 0,
        "home_delta": diff.tolist(),
        "outside_console_home_tolerance": [
            JOINTS[i] for i in np.flatnonzero(abs(diff) > [20, 18, 12, 12, 15, 8])
        ],
        "samples": rows,
    }
    if correction is not None:
        report["offline_coordinate_difference"] = correction.tolist()
    serialized = json.dumps(report, indent=2, allow_nan=False)
    with args.out.open("x") as out:
        out.write(serialized + "\n")
    print(rows[0], report["outside_console_home_tolerance"])
    for mode, _, _ in variants:
        print(mode, "red error pixels", np.round([r[mode]["distance_px"] for r in rows], 2))


if __name__ == "__main__":
    main()
