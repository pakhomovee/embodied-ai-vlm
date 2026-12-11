"""Compare the first frozen Lift capture with native course frames."""
import argparse
import json
from pathlib import Path

import cv2
import numpy as np

from so101.config import compose_run
from so101.simulator.setup import station_from


def recorded_frame(role, index):
    directory = Path(__file__).resolve().parents[1] / "guidance/track1_robot_console/data/eai/lift/videos"
    path, = (directory / f"observation.images.{role}").rglob("*.mp4")
    capture = cv2.VideoCapture(str(path))
    try:
        capture.set(cv2.CAP_PROP_POS_FRAMES, index)
        ok, image = capture.read()
        if not ok:
            raise OSError(f"Could not read frame {index} in {path}")
        return image
    finally:
        capture.release()


def tile(image, label):
    resized = cv2.resize(image, (320, 240), interpolation=cv2.INTER_AREA)
    panel = cv2.copyMakeBorder(resized, 30, 0, 0, 0, cv2.BORDER_CONSTANT, value=(32, 32, 32))
    cv2.putText(panel, label, (7, 21), cv2.FONT_HERSHEY_SIMPLEX, .49,
                (250, 250, 250), 1, cv2.LINE_AA)
    return panel


def tape_projection(station, camera_to_world):
    layout, c = station.layout, station.cameras
    near = layout.near_boundary_m + layout.tape_width_m / 2
    far = near + layout.clear_depth_m + layout.tape_width_m
    points = np.float64([[x, y, 0] for x in (near, far) for y in layout.rail_centers[:3]])
    cv_from_sapien = np.array([[0, -1, 0], [0, 0, -1], [1, 0, 0.]])
    extrinsic = cv_from_sapien @ np.linalg.inv(camera_to_world)[:3]
    intrinsics = np.array([[c.fx_px, 0, c.cx_px], [0, c.fy_px, c.cy_px], [0., 0., 1.]])
    projected, _ = cv2.projectPoints(points, cv2.Rodrigues(extrinsic[:, :3])[0],
                                     extrinsic[:, 3], intrinsics, np.array(c.distortion))
    return projected.reshape(-1, 2)


def compare(directory):
    from omegaconf import OmegaConf
    from sapien import Pose

    state = json.loads((directory / "state.json").read_text())
    run = OmegaConf.load(directory / "config.yaml")
    station = station_from(run.setup)
    nominal = station_from(compose_run("render_lift").setup)
    c = nominal.cameras
    original = Pose([c.front_from_near_m, nominal.layout.working_width_m - c.front_from_left_m,
                     c.front_height_m], c.front_orientation_wxyz)
    observed = np.float64([[44, 125], [232, 91], [468, 88], [43, 328], [236, 342], [478, 339]])
    overlay = recorded_frame("front", 0)
    metrics = {}
    for label, projection, color in [
        ("nominal", tape_projection(nominal, original.to_transformation_matrix()), (0, 0, 255)),
        ("fitted", tape_projection(station, state["camera_to_world"]["front"]), (255, 250, 0)),
    ]:
        errors = np.linalg.norm(observed - projection, axis=1)
        metrics[label] = {key: float(np.sqrt(np.mean(errors[ids] ** 2))) for key, ids in
                          [("fit_rms_px", [1, 2, 4, 5]), ("held_out_rms_px", [0, 3])]}
        for point in projection:
            cv2.circle(overlay, tuple(np.rint(point).astype(int)), 6, color, 2)
    for point in observed:
        cv2.drawMarker(overlay, tuple(point.astype(int)), (45, 235, 40), cv2.MARKER_CROSS, 12, 2)

    comparison, lighting = [], []
    for role in ("front", "wrist"):
        def rendered(rig):
            filtered = rig != "raster" and run.renderer.get("denoise_strength", 0) > 0
            suffix = "-denoised" if filtered else ""
            path = directory / f"{rig}-{role}{suffix}.png"
            image = cv2.imread(str(path))
            if image is None:
                raise FileNotFoundError(path)
            return tile(image, f"{rig} / seed {run.seed} / {role}")
        comparison.append(np.hstack([tile(recorded_frame(role, i), f"Real / frame {i} / {role}")
                                     for i in (0, 90)] + [rendered("raster"), rendered("overhead")]))
        lighting.append(np.hstack([rendered(rig) for rig in run.renderer.rigs]))
    for name, image in [("registration.png", overlay), ("reference.jpg", np.vstack(comparison)),
                        ("lighting.jpg", np.vstack(lighting))]:
        if not cv2.imwrite(str(directory / name), image):
            raise OSError(name)
    (directory / "landmarks.json").write_text(json.dumps(
        {"manual_frame0_xy": observed.tolist(), "metrics": metrics}, indent=2) + "\n")
    print(metrics)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path)
    compare(parser.parse_args().directory)
