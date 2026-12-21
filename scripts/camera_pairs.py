"""Synchronize TA camera streams with joint replays, entirely offline."""

import json
import subprocess
from contextlib import ExitStack, contextmanager

import cv2 as cv
import numpy as np
from PIL import Image, ImageDraw, ImageFont

from scripts import audit_sim_vs_real as audit
from scripts import compare_ta_front as front
from scripts.ta_sim_physics import ENVS
from so101.actuator.ta import demo_degrees
from so101.config import compose_run

ROOT = front.ROOT
OUT = ROOT / "runs/console-v2/camera-pairs"
FITS = json.loads((ROOT / "experiments/records/ta-front-comparison.json").read_text())[
    "groups"
]
TRIALS = [("lift", 0), ("stack", 13), ("sort", 43), ("sort", 68)]


def path_radians(env, angles):
    positions = []
    for d, values in zip(
        env.drives.values(),
        angles.reshape(len(angles), -1, 6).transpose(1, 0, 2),
        strict=True,
    ):
        pos = np.tile(d.arm.qpos, (len(values), 1))
        pos[:, d.indices[:5]] = np.deg2rad(values[:, :5])
        pos[:, d.indices[5]] = (
            d.gripper_min
            + (d.gripper_max - d.gripper_min)
            * np.clip(values[:, 5], *d.limits[-1])
            / 100
        )
        positions.append(pos)
    return np.stack(positions, axis=1)


def advance(env, q0, q1, count, jaws=None):
    # Use measured positions and finite differences as drive references. The
    # finite force drives, gravity and contacts decide the actual simulated state.
    if not count:
        for drive, state in zip(env.drives.values(), q1, strict=True):
            drive.arm.set_qpos(state)
            drive.arm.set_qvel(np.zeros_like(state))
        return
    for j in range(count):
        for i, (d, start, end) in enumerate(
            zip(env.drives.values(), q0, q1, strict=True)
        ):
            current = start + (end - start) * (j / count)
            velocity = (end - start) * (env.station.scene.physics_hz / count)
            if jaws is not None:
                # The demos include jaw requests separately from measured travel.
                current[d.indices[-1]] = (
                    d.gripper_min
                    + (d.gripper_max - d.gripper_min)
                    * np.clip(jaws[i], *d.limits[-1])
                    / 100
                )
                velocity[d.indices[-1]] = 0
            for joint, x, v in zip(
                d.arm.get_active_joints(), current, velocity, strict=True
            ):
                joint.set_drive_target(x)
                joint.set_drive_velocity_target(v)
        env.world.scene.step()


def ta_episode(task, i):
    data, ep = audit.rows("real", task)
    b, e = ep["dataset_from_index"][i], ep["dataset_to_index"][i]
    env = ENVS[task](compose_run(task + "_env", ["setup=ta"]))
    env.capture_images = False
    env.reset(seed=9000000)
    pts = np.array(FITS[front.group(task, i)]["effective_cv_to_world_m"])
    angles = demo_degrees(data["q"][b:e], env.station.arm)
    q = path_radians(env, angles)
    _, frame = next(front.frames(task, ep, i))
    front.placement(env, frame, pts)
    for block in env.cubes.values():
        block.body.linear_velocity = np.zeros(3)
        block.body.angular_velocity = np.zeros(3)
    return env, q, pts, ep, data["a"][b:e, 5::6]


def font(size, bold=False):
    for path in [
        "/System/Library/Fonts/Supplemental/Arial" + (" Bold" if bold else "") + ".ttf",
        "DejaVuSans" + ("-Bold" if bold else "") + ".ttf",
    ]:
        try:
            return ImageFont.truetype(path, size)
        except OSError:
            pass
    raise FileNotFoundError("Install Arial or DejaVu Sans for video captions")


class Sheet:
    """Frame the native images without writing annotations over any camera pixels."""

    def __init__(self, title, cells, footer, n):
        self.n = n
        self.cols = len(cells[0])
        self.width = 16 + self.cols * 656
        self.height = 64 + len(cells) * 524 + 66
        bg = Image.new("RGB", (self.width, self.height), "#11242c")
        canvas = ImageDraw.Draw(bg)
        canvas.text((18, 17), title, font=font(29, True), fill="#f7faf6")
        canvas.line((16, 61, self.width - 16, 61), fill="#40545b", width=1)
        for row, labels in enumerate(cells):
            for col, (text, tint) in enumerate(labels):
                x, y = 16 + col * 656, 64 + row * 524
                canvas.rounded_rectangle(
                    (x, y + 16, x + 9, y + 25), radius=4, fill=tint
                )
                canvas.text((x + 19, y + 8), text, font=font(21, True), fill=tint)
                if canvas.textlength(text, font=font(21, True)) > 613:
                    raise ValueError(text)
        canvas.text((17, self.height - 49), footer, font=font(20), fill="#d5e0e3")
        if canvas.textlength(footer, font=font(20)) > self.width - 40:
            raise ValueError(footer)
        self.bg = np.array(bg)[:, :, ::-1].copy()

    def frame(self, images, t, stamp=None):
        out = self.bg.copy()
        for row, cells in enumerate(images):
            for col, img in enumerate(cells):
                y = 108 + 524 * row
                x = 16 + 656 * col
                assert img.shape == (480, 640, 3) and img.dtype == np.uint8
                out[y : y + 480, x : x + 640] = img
        stamp = stamp or f"{t / 30:05.2f} s    /    FRAME {t:03d}"
        width = cv.getTextSize(stamp, cv.FONT_HERSHEY_DUPLEX, 0.69, 1)[0][0]
        cv.putText(
            out,
            stamp,
            (self.width - 18 - width, 40),
            cv.FONT_HERSHEY_DUPLEX,
            0.69,
            (212, 230, 221),
            1,
            cv.LINE_AA,
        )
        length = self.width - 32
        cv.line(
            out,
            (16, self.height - 12),
            (16 + length, self.height - 12),
            (72, 80, 74),
            4,
        )
        cv.line(
            out,
            (16, self.height - 12),
            (16 + round(length * (t + 1) / self.n), self.height - 12),
            (198, 220, 116),
            4,
        )
        return out


@contextmanager
def encode(name, sheet):
    path = OUT / (name + ".mp4")
    cmd = [
        "ffmpeg",
        "-v",
        "error",
        "-nostdin",
        "-y",
        "-f",
        "rawvideo",
        "-pix_fmt",
        "bgr24",
        "-s",
        f"{sheet.width}x{sheet.height}",
        "-r",
        "30",
        "-i",
        "pipe:0",
        "-an",
        "-c:v",
        "libx264",
        "-preset",
        "veryfast",
        "-threads",
        "4",
        "-crf",
        "17",
        "-pix_fmt",
        "yuv420p",
        "-movflags",
        "+faststart",
        str(path),
    ]
    with subprocess.Popen(cmd, stdin=subprocess.PIPE) as proc:
        try:
            yield lambda frame: proc.stdin.write(memoryview(frame))
        finally:
            proc.stdin.close()
        if proc.wait() != 0:
            raise RuntimeError(f"Encoding failed for {path}")


def real_clip(task, i, role, ep):
    base = ep["dataset_from_index"][i]
    file, k = next(
        (f, s)
        for f, batch in audit.filenames("real", task, role, ep).items()
        for s, _, b in batch
        if b == base
    )
    if task == "lift" and i == 0:
        file = (
            front.PACKAGE.parents[2]
            / ("observation.images." + role)
            / front.PACKAGE.parent.name
            / front.PACKAGE.name
        )
        k = 0
    cap = front.capture(file)
    try:
        cap.set(1, k)
        for t in range(ep["length"][i]):
            ok, im = cap.read()
            if not ok or cap.get(1) != k + t + 1:
                raise OSError((file, t))
            yield im
    finally:
        cap.release()


REAL = "#95e5c4"
SIM = "#ffca83"
TRIAL = "#9ec9ff"


def template(task, i, n, aligned):
    right = "Pose match" if aligned else "Drive replay"
    shade = TRIAL if aligned else SIM
    if task == "sort":
        labels = [
            [
                (f"{name}   /   {view}", color)
                for view in ("Top", "Left wrist", "Right wrist")
            ]
            for name, color in [("TA recording", REAL), (right, shade)]
        ]
    else:
        labels = [
            [(f"TA recording   /   {view}", REAL), (f"{right}   /   {view}", shade)]
            for view in ("Top", "Right wrist")
        ]
    footer = (
        "Recorded joint poses and trial top fit. Virtual cubes start at estimated locations and are hidden at the first close for each cube."
        if aligned
        else "Current TA simulator. Recorded arm motion and jaw requests drive the simulation. Initial cube positions are estimated."
    )
    label = (
        "TA package" if (task, i) == ("lift", 0) else f"TA archive    /    Episode {i}"
    )
    return Sheet(f"{task.title()}    /    {label}", labels, footer, n)


def grid(task, real, sim):
    return [real, sim] if task == "sort" else list(zip(real, sim, strict=True))


# Hide virtual objects once the corresponding jaws reach a possible grasp.
# No carrying trajectory or scripted pickup is inserted into the pose comparison.
HIDE = {
    ("lift", 0): {"red": 133},
    ("stack", 13): {"red": 81},
    ("sort", 43): {"red": 74, "green": 175},
    ("sort", 68): {"red": 108, "green": 242},
}


def paired(task, i):
    import sapien

    env, q, fit, ep, requests = ta_episode(task, i)
    match = ENVS[task](compose_run(task + "_env", ["setup=ta"]))
    match.capture_images = False
    n = len(q)
    roles = audit.roles(task)
    mode = template(task, i, n, False)
    exact = template(task, i, n, True)
    name = f"{task}-{i}"
    errors, positions = [], []
    try:
        match.reset(seed=9000000)
        for key, b in env.cubes.items():
            match.cubes[key].body.entity.pose = b.body.entity.pose
        tr = np.eye(4)
        tr[:3, :3] = fit[:, :3] @ front.OPTICAL.T
        tr[:3, 3] = fit[:, 3]
        match.world.front.entity.pose = sapien.Pose(tr)
        with ExitStack() as stack:
            actual = [real_clip(task, i, r, ep) for r in roles]
            for clip in actual:
                stack.callback(clip.close)
            drive = stack.enter_context(encode(name + "-drives", mode))
            pose = stack.enter_context(encode(name + "-pose", exact))
            for t, state in enumerate(q):
                frames = [next(clip) for clip in actual]
                advance(
                    env,
                    q[max(t - 1, 0)],
                    state,
                    env.substeps if t else 0,
                    requests[max(t - 1, 0)],
                )
                advance(match, state, state, 0)
                for key, cut in HIDE[task, i].items():
                    if t == cut:
                        match.cubes[key].body.entity.pose = sapien.Pose([2, 2, -1])
                for scene, sheet, write in [(env, mode, drive), (match, exact, pose)]:
                    result = scene.world.images(dual_arm=task == "sort")
                    sim = [result[role][:, :, ::-1] for role in roles]
                    write(sheet.frame(grid(task, frames, sim), t))
                positions.append(
                    [
                        np.r_[c.pose.p, c.bounds()[0][2]] * 1000
                        for c in env.cubes.values()
                    ]
                )
                values = []
                for d, ref in zip(env.drives.values(), state, strict=True):
                    delta = d.arm.qpos[d.indices] - ref[d.indices]
                    values.append(
                        np.r_[
                            np.rad2deg(delta[:5]),
                            100 * delta[-1] / (d.gripper_max - d.gripper_min),
                        ]
                    )
                errors.append(values)
        cubes = np.array(positions)
        assert np.isfinite(cubes).all() and np.isfinite(errors).all()
        summary = {
            "frames": n,
            "roles": roles,
            "arm_order": list(env.drives),
            "object_order": list(env.cubes),
            "pose_hidden_after": HIDE[task, i],
            "rms_drives_deg_then_pp": audit.rounded(
                np.sqrt(np.mean(np.square(errors), axis=0))
            ),
            "initial_center_mm": audit.rounded(cubes[0, :, :3]),
            "final_center_mm": audit.rounded(cubes[-1, :, :3]),
            "max_bottom_mm": audit.rounded(cubes[:, :, 3].max(axis=0)),
        }
        (OUT / (name + ".json")).write_text(json.dumps(summary, indent=2) + "\n")
        print(name, summary, flush=True)
    finally:
        match.close()
        env.close()


def render_ta():
    OUT.mkdir(exist_ok=True, parents=True)
    for task, i in TRIALS:
        paired(task, i)


def optical_camera(scene, name, pose, k, size, link=None):
    """SAPIEN camera from an OpenCV-to-parent pose in metres."""
    import sapien

    tr = np.eye(4)
    tr[:3, :3] = pose[:3, :3] @ front.OPTICAL.T
    tr[:3, 3] = pose[:3, 3]
    local = sapien.Pose(tr)
    w, h = size
    fovy = 2 * np.arctan(h / (2 * k[1, 1]))
    if link is not None:
        camera = scene.add_mounted_camera(name, link, local, w, h, fovy, 0.01, 100)
    else:
        camera = scene.add_camera(name, w, h, fovy, 0.01, 100)
        camera.entity.pose = local
    camera.set_perspective_parameters(
        0.01, 100, k[0, 0], k[1, 1], k[0, 2] + 0.5, k[1, 2] + 0.5, 0.0
    )
    return camera


def take(cam):
    cam.take_picture()
    return (
        (cam.get_picture("Color")[:, :, :3].clip(0, 1) * 255)
        .astype(np.uint8)[:, :, ::-1]
        .copy()
    )


def wrist_models(scene, arm):
    from scripts.check_home_lift import LENS
    from scripts.mt01_wrist_projection import FIT, wrist_grid
    from scripts.mt06_wrist import training_view
    from scripts.verify_ta_sim import optical

    lens = json.loads(LENS.read_text())
    fit = json.loads(FIT.read_text())
    home = np.array(fit["gripper_from_opencv_camera_mm"])
    k = np.array(lens["K"])
    tr = home.copy()
    tr[:3, 3] /= 1000
    link = next(a.entity for a in arm.links if a.name == "gripper_link")
    cam = optical_camera(scene, "Home USB model", tr, k, (640, 480), link)
    aimed = training_view(lens)
    grid = wrist_grid(
        lens, {**fit, "projection_plane_z_mm": -fit["home_plane_mm"]}, target_view=aimed
    )
    models = {
        "home": home,
        "training": aimed[0],
        "TA_right": optical(front.SETUP.arm, "right"),
        "TA_left": optical(front.SETUP.arm, "left"),
    }
    geometry = {}
    for label, model in models.items():
        intrinsics = k if label == "home" else aimed[1]
        z = np.array([[x, 0.0, -105.0] for x in (-7.9, 22.1)])
        xyz = (z - model[:3, 3]) @ model[:3, :3]
        uv = xyz[:, :2] * np.diag(intrinsics)[:2] / xyz[:, 2:] + intrinsics[:2, 2]
        geometry[label] = {
            "center_mm": audit.rounded(model[:3, 3]),
            "vertical_fov_deg": round(
                float(np.degrees(2 * np.arctan(240 / intrinsics[1, 1]))), 2
            ),
            "axis_to_home_deg": round(
                float(
                    np.degrees(np.arccos(np.clip(home[:3, 2] @ model[:3, 2], -1, 1)))
                ),
                3,
            ),
            "center_separation_from_home_mm": round(
                float(np.linalg.norm(home[:3, 3] - model[:3, 3])), 2
            ),
            "span_30mm_at_tip_plane_px": round(float(np.linalg.norm(uv[1] - uv[0])), 1),
        }
    return cam, grid, geometry


def area(image):
    small = cv.resize(image, (192, 144), interpolation=cv.INTER_AREA)
    b, g, r = cv.split(small.astype(np.int16))
    mask = (r > 65) & (r - np.maximum(g, b) > np.maximum(35, r * 0.34))
    n, _, stats, centers = cv.connectedComponentsWithStats(mask.astype(np.uint8))
    if n == 1:
        return None
    i = 1 + np.argmax(stats[1:, cv.CC_STAT_AREA])
    return {
        "xy": audit.rounded((centers[i] + 0.5) / [192, 144]),
        "pixels": int(stats[i, cv.CC_STAT_AREA]),
    }


def swap_wrist():
    """Swap only the wrist view while keeping the same TA scene and joint poses."""
    import sapien

    from scripts.mt01_wrist_projection import remap_wrist

    task, i = "lift", 0
    env, q, _, ep, _ = ta_episode(task, i)
    try:
        # The free-standing decorative plate behind the virtual wrist camera
        # would occlude the farther-back home lens. Keep the gripper mesh.
        for component in env.world.wrist.entity.components:
            if isinstance(component, sapien.render.RenderBodyComponent):
                component.visibility = 0
        camera, grid, geometry = wrist_models(env.world.scene, env.drives["right"].arm)
        n = len(q)
        sheet = Sheet(
            "Lift    /    Wrist camera comparison",
            [
                [("TA recording", REAL), ("TA wrist model", TRIAL)],
                [
                    ("Home USB model   /   rectified", SIM),
                    ("Home model   /   MT-06 projection", SIM),
                ],
            ],
            "One real view and three renders of the same TA arm poses. The estimated virtual cube is hidden from frame 133.",
            n,
        )
        rows = []
        with encode("wrist-comparison", sheet) as write:
            for t, im in enumerate(real_clip(task, i, "wrist", ep)):
                advance(env, q[t], q[t], 0)
                if t == HIDE[task, i]["red"]:
                    env.cubes["red"].body.entity.pose = sapien.Pose([2, 2, -1])
                sim = env.world.images()["wrist"][:, :, ::-1]
                raw = take(camera)
                projected = remap_wrist(raw, grid)
                rows.append([area(p) for p in (im, sim, raw, projected)])
                write(sheet.frame([[im, sim], [raw, projected]], t))
        print("Wrist models", geometry, flush=True)
        (OUT / "wrist-models.json").write_text(json.dumps(geometry, indent=2) + "\n")
        (OUT / "wrist-regions.json").write_text(json.dumps(rows) + "\n")
    finally:
        env.close()


def phone_model(scene):
    from scripts.align_iphone import shelf_calibration
    from scripts.check_home_lift import front_map

    cal = shelf_calibration()
    k = np.array(cal["raw_K"])
    d = np.array(cal["raw_distortion_k1_k2_p1_p2_k3"])
    w, h = cal["size"]
    # Phone calibration uses (-Z, Y, X) for sensor right, down and forward.
    p = np.array(cal["camera_to_table_sapien_m"])
    p[:3, :3] = p[:3, :3] @ np.array([[0, 0, 1], [0, 1, 0], [-1, 0, 0]])
    cam = optical_camera(scene, "Shelf phone model", p, k, (w, h))
    pixels = np.indices((h, w), np.float32)[::-1].transpose(1, 2, 0).copy()
    dist = cv.undistortPoints(pixels.reshape(-1, 1, 2), k, d, P=k).reshape(h, w, 2)
    return cam, dist, front_map(front.SETUP, calibration=cal)


def marked(img, reading):
    result = img.copy()
    if reading and reading["pixels"] > 0:
        center = tuple(np.rint(np.array(reading["xy"]) * [640, 480] - 0.5).astype(int))
        cv.circle(result, center, 12, (36, 34, 23), 5, cv.LINE_AA)
        cv.circle(result, center, 12, (205, 245, 129), 2, cv.LINE_AA)
    return result


def home_movie():
    """Use the first reported MT-06 pickup sequence. All sensor imagery is synthetic."""
    from contextlib import chdir

    import sapien

    from scripts import mt01_home_scene as home
    from scripts.mt01_grasp_alignment import initial_center
    from scripts.mt01_grasp_study import read_session
    from scripts.mt01_wrist_projection import remap_wrist
    from scripts.phone_reseat import remap_front
    from scripts.verify_ta_sim import K, optical
    from so101.simulator.cameras import add_front_camera
    from so101.simulator.objects import Block, build_block
    from so101.simulator.station import _add_follower
    from so101.simulator.wrist import near_focus

    session = read_session(ROOT / "runs/console-v2/home-ta-yr9rwbsg.jsonl", 1)
    assert session.wrist_plane_mm == 110 and session.zoom == 1
    st = front.station_from(compose_run("lift_env", ["setup=ta"]).setup)
    with chdir(ROOT):
        scene, _, _ = home.make_scene(st)
    home.add_tape(scene)
    arm = _add_follower(
        scene, st.layout, 0.0, st.arm.right_home_deg, st.arm.right_open_pct, st.arm
    )
    joint_names = [j.name for j in arm.get_active_joints()]
    assert joint_names == [*st.arm.joints, st.arm.gripper_joint]
    usb, grid, _ = wrist_models(scene, arm)
    phone, dist, phone_grid = phone_model(scene)
    # Use the same front lens mapping as setup=ta, centered relative to the
    # right follower's base. The housing and boom are not part of this test.
    top, top_map = add_front_camera(scene, st)
    for ent in scene.get_entities():
        if ent.name == "Front camera and articulated boom":
            scene.remove_entity(ent)
    top_pose = front.nominal()
    top_pose[1, 3] -= st.layout.mount_edge_margin_m + st.layout.mount_width_m / 2
    tr = np.eye(4)
    tr[:3, :3] = top_pose[:, :3] @ front.OPTICAL.T
    tr[:3, 3] = top_pose[:, 3]
    top.entity.pose = sapien.Pose(tr)
    gripper = next(part.entity for part in arm.links if part.name == "gripper_link")
    wrist_pose = optical(st.arm, "right")
    wrist_pose[:3, 3] /= 1000
    ta = optical_camera(scene, "TA right lens", wrist_pose, K, (640, 480), gripper)
    center = initial_center(session)
    block = Block(
        "red", "box", (home.cfg.cube_edge_mm / 10,) * 3, tuple(home.cfg.cube_rgb.red)
    )
    cube = build_block(scene, block, center * 0.001, st.objects)
    # Measured home feedback. Keep the previously used home jaw approximation
    # rather than imposing either of the TA encoder fits on this follower.
    source = session.angles + session.offset
    times = session.times[:, 0]
    clock = np.arange(0, 17.5, 1 / 30)
    states = np.stack([np.interp(clock, times, s) for s in source.T], axis=1)
    jaw_lo, jaw_hi = arm.get_active_joints()[-1].get_limits()[0]
    n = len(clock)
    sheet = Sheet(
        "Home   /   Reconstructed from joint logs    ·    All six views simulated",
        [
            [
                ("Home phone   /   sensor orientation", SIM),
                ("Home top   /   MT-06 input model", REAL),
                ("TA top model   /   same scene", TRIAL),
            ],
            [
                ("Home USB   /   rectified", SIM),
                ("Home wrist   /   MT-06 input model", REAL),
                ("TA right wrist model   /   same scene", TRIAL),
            ],
        ],
        "Rings mark measured red-region centers in the last logged policy input. The cube location is estimated until 15.1 s, then omitted.",
        n,
    )
    marks = []
    with encode("home-reconstruction", sheet) as write:
        for t, (when, state) in enumerate(zip(clock, states, strict=True)):
            if when >= 15.1:
                cube.pose = sapien.Pose([2, 2, -1])
            q = np.deg2rad(state)
            q[-1] = np.interp(state[-1], [0, 100], [jaw_lo, jaw_hi])
            arm.set_qpos(q)
            scene.update_render()
            raw = cv.remap(
                take(phone), dist, None, cv.INTER_LINEAR, borderMode=cv.BORDER_REPLICATE
            )
            projected = remap_front(raw, phone_grid)
            phone_small = cv.copyMakeBorder(
                cv.resize(raw, (640, 360), interpolation=cv.INTER_AREA),
                60,
                60,
                0,
                0,
                cv.BORDER_CONSTANT,
                value=(44, 36, 17),
            )
            wrist = take(usb)
            aligned = remap_wrist(wrist, grid)
            ta_wrist = take(ta)
            ta_wrist = near_focus(
                ta_wrist,
                -ta.get_picture("Position")[:, :, 2],
                st.arm.ta.right.near_sigma_px,
            )
            ta_top = cv.remap(
                take(top),
                top_map,
                None,
                cv.INTER_LINEAR,
                borderMode=cv.BORDER_REPLICATE,
            )
            point = max(
                0,
                int(np.searchsorted(times[:: session.stride], when, side="right") - 1),
            )
            real = session.regions[point]
            marks.append(
                {
                    "t": round(float(when), 4),
                    "recorded_input_s": round(float(times[point * session.stride]), 4),
                    "real_red": real,
                    "rendered_red": [area(projected), area(aligned)],
                }
            )
            pair = [
                [phone_small, marked(projected, real[0]), ta_top],
                [wrist, marked(aligned, real[1]), ta_wrist],
            ]
            frame = sheet.frame(pair, t)
            if when >= 15.1:
                cv.putText(
                    frame,
                    "Cube omitted",
                    (1380, 41),
                    cv.FONT_HERSHEY_DUPLEX,
                    0.69,
                    (122, 193, 255),
                    1,
                    cv.LINE_AA,
                )
            write(frame)
    (OUT / "home-regions.json").write_text(json.dumps(marks) + "\n")
    print("Home movie", len(clock), center, flush=True)


def verify_movie(path, n, task=None, episode=None, ep=None):
    """Check every output frame. Compare the filmed panels back to their own sources."""
    cap = cv.VideoCapture(str(path))
    if not cap.isOpened() or cap.get(5) != 30:
        raise ValueError(f"Bad video rate or file {path}")
    sources = []
    if task:
        sources = [real_clip(task, episode, k, ep) for k in audit.roles(task)]
    errors = []
    samples = {}
    try:
        for t in range(n):
            ok, frame = cap.read()
            if not ok:
                raise ValueError(f"Missing frame {t} in {path}")
            if t == 0:
                shape = frame.shape
            assert frame.shape == shape

            def tile(row, col, frame=frame):
                y = 108 + 524 * row
                x = 16 + 656 * col
                return frame[y : y + 480, x : x + 640]

            diffs = []
            for j, source in enumerate(sources):
                reference = next(source)
                recorded = tile(0, j) if task == "sort" else tile(j, 0)
                diffs.append(cv.absdiff(recorded, reference).mean())
            if sources:
                errors.append(diffs)
            if task == "lift" and 90 <= t <= 132:
                regions = [area(tile(1, col)) for col in (0, 1)]
                samples[t] = [
                    round(100 * x["pixels"] / (192 * 144), 3) if x else 0
                    for x in regions
                ]
        assert not cap.grab()
    finally:
        cap.release()
        for source in sources:
            source.close()
    info = {"frames": n, "size": list(shape[1::-1]), "fps": 30}
    if errors:
        info["max_frame_mean_absolute_difference_8bit"] = audit.rounded(
            np.max(errors, axis=0)
        )
        assert np.max(errors) < 8, (path, np.max(errors))
    if samples:
        info["frame110_red_pct"] = samples[110]
        info["frames90_to132_median_red_pct"] = audit.rounded(
            np.median(list(samples.values()), axis=0)
        )
    return info


def verify_files():
    report = {"videos": {}, "drives": {}}
    for task, i in TRIALS:
        _, ep = audit.rows("real", task)
        name = f"{task}-{i}"
        report["drives"][name] = json.loads((OUT / (name + ".json")).read_text())
        for mode in ("drives", "pose"):
            label = name + "-" + mode
            r = verify_movie(OUT / (label + ".mp4"), int(ep["length"][i]), task, i, ep)
            report["videos"][label] = r
            print(label, r, flush=True)
    for label, n in [("wrist-comparison", 191), ("home-reconstruction", 525)]:
        report["videos"][label] = verify_movie(OUT / (label + ".mp4"), n)
    report["geometry"] = json.loads((OUT / "wrist-models.json").read_text())
    rows = json.loads((OUT / "wrist-regions.json").read_text())
    ratios = np.array(
        [[100 * d["pixels"] / (192 * 144) if d else 0 for d in row] for row in rows]
    )
    report["lift_wrist_red_pct"] = {
        "order": ["recording", "ta_model", "home_model", "home_model_after_projection"],
        "frame110": audit.rounded(ratios[110]),
        "median_frames90_132": audit.rounded(np.median(ratios[90:133], axis=0)),
    }
    report["home_at_14_7s"] = json.loads((OUT / "home-regions.json").read_text())[441]
    (OUT / "measurements.json").write_text(
        json.dumps(report, indent=2, allow_nan=False) + "\n"
    )
    print(
        "All videos decoded",
        sum(v["frames"] for v in report["videos"].values()),
        flush=True,
    )


def bundle():
    from zipfile import ZipFile

    report = json.loads((OUT / "measurements.json").read_text())
    (OUT / "index.html").write_bytes((ROOT / "scripts/camera_pairs.html").read_bytes())
    names = [
        "index.html",
        "measurements.json",
        *(key + ".mp4" for key in report["videos"]),
    ]
    with ZipFile(OUT / "camera-comparisons.zip", "w") as archive:
        for name in names:
            archive.write(OUT / name, name)
    with ZipFile(OUT / "camera-comparisons.zip") as archive:
        assert archive.testzip() is None and archive.namelist() == names


def main():
    import argparse

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--verify-only", action="store_true")
    args = parser.parse_args()
    if not args.verify_only:
        render_ta()
        swap_wrist()
        home_movie()
    verify_files()
    bundle()


if __name__ == "__main__":
    main()
