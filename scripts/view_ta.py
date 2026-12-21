"""Explore the calibrated TA station, optionally during a recorded demonstration."""

import argparse
import time
from pathlib import Path

import cv2
import numpy as np

from scripts.replay_ta_fixed import (
    ENVS,
    WALKTHROUGHS,
    cases,
    initialize,
    replay_env,
    replay_frames,
)
from so101.simulator import fingers
from so101.simulator.cameras import Orbit


class Camera(Orbit):
    """Translate the eye and target together. Drag to look around a fixed eye."""

    def __init__(self, config, *, overview=False):
        super().__init__(config)
        if overview:
            # Frame the full two-arm rig including the boom.
            self.target[2] = 0.15
            self.distance = 1.0
            self.yaw, self.elevation = np.deg2rad([-40, 30])
        self.home = (self.target.copy(), self.distance, self.yaw, self.elevation)
        self.changed = True

    def move(self, key):
        if key == "r":
            target, self.distance, self.yaw, self.elevation = self.home
            self.target = target.copy()
        elif key in ("+", "=", "-"):
            self.zoom(1.15 if key == "-" else 1 / 1.15)
        else:
            axes = self.pose().to_transformation_matrix()
            forward, left, up = axes[:3, 0], axes[:3, 1], np.array([0, 0, 1])
            moves = {
                "w": forward,
                "s": -forward,
                "a": left,
                "d": -left,
                "q": -up,
                "e": up,
            }
            if key not in moves:
                return
            self.target += moves[key] * min(0.035, self.distance * 0.06)
        self.changed = True

    def mouse(self, event, x, y, flags, param):
        if event == cv2.EVENT_MOUSEWHEEL:
            self.zoom(1 / 1.12 if 0 < (flags >> 16) < 32768 else 1.12)
            return
        # Shift-drag orbits the target. An ordinary drag rotates in place.
        look = (
            event == cv2.EVENT_MOUSEMOVE
            and flags & cv2.EVENT_FLAG_LBUTTON
            and not flags & cv2.EVENT_FLAG_SHIFTKEY
        )
        if look:
            eye = self.pose().p.copy()
        super().mouse(event, x, y, flags, param)
        if look:
            self.target += eye - self.pose().p


def contact_shading(depth, focal):
    """Approximate short-range occlusion in the free view from paired depth samples."""
    # Opposite taps cancel the slope of a flat surface. Fade out occluders
    # beyond 35 mm to avoid halos around the arms and distant silhouettes.
    z = np.ascontiguousarray(depth[::4, ::4])
    padded = cv2.copyMakeBorder(z, 12, 12, 12, 12, cv2.BORDER_REPLICATE)
    shade = np.zeros_like(z)
    height, width = z.shape
    for radius in (2, 5, 12):
        scale = np.maximum(z * (4 * radius / focal), 0.0005)
        for dx, dy in ((radius, 0), (0, radius), (radius, radius), (radius, -radius)):
            near = z - padded[12+dy:12+dy+height, 12+dx:12+dx+width]
            far = z - padded[12-dy:12-dy+height, 12-dx:12-dx+width]
            bend = np.clip((near + far) / scale - 0.07, 0, 1)
            falloff = np.maximum(0, 1 - np.maximum(abs(near), abs(far)) / 0.035)
            shade += bend * falloff
    return 1 - cv2.GaussianBlur(shade, (5, 5), 0.9) * 0.055


def render(world, camera, pose, view, scene=None):
    if view != "free":
        return world.images(dual_arm=view.endswith("_wrist"))[view]
    camera.entity.pose = pose
    (scene if scene is not None else world.scene).update_render()
    camera.take_picture()
    color = camera.get_picture("Color")[:, :, :3]
    rgb = (color.clip(0, 1) * 255).astype(np.uint8)
    # Separate shadowed white plastic from the renderer's gray clear color.
    depth = -camera.get_picture("Position")[:, :, 2]
    rgb[depth == 0] = [103, 116, 131]
    rgb = cv2.resize(rgb, (camera.width // 2, camera.height // 2), interpolation=cv2.INTER_AREA)
    if scene is world.scene:
        shade = cv2.resize(contact_shading(depth, camera.fy), rgb.shape[1::-1])
        rgb = (rgb * shade[:, :, None]).astype(np.uint8)
    return rgb


def traced_view(env, eye, pose, settings, rig):
    """Yield control between path-tracing batches so navigation can interrupt a render."""
    from scripts.reconstruct_lift import (
        lit_scene,
        rgb_frame_steps,
        scene_meshes,
        sensor,
    )

    eye.entity.pose = pose
    env.world.scene.update_render()
    meshes = scene_meshes(
        env.world.scene, settings, {cube.body.entity.name for cube in env.cubes.values()},
        use_material_roughness=True,
    )
    scene = lit_scene(meshes, settings, settings.rigs[rig])
    for image in rgb_frame_steps(scene, sensor(eye), eye, None, settings):
        if image is None:
            yield None
        else:
            yield cv2.fastNlMeansDenoisingColored(image, None, settings.denoise_strength, 4, 7, 17)


def explore(env, title, frames, snapshot=None, scan=None, trace_rig=None, flight=None):
    camera = Camera(env.config.operator_view, overview=env.task == "sort")
    if scan:
        from so101.simulator.walkthrough import scanned_scene
        scene = scanned_scene(scan)
    else:
        scene = env.world.scene
    eye = scene.add_camera("Free", 2304, 1440, np.deg2rad(45), 0.005, 5)
    if trace_rig:
        from scripts.reconstruct_lift import configure_renderer
        from so101.config import compose_run

        settings = compose_run("reconstruct_lift").renderer
        configure_renderer(settings.backend)
        detail = scene.add_camera("Detail", 1152, 720, np.deg2rad(45), 0.005, 5)
    views = ["free", "front"]
    views.extend(["left_wrist", "right_wrist"] if env.task == "sort" else ["wrist"])
    if scan:
        views = ["free"]
    if snapshot:
        if trace_rig:
            image = next(rgb for rgb in traced_view(env, detail, camera.pose(), settings, trace_rig)
                         if rgb is not None)
        else:
            image = render(env.world, eye, camera.pose(), "free", scene)
        if not cv2.imwrite(str(snapshot), cv2.cvtColor(image, cv2.COLOR_RGB2BGR)):
            raise OSError(f"Could not write {snapshot}")
        return

    view = "free"
    playing = step = False
    next_frame = 0.0
    pending = None
    status = "Paused" if frames is not None else "Seeded scene"
    cv2.namedWindow(title, cv2.WINDOW_AUTOSIZE)
    cv2.setMouseCallback(title, camera.mouse)
    try:
        while True:
            now = time.monotonic()
            if frames is not None and (step or (playing and now >= next_frame)):
                outcome = next(frames, "End of recording")
                if outcome:
                    frames, playing = None, False
                    status = (
                        "Miss" if outcome == "End of recording" else outcome.title()
                    )
                next_frame = now + 1 / env.config.control_hz
                step, camera.changed = False, True
            if flight and flight.file:
                flight.sample(camera, now)
            rgb = None
            if camera.changed:
                pending = None
                rgb = render(env.world, eye, camera.pose(), view, scene)
                if trace_rig and not playing:
                    if view == "free":
                        pending = traced_view(env, detail, camera.pose(), settings, trace_rig)
                    else:
                        from scripts.render_sensor_pairs import sensor_steps
                        pending = sensor_steps(env, view, settings, trace_rig)
                    refine_at = time.monotonic() + 0.4
            elif pending is not None and now >= refine_at:
                rgb = next(pending)
                if rgb is not None:
                    pending = None
            if rgb is not None:
                frame = cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR)
                if view != "free":
                    frame = cv2.resize(
                        frame, (960, 720), interpolation=cv2.INTER_LINEAR
                    )
                frame = cv2.copyMakeBorder(
                    frame, 0, 66, 0, 0, cv2.BORDER_CONSTANT, value=(35, 29, 21)
                )
                seconds = env.physics_ticks / env.station.scene.physics_hz
                state = "Playing" if playing else status
                if trace_rig and not playing:
                    state += "  /  " + ("Rendering" if pending else "Path traced")
                line = f"{view.replace('_', ' ').title()}    /    {state}    {seconds:.2f} s"
                if frames is not None:
                    line += "     Space  play/pause     .  step"
                line += "     " + "   ".join(
                    f"{i} {v.replace('_', ' ')}" for i, v in enumerate(views)
                )
                help_text = "WASD fly   Q/E down/up   Drag look   Shift-drag orbit   +/- zoom   R recenter   Esc exit"
                if flight:
                    line = ("REC   V to save and exit" if flight.file else "V to start recording") + "     " + line
                for y, text in enumerate((line, help_text)):
                    cv2.putText(
                        frame,
                        text,
                        (16, 745 + y * 27),
                        cv2.FONT_HERSHEY_SIMPLEX,
                        0.55,
                        (221, 240, 231),
                        1,
                        cv2.LINE_AA,
                    )
                cv2.imshow(title, frame)
                camera.changed = False
            code = cv2.waitKey(8 if playing else 20)
            if code == 27 or cv2.getWindowProperty(title, cv2.WND_PROP_VISIBLE) < 1:
                break
            if code < 0:
                continue
            key = chr(code & 255).lower()
            if flight and key == "v":
                if flight.file:
                    break
                view = "free"
                flight.begin(camera)
                camera.changed = True
            elif flight and flight.file and key in "0123":
                continue
            elif key in (" ", ".") and frames is not None:
                step = key == "."
                playing = not step and not playing
                next_frame = 0.0
                camera.changed = True
            elif key in "0123" and int(key) < len(views):
                view = views[int(key)]
                camera.changed = True
            elif key in "wasdqer+-=":
                view = "free"
                camera.move(key)
    finally:
        if flight:
            flight.finish(camera)
        cv2.destroyAllWindows()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--setup", choices=["ta_contact", "ta_refined", *WALKTHROUGHS], default="ta_refined")
    calibration = parser.add_mutually_exclusive_group()
    calibration.add_argument("--unified-calibration", action="store_true", help="Experimental workspace wrist calibration")
    calibration.add_argument("--mount-fit", action="store_true", help="Photo and checkerboard constrained wrist mounts")
    calibration.add_argument("--paired-arm", action="store_true", help="Experimental paired-arm travel and optics")
    calibration.add_argument("--wrist-fit", action="store_true",
                             help="Use Phase 3b arm and wrist calibration on walkthrough stations")
    calibration.add_argument("--geometry", action="store_true",
                        help="Use the experimental demo arm and viewpoint fit on walkthrough stations")
    parser.add_argument("--fixed-wrists", action="store_true",
                        help="Use the same Sort wrist transforms and focal lengths for all tasks")
    parser.add_argument("--lighting", choices=["archive", "walkthrough", "side"], default="archive")
    parser.add_argument("--task", choices=ENVS, default="sort")
    group = parser.add_mutually_exclusive_group()
    group.add_argument("--walkthrough-pose", action="store_true", help="View CAD and cubes fitted to the stationary scan")
    group.add_argument("--scan", action="store_true", help="Navigate the textured walkthrough mesh")
    group.add_argument(
        "--seed", type=int, help="Randomized starting scene, no archive needed"
    )
    group.add_argument(
        "--episode", type=int, help="Recorded TA episode, requires lerobot-data"
    )
    parser.add_argument("--snapshot", type=Path, help="Write the initial view and exit")
    parser.add_argument("--path-traced", action="store_true",
                        help="Refine paused free and mounted views with Mitsuba area lights (requires raytrace)")
    parser.add_argument("--refit-green", action="store_true", help="Experimental Sort replay placement")
    parser.add_argument("--finger-model", choices=fingers.MODELS, default="baseline")
    parser.add_argument("--record-flight", type=Path, help="V starts/stops a free-camera JSONL take")
    args = parser.parse_args()
    if (args.geometry or args.wrist_fit or args.paired_arm or args.mount_fit or args.unified_calibration) and args.record_flight:
        parser.error("Flight recordings cannot store the experimental geometry profile")
    flight = None
    if args.record_flight:
        from scripts.flight import Flight

        if args.snapshot or args.scan or args.episode is not None:
            parser.error("--record-flight needs a stationary articulated scene")
        if args.record_flight.exists():
            parser.error("Choose a new flight file to preserve the existing take")
        flight = Flight(args.record_flight, dict(
            task=args.task, setup=args.setup, lighting=args.lighting,
            seed=3 if args.seed is None else args.seed, walkthrough_pose=args.walkthrough_pose,
            finger_model=args.finger_model, fixed_wrists=args.fixed_wrists,
        ))
    if args.path_traced:
        from importlib.util import find_spec
        if args.scan:
            parser.error("--path-traced requires an articulated scene")
        if find_spec("mitsuba") is None:
            parser.error("Use uv run --extra raytrace python -m scripts.view_ta for --path-traced")
    if (args.scan or args.walkthrough_pose) and args.setup not in WALKTHROUGHS:
        parser.error("Scan and walkthrough poses require a station walkthrough profile")
    if args.finger_model != "baseline" and args.setup != "ta_contact":
        parser.error("Experimental fingers require --setup ta_contact")
    if args.refit_green and (args.setup not in ("ta_contact", *WALKTHROUGHS) or args.task not in (None, "sort")):
        parser.error("--refit-green requires a contact-based profile and Sort recordings")
    task, episode = args.task, args.episode
    if args.refit_green and episode is None:
        parser.error("--refit-green requires --episode")
    seed = 3 if args.seed is None else args.seed
    if episode is not None:
        row = cases(args.setup, green_fit=args.refit_green).get((task, episode))
        if row is None:
            parser.error(f"No {task} episode {episode} in the TA archive")
    trace_rig = None
    if args.path_traced:
        trace_rig = "side" if args.lighting == "side" else "overhead"
    if (args.geometry or args.wrist_fit or args.paired_arm or args.mount_fit or args.unified_calibration) and (args.setup not in ("station_8490", "station_8491") or args.fixed_wrists or args.walkthrough_pose or args.scan):
        parser.error("The selected calibration requires a native station_8490 or station_8491 replay")
    env = replay_env(task, episode, args.setup, lighting=args.lighting,
                     fixed_wrists=args.fixed_wrists, geometry=args.geometry, wrist_fit=args.wrist_fit, paired_arm=args.paired_arm, mount_fit=args.mount_fit, unified_calibration=args.unified_calibration)
    try:
        fingers.configure(env, args.finger_model)
        env.capture_images = False
        if episode is None:
            env.reset(seed=seed)
            frames, label = None, f"seed {seed}"
            if args.walkthrough_pose:
                from so101.simulator.walkthrough import set_walkthrough_pose
                set_walkthrough_pose(env, args.setup)
                label = "Walkthrough pose"
        else:
            frames = replay_frames(env, *initialize(env, row))
            label = f"episode {episode}"
        if args.unified_calibration:
            label += "  /  unified calibration"
        if args.mount_fit:
            label += "  /  rigid mount"
        if args.paired_arm:
            label += "  /  paired experiment"
        if args.wrist_fit:
            label += "  /  Phase 3b"
        if args.fixed_wrists:
            label += "  /  fixed wrists"
        if args.finger_model != "baseline":
            label += f"  /  fingers {args.finger_model}"
        explore(env, f"TA  /  {task.title()}  /  {label}", frames, args.snapshot,
                scan=args.setup if args.scan else None, trace_rig=trace_rig, flight=flight)
    finally:
        env.close()


if __name__ == "__main__":
    main()
