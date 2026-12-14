"""Record a tabletop demonstration from desktop controls or an SO-101 leader."""
import argparse
from contextlib import ExitStack
from itertools import count
from pathlib import Path
import time

import cv2
import numpy as np

from so101.actuator.leader import open_leader
from so101.actuator.targets import JointTargets
from so101.actuator.teleop import Operator
from so101.config import compose_run
from so101.data.recording import EpisodeRecorder, LIFT_DEMO_STEP_LIMIT, replay, saved_successes
from so101.simulator.cameras import Orbit, look_at


def tile(rgb, name):
    cv2.rectangle(rgb, (0, 0), (12 + 9 * len(name), 25), (24, 24, 24), cv2.FILLED)
    cv2.putText(rgb, name, (6, 18), cv2.FONT_HERSHEY_SIMPLEX, .5, (245, 245, 245), 1, cv2.LINE_AA)
    return rgb


def panel(third_person, jaw, obs, operator, metrics, steps, message):
    dual = "left_wrist" in obs["images"]
    roles = (("front", "Front"), ("left_wrist", "Left wrist"), ("right_wrist", "Right wrist")) if dual else (
        ("front", "Front"), ("wrist", "Right wrist"))
    thumbnails = [tile(cv2.resize(obs["images"][role], (192, 144), interpolation=cv2.INTER_AREA), name)
                  for role, name in roles]
    if dual:
        held = [role for role, obj in metrics["objects"].items() if operator.side in obj["held_by"]]
        label = f"{operator.side.title()} jaw | " + ("Holding " + ", ".join(held) if held else "No grasp")
    else:
        contacts = len(metrics["contact_jaws"])
        target = "red" if "stable_ticks" in metrics else "cap" if "specimen" in metrics else "cube"
        label = "Jaw view | " + (f"Holding {target}" if metrics["grasped"] else f"{contacts}/2 jaws on {target}")
    closeup = tile(jaw.copy(), label)
    if dual:
        closeup = cv2.copyMakeBorder(closeup, 0, 0, 96, 96, cv2.BORDER_CONSTANT)
    views = np.hstack((third_person, np.vstack((closeup, np.hstack(thumbnails)))))
    frame = cv2.cvtColor(views, cv2.COLOR_RGB2BGR)
    frame = cv2.copyMakeBorder(frame, 0, 118, 0, 0, cv2.BORDER_CONSTANT)
    i = operator.selected
    if dual:
        status = "   ".join(f"{r} -> {v['destination']}: {'placed' if v['placed'] else 'pending'}"
                            for r, v in metrics["objects"].items())
        status += f"    Stable {metrics['stable_ticks']}/{metrics['required_ticks']}"
    elif "stable_ticks" in metrics:
        status = (f"Red on green {metrics['red_supported_by_green']}    "
                  f"Offset {1000 * metrics['center_offset_m']:.1f} mm    "
                  f"Released {metrics['released']}    Stable {metrics['stable_ticks']}/{metrics['required_ticks']}")
    else:
        status = f"Height {100 * metrics['bottom_height_m']:.1f} cm   Grasp {metrics['grasped']}"
    lines = [
        f"Third person    Step {steps}    {status}",
        f"{operator.side.title()} {operator.names[i]}   target {operator.target[i]:.1f}"
        f"   actual {obs['state'][operator.side + '_arm'][i]:.1f}"
        f"   {'fine' if operator.fine else 'coarse'}   {'running' if operator.engaged else 'paused'}",
        "[ / ] orbit    + / - zoom" + ("    Tab switch arm and pause" if dual else ""),
        message or "Space start / clutch-pause    1-6 joint    A/D or arrows jog    drag adjust    F fine    N skip trial    Esc end session",
    ]
    for y, line in enumerate(lines):
        cv2.putText(frame, line, (12, views.shape[0] + 22 + y * 28), cv2.FONT_HERSHEY_SIMPLEX, 0.53, (235, 235, 235), 1,
                    cv2.LINE_AA)
    return frame


def reference_actions(env, config):
    hold_grip_stages = config.get("hold_grip_stages", [len(config.targets) - 1])
    for index, target in enumerate(config.targets):
        start = env.drives["right"].read()
        if index in hold_grip_stages:
            # Maintain the loaded grip during transport.
            start[-1] = target[-1]
        for tick in range(config.ramp_steps + config.hold_steps):
            yield start + (np.array(target) - start) * min(1, (tick + 1) / config.ramp_steps)


def sort_reference_actions(env, config, first_arm="right"):
    """Drive one follower at a time; the other holds its entire last target."""
    targets = {side: drive.read() for side, drive in env.drives.items()}
    for side in (first_arm, "left" if first_arm == "right" else "right"):
        role = next(role for role, zone in env.destinations.items() if zone == side)
        poses = config.poses[side][role]
        for stage in config.stages:
            target = np.r_[poses[stage.pose], stage.grip]
            start = env.drives[side].read()
            if stage.get("hold_grip", False):
                start[-1] = target[-1]
            for tick in range(config.ramp_steps + config.hold_steps):
                targets[side] = start + (target - start) * min(1, (tick + 1) / config.ramp_steps)
                yield np.concatenate(list(targets.values()))


class OperatorView:
    def __init__(self, env):
        self.env = env
        self.scene = env.world.scene
        cfg = env.config.operator_view
        self.orbit = Orbit(cfg)
        self.overview = self.scene.add_camera("Operator", 768, 432, np.deg2rad(cfg.fovy_deg),
                                              env.world.front.near, env.world.front.far)
        self.jaw_camera = self.scene.add_camera("Jaw detail", 384, 288, np.deg2rad(40), .005, 2)
        self.grippers = {side: next(link.entity for link in getattr(env.world, side).links
                                    if link.name == "gripper_link") for side in env.arms}
        # In gripper coordinates the jaws close along X and extend toward -Z.
        self.side_poses = [look_at([.018, y, -.043], [.018, 0., -.092]) for y in (.14, -.14)]
        self.rendered_step = None

    def draw(self, obs, operator, metrics, message):
        frame_key = (self.env.steps, operator.side)
        moved = self.rendered_step != frame_key
        if moved or self.orbit.changed:
            self.overview.entity.pose = self.orbit.pose()
            if moved:
                poses = [self.grippers[operator.side].pose * local for local in self.side_poses]
                # Prefer the usual side unless wrist rotation would put that eye below the table.
                self.jaw_camera.entity.pose = poses[0] if poses[0].p[2] > .025 else max(poses, key=lambda p: p.p[2])
            self.scene.update_render()
            self.overview_rgb = self.capture(self.overview)
            if moved:
                self.jaw_rgb = self.capture(self.jaw_camera)
            self.rendered_step, self.orbit.changed = frame_key, False
        return panel(self.overview_rgb, self.jaw_rgb, obs, operator, metrics, self.env.steps, message)

    @staticmethod
    def capture(camera):
        camera.take_picture()
        return (camera.get_picture("Color")[:, :, :3].clip(0, 1) * 255).astype(np.uint8)


def desktop_actions(env, operator, view, title, display, events):
    message = ""
    orbit = view.orbit
    while True:
        start = time.monotonic()
        obs, metrics = display
        cv2.imshow(title, view.draw(obs, operator, metrics, message))
        key = cv2.waitKeyEx(5)
        if key in (27, ord("q")) or cv2.getWindowProperty(title, cv2.WND_PROP_VISIBLE) < 1:
            return
        if key in (ord("n"), ord("N")):
            events.append({"step": env.steps, "event": "skip_trial"})
            return "next"
        if key in (ord("["), ord("]")):
            orbit.yaw += np.deg2rad(15 if key == ord("]") else -15)
            orbit.changed = True
        elif key in (ord("+"), ord("="), ord("-")):
            orbit.zoom(1.12 if key == ord("-") else 1 / 1.12)
        previous = operator.side
        operator.key(key)
        arm_event = {"arm": operator.side} if len(env.arms) == 2 else {}
        if previous != operator.side:
            events.append({"step": env.steps, "event": "switch_arm", "from": previous, **arm_event})
            message = f"{operator.side.title()} selected. Reposition leader, then Space to engage."
        if key == ord(" "):
            events.append({"step": env.steps, "event": "engage" if operator.engaged else "pause", **arm_event})
        if not operator.engaged:
            time.sleep(0.015)
            continue
        try:
            action = operator.action()
        except (OSError, ValueError, KeyError) as exc:
            operator.toggle()
            events.append({"step": env.steps, "event": "input_loss", **arm_event})
            message = f"Leader read failed: {exc}. Space to re-engage, Esc to save."
            continue
        message = ""
        yield action
        time.sleep(max(0, 1 / env.config.control_hz - (time.monotonic() - start)))


def record_episode(env, args, output, leader, index, seed, waypoints, remaining=None, policy=None):
    reference = waypoints is not None
    title = f"SO-101 {env.task.title()}"
    if remaining is not None:
        title += f" - seed {seed}, {remaining} more successes"
    elif args.episodes > 1:
        title += f" - {index}/{args.episodes}"
    with ExitStack() as cleanup:
        obs, reset = env.reset(seed=seed)
        if not reference:
            cv2.namedWindow(title)
            cleanup.callback(cv2.destroyAllWindows)
        metrics, _ = env.measure()
        display = [obs, metrics]
        events = []
        first_arm = getattr(args, "first_arm", "right")
        if reference:
            actions = (sort_reference_actions(env, waypoints, first_arm) if len(env.arms) == 2
                       else reference_actions(env, waypoints))
        else:
            operator = Operator(env.drives["right"], leader, left_drive=env.drives.get("left"), first_arm=first_arm)
            if len(env.arms) == 2:
                events.append({"step": 0, "event": "select_arm", "arm": first_arm})
            cv2.setMouseCallback(title, operator.mouse)
            view = OperatorView(env)
            actions = desktop_actions(env, operator, view, title, display, events)
        writer = EpisodeRecorder(output, env, args.input, reset)
        cleanup.callback(writer.close)
        if policy:
            policy.reset()
            writer.meta.update(source="intervention", operator=args.input,
                               policy_sha256=args.policy_sha256, execution=policy.execution)
        adapter = None
        if not reference and env.task in ("lift", "stack"):
            adapter = JointTargets(**compose_run("training").targets)
            adapter.validate_drive(env.drives["right"])
            previous = obs["state"]["right_arm"]
        reason = "aborted"
        advance = False
        while True:
            try:
                if policy and "expert_start" not in writer.meta:
                    cv2.imshow(title, view.draw(obs, operator, metrics, "Policy running. Press T to take over."))
                    key = cv2.waitKeyEx(5)
                    if key in (27, ord("q")):
                        break
                    if env.steps and (key in (ord("t"), ord("T")) or env.steps >= args.takeover_step):
                        writer.meta["expert_start"] = env.steps
                        operator.engaged = False
                        operator.reference = None
                        events.append({"step": env.steps, "event": "takeover"})
                    else:
                        action = policy.get_actions(obs)
                if not policy or "expert_start" in writer.meta:
                    action = next(actions)
            except StopIteration as stop:
                advance = stop.value == "next"
                break
            except KeyboardInterrupt:
                break
            requested = action
            if adapter is not None:
                action = adapter.demonstration(requested, previous)
            following, reward, terminated, truncated, metrics = env.step(action)
            if adapter is not None:
                metrics["requested_action"] = requested.tolist()
                previous = metrics["applied_action"]
                # Do not keep integrating motion beyond the command actually sent.
                operator.targets["right"] = np.asarray(previous, dtype=float)
                if policy and "expert_start" not in writer.meta:
                    policy.history.previous_target = np.asarray(previous, dtype=np.float32)
            if len(env.arms) == 2 and not reference:
                metrics["active_arm"] = operator.side
            writer.transition(obs, reward, terminated, truncated, metrics)
            obs = following
            display[:] = obs, metrics
            if terminated or truncated:
                reason = metrics["reason"]
                break
        writer.meta["input_events"] = events
        path = writer.finish(obs, reason)
        reason = writer.meta["outcome"]
        print(f"{reason} after {writer.index} steps. Saved {path}", flush=True)
        if reference:
            if reason != "success":
                raise RuntimeError(f"Reference actions did not complete {env.task}")
            return False
        more = index < args.episodes if remaining is None else remaining > int(reason == "success")
        if not env.done:
            return advance and more
        operator.engaged = False
        prompt = "Enter for next episode, Esc to finish." if more else "Press Enter or Esc to close."
        message = f"Saved: {reason} after {env.steps} steps. {prompt}"
        cv2.imshow(title, view.draw(obs, operator, metrics, message))
        while cv2.getWindowProperty(title, cv2.WND_PROP_VISIBLE) >= 1:
            key = cv2.waitKeyEx(50)
            if key in (10, 13, ord("n"), ord("N")):
                return more
            if key in (27, ord("q")):
                break
        return False


def record(args, config, env_factory):
    # Resolve relative paths before Cocoa initializes the renderer.
    output = args.output.resolve()
    calibration = args.calibration.resolve() if args.calibration else None
    prefix = args.policy_prefix.resolve() if getattr(args, "policy_prefix", None) else None
    waypoints = compose_run(f"{env_factory.task}_reference") if args.input == "reference" else None
    with ExitStack() as cleanup:
        env = env_factory(config)
        cleanup.callback(env.close)
        leader = None
        if args.input == "leader":
            arm = env.station.arm
            names = [*arm.joints, arm.gripper_joint]
            leader = cleanup.enter_context(open_leader(args.port, calibration, names))
        policy = None
        if prefix:
            import hashlib
            from so101.policy.actor import InferencePolicy, load_actor
            from so101.utils.device import pick_device
            device = pick_device()
            actor, ckpt = load_actor(prefix, device)
            if ckpt["task"] != env.task or ckpt["targets"] != dict(compose_run("training").targets):
                raise ValueError("Intervention checkpoint does not match the task and command adapter")
            args.policy_sha256 = hashlib.sha256(prefix.read_bytes()).hexdigest()
            policy = InferencePolicy(actor, env.task, ckpt["model"], ckpt["targets"], device)
        for index in count(1):
            remaining = None
            if args.until_successes is not None:
                remaining = args.until_successes - saved_successes(output, env.task)
                if remaining <= 0:
                    break
            seed = None if args.seed is None else args.seed + index - 1
            if waypoints is not None:
                if seed not in (None, waypoints.seed):
                    raise ValueError(f"The reference demonstration uses seed {waypoints.seed}")
                seed = waypoints.seed
            if not record_episode(env, args, output, leader, index, seed, waypoints, remaining, policy):
                break


def run_cli(env_factory):
    task = env_factory.task
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", choices=["keyboard", "leader", "reference"], default="keyboard")
    parser.add_argument("--port", help="USB serial port of the calibrated leader")
    parser.add_argument("--calibration", type=Path, help="LeRobot calibration JSON for this leader")
    parser.add_argument("--seed", type=int, help="First reset seed, incremented for each episode")
    if task == "sort":
        parser.add_argument("--first-arm", choices=["left", "right"], default="right",
                            help="Follower to operate first (Tab changes arms during manual collection)")
    batch = parser.add_mutually_exclusive_group()
    batch.add_argument("--until-successes", type=int, help="Collect until the output contains this many successful episodes")
    batch.add_argument("--episodes", type=int, default=1, help="Number of manual trials to collect")
    parser.add_argument("--output", type=Path, default=Path("dataset/sim") / task)
    parser.add_argument("--replay", type=Path, metavar="EPISODE")
    parser.add_argument("--policy-prefix", type=Path, help="Run the learner until T or the takeover step")
    parser.add_argument("--takeover-step", type=int, default=390)
    parser.add_argument("overrides", nargs="*", help="Hydra overrides such as reset_profile=augmented")
    args = parser.parse_args()
    if args.until_successes is not None and (args.until_successes < 1 or args.replay or args.input == "reference"):
        parser.error("--until-successes requires a positive target and manual input")
    if args.episodes < 1 or (args.episodes != 1 and (args.replay or args.input == "reference")):
        parser.error("--episodes must be positive and batch mode requires manual collection")
    if args.replay:
        print(replay(args.replay, env_factory))
        return
    if args.input == "leader" and not (args.port and args.calibration):
        parser.error("--input leader requires --port and --calibration")
    if args.policy_prefix:
        if (task == "sort" or args.input == "reference" or args.until_successes or args.overrides
                or args.seed is None or not 800000 <= args.seed <= 900000 - args.episodes
                or not 1 <= args.takeover_step <= 390):
            parser.error("Use manual Lift/Stack episodes, nominal settings and seeds 800000–899999")
        record(args, compose_run("lift_hold_env" if task == "lift" else "stack_env"), env_factory)
        return
    # Allow longer human trials while keeping reference rollouts on the benchmark clock.
    horizon = LIFT_DEMO_STEP_LIMIT + 1 if task == "lift" else 1800
    overrides = [] if args.input == "reference" else [f"max_steps={horizon}"]
    config = compose_run(f"{task}_env", [*overrides, *args.overrides])
    if "lift_object" in config:
        if args.input == "reference":
            parser.error("Use python -m scripts.cap_lift for the cap reference")
        if args.output == Path("dataset/sim/lift"):
            args.output = Path("dataset/sim/lift-cap")
    record(args, config, env_factory)
