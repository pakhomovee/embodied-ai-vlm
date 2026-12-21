"""Optional SAPIEN branch of scripts.verify_ta_sim. Uses only the simulated drives."""

import json
import xml.etree.ElementTree as ET
from pathlib import Path
from tempfile import TemporaryDirectory

import cv2 as cv
import numpy as np
import sapien

from scripts.audit_sim_vs_real import ROOT, roles, rounded
from so101.actuator.ta import demo_degrees, jaw_range
from so101.config import compose_run
from so101.data.supervision import wrist_chain, wrist_pose
from so101.simulator.lift_env import LiftEnv
from so101.simulator.sort_env import SortEnv
from so101.simulator.stack_env import StackEnv
from so101.simulator.station import _add_follower

ENVS = {"lift": LiftEnv, "stack": StackEnv, "sort": SortEnv}
EXAMPLES = [
    ("lift", "right", 8, 25),
    ("stack", "right", 3, 63),
    ("sort", "left", 8, 185),
    ("sort", "right", 3, 50),
]


def windows(task, side, data, episodes):
    """First free opening and first early closing before the usual loaded aperture."""
    col = 5 if side == "left" else -1
    sets = {split: {"opening": [], "closing": []} for split in ("fit", "test")}
    for i, (b, e) in enumerate(
        zip(episodes["dataset_from_index"], episodes["dataset_to_index"], strict=True)
    ):
        a, q = data["a"][b:e, col], data["q"][b:e, col]
        split = "test" if i % 5 == 3 or task == "stack" else "fit"
        if (a > 30).any():
            t = np.argmax(a > 30)
            start, end = max(0, t - 8), min(len(q) - 1, t + 12)
            sets[split]["opening"].append((a[start:end], q[start : end + 1]))
        if not (q > 39).any():
            continue
        k = np.argmax(q > 39)
        closing = (a[k:] < 35) & (q[k:] > 35)
        if not closing.any():
            continue
        t = k + np.argmax(closing)
        if not (q[t:] <= 35).any():
            continue
        start, end = max(k, t - 4), t + np.argmax(q[t:] <= 35)
        sets[split]["closing"].append((a[start:end], q[start : end + 1]))
    return sets


DAMPING = [0.08, 0.22, 0.30, 0.34, 0.36, 0.38, 0.40, 0.42, 0.44, 0.46, 0.48, 0.50]


def replay_windows(scene, arm, joint, st, side, archive, substeps):
    """Compare request t with measured travel at t+1, in percentage points."""
    lo, hi, bounds = jaw_range(st, side, *joint.get_limits()[0])

    def angle(x):
        return lo + (hi - lo) * np.clip(x, *bounds) / 100

    def replay(windows, damping):
        drive = st.gripper_drive
        joint.set_drive_properties(
            drive.stiffness, damping, force_limit=drive.force_limit
        )
        errors = []
        for a, q in windows:
            arm.set_qpos([angle(q[0])])
            arm.set_qvel([0])
            for target, actual in zip(angle(a), q[1:], strict=True):
                joint.set_drive_target(target)
                for _ in range(substeps):
                    scene.step()
                errors.append((arm.qpos[-1] - lo) * 100 / (hi - lo) - actual)
        return round(float(np.mean(np.abs(errors))), 5)

    result = {}
    for task in ("sort",) if side == "left" else ENVS:
        sets = windows(task, side, *archive[task])
        result[task] = {}
        for phase, test in sets["test"].items():
            summary = {
                "test_episodes": len(test),
                "test_mae_pp": replay(test, st.gripper_drive.damping),
            }
            if "ta" in st and (side == "left" or task == "lift"):
                train = sets["fit"][phase]
                summary["fit_episodes"] = len(train)
                summary["fit_mae_pp"] = [replay(train, d) for d in DAMPING]
            result[task][phase] = summary
    return result


def fixture(profile, side, archive):
    """Lock the gripper base by retaining just the gripper subtree of the same URDF."""
    cfg = compose_run("lift_env", ["setup=" + profile]).setup
    st = cfg.arm
    scene = sapien.Scene()
    scene.set_timestep(1 / cfg.scene.physics_hz)
    with TemporaryDirectory() as d:
        urdf = ROOT / st.urdf
        r = ET.parse(urdf).getroot()
        keep = {
            "gripper_link",
            "moving_jaw_so101_v1_link",
            "camera_link",
            "gripper_camera_joint",
            "gripper",
        }
        for part in list(r):
            if (
                part.tag in ("joint", "link", "transmission")
                and part.get("name") not in keep
            ):
                r.remove(part)
        for mesh in r.iter("mesh"):
            mesh.set("filename", str(urdf.parent / mesh.get("filename")))
        st.urdf = str(Path(d) / "jaw.urdf")
        ET.ElementTree(r).write(st.urdf)
        arm = _add_follower(scene, cfg.layout, 0, [0] * 5, 46, st, side=side)
    (joint,) = arm.get_active_joints()
    start, end, pct = jaw_range(st, side, *joint.get_limits()[0])
    init = arm.qpos.copy()
    command = 1.7 if side == "left" else 20.5
    joint.set_drive_target(start + (end - start) * np.clip(command, *pct) / 100)
    result = {"request_pct": command, "reachable_pct": rounded(pct)}
    for z in [None, -105, -100, -95, -90, -85, -80, -75]:
        arm.set_qpos(init)
        arm.set_qvel([0])
        if z:
            b = scene.create_actor_builder()
            b.initial_pose = arm.pose * sapien.Pose([0.0073, 0, z / 1000])
            b.add_box_collision(half_size=[0.015] * 3)
            cube = b.build_static(name="Cube")
        for _ in range(360):
            scene.step()
        result[str(z) if z else "empty"] = round(
            float((arm.qpos[-1] - start) * 100 / (end - start)), 4
        )
        if z:
            assert any(
                {b.entity.name for b in c.bodies}
                == {"moving_jaw_so101_v1_link", "Cube"}
                for c in scene.get_contacts()
            )
            scene.remove_entity(cube)
    result["replay"] = replay_windows(
        scene, arm, joint, st, side, archive, cfg.scene.physics_hz // 30
    )
    return result


def frozen_rollout(env, task, obs, model, grip, cfg, seed):
    """Evaluation at nominal gains with the released switching and per-tick jaw decoder."""
    model.start_episode(0, seed=seed)
    bounds = cfg["targets"]
    lo, hi, slew = (np.array(bounds[k]) for k in ("lower", "upper", "slew"))
    measured = np.stack(list(obs["state"].values()))
    previous = np.clip(measured, lo, hi).astype(np.float32)
    bits = np.zeros(len(env.arms), bool)
    close_ticks = np.zeros(len(bits), int)
    clipped_ticks = close_ticks.copy()
    grasp_ticks = close_ticks.copy()
    while not env.done:
        frames = np.stack(
            [
                cv.resize(
                    obs["images"][k],
                    (cfg["image_width"], cfg["image_height"]),
                    interpolation=cv.INTER_AREA,
                )
                for k in roles(task)
            ]
        )
        states = np.column_stack([measured, bits]).astype(np.float32)
        plan = model([(0, cfg["tasks"].index(task), env.steps, frames, states)])
        assert (
            plan.shape == (1, cfg["stride"], len(bits), 6) and np.isfinite(plan).all()
        )
        for row in plan[0]:
            bits = row[:, 5] > 0
            close_ticks += bits
            cmd = np.clip(np.clip(row, previous - slew, previous + slew), lo, hi)
            for i, close in enumerate(bits):
                cmd[i, 5] = grip.target(
                    previous[i, 5], measured[i, 5], close=close, step=env.steps
                )
            env.capture_images = (env.steps + 1) % cfg["stride"] == 0
            obs, _, _, _, info = env.step(cmd.ravel())
            if task == "sort":
                grasp_ticks += [
                    any(s in obj["held_by"] for obj in info["objects"].values())
                    for s in env.arms
                ]
            else:
                grasp_ticks[0] += int(info["grasped"])
            previous = np.array(info["applied_action"], np.float32).reshape(-1, 6)
            clipped_ticks += np.abs(previous[:, 5] - cmd[:, 5]) > 0.001
            measured = np.stack(list(obs["state"].values()))
            if env.done:
                break
    return {
        "seed": seed,
        "steps": env.steps,
        "reason": info["reason"],
        "close_ticks": close_ticks.tolist(),
        "grasp_ticks": grasp_ticks.tolist(),
        "jaw_clipped_ticks": clipped_ticks.tolist(),
        "plans": len(model.choices[0]),
    }


def report_pose(env, side, mean):
    state = env.drives[side].read()
    cam = env.world.left_wrist if side == "left" else env.world.wrist
    actual = cam.entity.pose.to_transformation_matrix()
    arm = env.station.arm
    p, r = wrist_pose(
        env.config.setup.layout, wrist_chain(arm, side=side), state, side=side
    )
    error = float(np.max(abs(actual[:3] - np.c_[r, p])))
    assert error < 1e-5, error
    links = set(env.drives[side].arm.links)
    contact = any(
        set(c.bodies) <= links
        and {b.entity.name for b in c.bodies} == {"gripper_link", "shoulder_link"}
        and any(np.linalg.norm(p.impulse) > 1e-8 for p in c.points)
        for c in env.world.scene.get_contacts()
    )
    return {
        "settled": rounded(state),
        "mae_deg": round(float(abs(state[:5] - mean).mean()), 4),
        "max_transform_error": error,
        "gripper_shoulder_contact": contact,
    }


def render_examples(env, task, profile, archive, images, output):
    """Static reprojection only. No physics integration or changes to the demo."""
    df, eps = archive[task]
    for key in EXAMPLES:
        if key[0] != task:
            continue
        _, side, i, t = key
        raw = df["q"][eps["dataset_from_index"][i] + t]
        inputs = demo_degrees(raw, env.station.arm) if profile == "ta" else raw
        for drive, state in zip(
            env.drives.values(), inputs.reshape(-1, 6), strict=True
        ):
            joints = drive.arm.qpos.copy()
            lo, hi = drive.gripper_min, drive.gripper_max
            joints[drive.indices[:5]] = np.deg2rad(state[:5])
            joints[drive.indices[5]] = (
                lo + (hi - lo) * np.clip(state[5], *drive.limits[-1]) / 100
            )
            drive.arm.set_qpos(joints)
            np.testing.assert_allclose(drive.read()[:5], state[:5], atol=0.0001)
        role = side + "_wrist" if task == "sort" else "wrist"
        sim = env.observe()["images"][role]
        assert sim.shape == images[key].shape == (480, 640, 3)
        output[key][profile] = sim[340:]


def write_gallery(output, images, out):
    import base64

    def photo(im):
        ok, data = cv.imencode(".png", im[:, :, ::-1])
        assert ok
        return (
            '<img width="640" height="140" alt="Wrist crop" src="data:image/png;base64,'
            + base64.b64encode(data).decode()
            + '">'
        )

    html = [
        """<!doctype html><meta charset="utf-8"><meta name="viewport" content="width=device-width">
<title>TA wrist calibration</title><style>
body{font:16px/1.5 system-ui;background:#f7f6f1;color:#182b30;margin:3vw}
h1{font-size:clamp(28px,4vw,48px);letter-spacing:-.04em;margin:0}p{max-width:79ch}
section{display:grid;grid-template-columns:repeat(3,minmax(0,1fr));gap:1vw}
h2{font-size:17px;margin:1.6em 0 .45em}
img{width:100%;height:auto;display:block;margin:.3em 0}
b{color:#176a62;font-size:14px}
@media(max-width:750px){section{grid-template-columns:1fr}}
</style><h1>TA wrist calibration</h1>
<p>Compare the fixed and moving fingertip positions in the bottom 140 rows of each 640 × 480 image.
The real frame and both renders use the same recorded numbers. The calibrated render converts them
into follower degrees and jaw angles. The virtual cubes, lighting and table are independent of the recording.</p>"""
    ]
    for (task, side, i, t), pair in output.items():
        html.append(
            f"<h2>{task.title()} · {side} wrist · episode {i} · frame {t}</h2><section>"
        )
        for name, crop in [
            ("Original track1", pair["track1"]),
            ("TA recording", images[task, side, i, t][340:]),
            ("Calibrated simulation", pair["ta"]),
        ]:
            html.append("<div><b>" + name + "</b>" + photo(crop) + "</div>")
        html.append("</section>")
    (out / "wrist-comparison.html").write_text("\n".join(html))


def simulate(archive, images, policy, out):
    results = {}
    rendered = {k: {} for k in EXAMPLES}
    if policy:
        import torch

        from scripts import mt06_course_policy as mt

        mt.verify_release()
        torch.set_num_threads(3)
        cfg = json.loads((mt.MODEL / "config.json").read_text())
        model = mt._module("modeling_so101").load_policy(mt.MODEL, device="cpu")
        grip = mt._module("gripper").BinaryGripper()
        results["mt06_revision"] = mt.REVISION
    seed = 9000000
    for profile in ("track1", "ta"):
        summary = results[profile] = {}
        for task, cls in ENVS.items():
            env = cls(compose_run(task + "_env", ["setup=" + profile]))
            try:
                obs, _ = env.reset(seed=seed)
                df, eps = archive[task]
                arm = compose_run(task + "_env", ["setup=ta"]).setup.arm
                mean = (
                    demo_degrees(df["q"][eps["dataset_from_index"]], arm)
                    .mean(0)
                    .reshape(-1, 6)
                )
                for side, values in zip(env.arms, mean, strict=True):
                    summary[task + "_" + side] = report_pose(env, side, values[:5])
                render_examples(env, task, profile, archive, images, rendered)
                if policy and profile == "ta":
                    obs, _ = env.reset(seed=seed)
                    result = frozen_rollout(env, task, obs, model, grip, cfg, seed)
                    summary[task + "_mt06"] = result
                    print(task, result, flush=True)
            finally:
                env.close()
        for side in ("left", "right"):
            summary["fixture_" + side] = fixture(profile, side, archive)
    curves = [
        phase["fit_mae_pp"]
        for side, task in (("right", "lift"), ("left", "sort"))
        for phase in results["ta"]["fixture_" + side]["replay"][task].values()
    ]
    scores = np.mean(curves, axis=0)
    results["damping_sweep"] = {
        "candidates": DAMPING,
        "mean_fit_mae_pp": rounded(scores),
        "best": DAMPING[np.argmin(scores)],
    }
    assert results["damping_sweep"]["best"] == arm.gripper_drive.damping
    write_gallery(rendered, images, out)
    if policy:
        mt.verify_release()
    return results
