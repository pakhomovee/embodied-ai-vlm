"""Replay one saved Lift DAgger episode and export its labeled branches as a portable viewer."""
import argparse
import base64
import csv
import hashlib
import json
from pathlib import Path

import cv2
import numpy as np

from so101.actuator.targets import JOINTS
from so101.evaluation.rollouts import make_env
from so101.expert.lift import LiftExpert
from so101.simulator.cameras import Orbit


def add_camera(env):
    scene, view = env.world.scene, env.config.operator_view
    camera = scene.add_camera("DAgger comparison", 896, 512, np.deg2rad(39),
                              env.world.front.near, env.world.front.far)
    orbit = Orbit(view)
    orbit.elevation = np.deg2rad(17)
    orbit.target[2] = .15
    orbit.distance = .64
    camera.entity.pose = orbit.pose()
    return camera


def picture(camera, size=None):
    camera.take_picture()
    rgb = (camera.get_picture('Color')[:, :, :3].clip(0, 1) * 255).astype(np.uint8)
    if size:
        rgb = cv2.resize(rgb, size, interpolation=cv2.INTER_AREA)
    ok, buf = cv2.imencode('.webp', rgb[:, :, ::-1], [cv2.IMWRITE_WEBP_QUALITY, 86])
    if not ok:
        raise RuntimeError("WebP encoding unavailable")
    return base64.b64encode(buf).decode()


def snapshot(env, camera, command, phase):
    env.world.scene.update_render()
    info, _ = env.measure()
    return dict(view=picture(camera), wrist=picture(env.world.wrist, (256, 192)),
                command=command.tolist(), phase=phase, step=env.steps,
                height=round(1000 * info['bottom_height_m'], 2), grasp=bool(info['grasped']),
                opening=round(float(env.drives['right'].read()[5]), 2))


def verify(actual, expected, context):
    if not np.array_equal(actual, expected):
        raise ValueError(f"Replay disagrees with training data at {context}")


def replay(path):
    seed = int(path.stem)
    run = path.parent.parent
    manifest = json.loads((run / 'dataset.json').read_text())
    row = next(r for r in manifest['episodes'] if r.get('file') == str(path.relative_to(run)))
    verify(hashlib.sha256(path.read_bytes()).hexdigest(), row['sha256'], 'episode digest')
    with np.load(path) as z:
        steps, phases, commands, joints, actions, masks = (
            z[k] for k in ('steps', 'phases', 'commands', 'joints', 'actions', 'mask'))
    n = row['queries']
    horizon = actions.shape[1]
    if row['source'] != 'dagger' or steps[n-1] != len(commands) or not all(phases[:n] == 'student'):
        raise ValueError('Expected a DAgger student prefix ending at the final query')
    slots = []
    for i, step in enumerate(steps):
        length = int(masks[i].sum())
        verify(masks[i], np.arange(horizon) < length, f'mask {i}')
        slots.append(dict(start=int(step), phase=str(phases[i]), count=length))
    # Overlapping recovery windows must prescribe identical commands at each shared step.
    labels = {}
    for i in range(n-1, len(slots)):
        for j in range(slots[i]['count']):
            t = slots[i]['start'] + j
            verify(labels.setdefault(t, actions[i, j]), actions[i, j], f'overlap {t}')
    config = json.loads((run / 'run.json').read_text())
    env = make_env('lift', config['arguments']['env_override'])
    env.capture_images = False
    version = manifest.get("lift_expert_version", 1)
    if version == 1:
        from so101.expert.legacy_lift import LegacyLiftExpert
        expert = LegacyLiftExpert()
    elif version == 2:
        from so101.expert.lift import LiftExpertV2
        expert = LiftExpertV2()
    elif version == 3:
        from so101.expert.legacy_lift import LiftExpertV3
        expert = LiftExpertV3()
    elif version == 4:
        from so101.expert.lift import LiftExpertV4
        expert = LiftExpertV4()
    elif version == 5:
        from so101.expert.lift import LiftExpertV5
        expert = LiftExpertV5()
    elif version == LiftExpert.version:
        expert = LiftExpert()
    else:
        raise ValueError(f"Unknown Lift expert version {version}")
    targets = expert.targets

    def reset():
        obs, _ = env.reset(seed=seed)
        return obs['state']['right_arm']

    def advance(command):
        *_, info = env.step(command)
        verify(command, np.asarray(info['applied_action'], np.float32), f'command {env.steps}')
        return command

    def check_slot(i, prev):
        verify(targets.norm(env.drives['right'].read()), joints[i, 1], f'slot {i} state')
        verify(targets.norm(prev), joints[i, 2], f'slot {i} previous command')

    def teacher(prev, label):
        before = expert.phase
        proposed = expert.act(env, prev)
        # In v1, act() can change the phase for the NEXT command during this call.
        phase = expert.phase if version != 1 or before == 'start' else before
        if label is not None:
            verify(targets.label(proposed), label, f'label {env.steps}')
            proposed = targets.command(label, prev)
        return advance(proposed), phase

    try:
        prev = reset()
        camera = add_camera(env)
        timeline = [snapshot(env, camera, prev, 'reset')]
        for cmd in commands:
            prev = advance(cmd)
            timeline.append(snapshot(env, camera, prev, 'student'))
        expert.reset(resume_motion=True)
        recovery_starts = {s['start']: i for i, s in enumerate(slots) if i >= n}
        while not env.done:
            i = recovery_starts.get(env.steps)
            if i is not None:
                check_slot(i, prev)
                if version == 1:
                    verify(expert.phase, phases[i], f'recovery phase {i}')
            prev, phase = teacher(prev, labels.get(env.steps))
            if i is not None and version != 1:
                verify(phase, phases[i], f'recovery phase {i}')
            timeline.append(snapshot(env, camera, prev, phase))
        del camera
        # Every student query starts a new simulation branch. Recovery rows are
        # overlapping views into ONE continuous controller run from the last query.
        for i, slot in enumerate(slots):
            if i < n:
                prev = reset()
                for cmd in commands[:slot['start']]:
                    prev = advance(cmd)
                check_slot(i, prev)
                camera = add_camera(env)
                expert.reset(resume_motion=True)
                frames = []
                for j in range(slot['count']):
                    prev, phase = teacher(prev, actions[i, j])
                    frames.append(snapshot(env, camera, prev, phase))
                slot['frames'] = frames
                del camera
            else:
                if slot['start'] + slot['count'] >= len(timeline):
                    raise ValueError("Recovery window extends beyond the recorded episode")
            print(f"{i+1:02}  step {slot['start']:3}  {slot['phase']:9}  {slot['count']} targets", flush=True)
    finally:
        env.close()
    return dict(seed=seed, run=run.name, round=int(path.parent.name.split('-')[-1]),
                horizon=horizon, queries=n, slots=slots, prefix=len(commands), timeline=timeline,
                sha256=row['sha256'], hz=int(env.config.control_hz))


def export(data, folder):
    folder.mkdir(parents=True, exist_ok=True)
    with (folder / 'targets.csv').open('w', newline='') as file:
        writer = csv.writer(file)
        writer.writerow(['slot', 'source', 'start_step', 'action', 'valid', 'phase', *JOINTS])
        for i, s in enumerate(data['slots']):
            start = s['start']
            frames = s.get('frames', data['timeline'][start+1:start+1+s['count']])
            for j in range(data['horizon']):
                fields = [i+1, 'query' if i < data['queries'] else 'recovery', start, j+1]
                if j < len(frames):
                    writer.writerow([*fields, 1, frames[j]['phase'], *frames[j]['command']])
                else:
                    writer.writerow([*fields, 0, 'padding', *['']*6])
    template = Path(__file__).with_name('dagger_viewer.html').read_text()
    payload = json.dumps(data, separators=(',', ':')).replace('</', '<\\/')
    (folder / 'index.html').write_text(template.replace('/*EPISODE*/', payload))


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('episode', type=Path)
    parser.add_argument('--output', required=True, type=Path)
    args = parser.parse_args()
    export(replay(args.episode), args.output)
