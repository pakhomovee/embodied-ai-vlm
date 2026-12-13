"""Training adapter with deployable observations and separate simulator measurements."""
from collections import Counter

import numpy as np
import sapien

from so101.actuator.targets import JointTargets
from so101.evaluation.rollouts import episode_metrics, make_env
from so101.simulator.pickup import PickupTracker
from so101.policy.observation import ObservationHistory


def progress(error, span):
    return float(np.clip(1 - abs(error) / span, 0, 1))


class TrainingTask:
    def __init__(self, task, model, targets, config, overrides):
        self.env = make_env(task, overrides)
        if self.env.config.control_hz != 30:
            raise ValueError("Training requires 30 Hz to match the demos and command adapter")
        if self.env.task == "lift" and not self.env.required_ticks:
            raise ValueError("Lift training requires a positive hold duration")
        self.config = config
        self.success_only = getattr(config, "success_only", False)
        self.targets = JointTargets(**targets)
        self.execute = model.get("execute", 1)
        stride = model.get("history_stride", 1)
        # One saved decision frame spans exactly "execute" controls.
        self.boundary_only = stride == self.execute
        self.history = ObservationHistory(self.targets, (model["width"], model["height"]),
                                          1 if self.boundary_only else stride)

    def reset(self, seed):
        self.env.capture_images = True
        self.history.reset()
        obs, _ = self.env.reset(seed=seed)
        self.targets.validate_drive(self.env.drives["right"])
        self.inputs = self.history.encode(obs)
        self.seed = seed
        self.interrupts = Counter()
        initial, _ = self.env.measure()
        self.pickup = (self.env.pickup if self.env.task == "stack" else
                       PickupTracker(self.env.station.scene.physics_hz, initial))
        self.observe_tick = None if self.env.task == "stack" else self.pickup.observe
        if not self.success_only:
            self.gripper = next(link for link in self.env.world.right.links if link.name == "gripper_link")
            critic, self.potential = self.measurements(obs, initial)
            self.inputs["critic_state"] = critic

    def measurements(self, obs, info):
        red = self.env.cubes["red"]
        jaw = (self.gripper.entity_pose * sapien.Pose([.018, 0, -.092])).p
        grasped = info["grasped"]
        near = progress(np.linalg.norm(jaw - red.pose.p), 0.18)
        flags = [float(grasped), self.env.steps / self.env.config.max_steps]
        if self.env.task == "lift":
            height = info["bottom_height_m"]
            raise_progress = 1 - progress(max(0, height), 0.065)
            dwell = info["hold_ticks"] / info["required_ticks"]
            potential = .25 * near + grasped * (.20 + .35 * raise_progress) + .20 * dwell
            anchor = info["hold_anchor_m"]
            offset = red.pose.p - anchor if anchor is not None else (0.0, 0.0, 0.0)
            flags.extend((height, dwell, float(anchor is not None), *offset,
                          info["linear_m_s"], info["angular_rad_s"]))
        else:
            green = self.env.cubes["green"]
            delta = red.pose.p - green.pose.p
            height = info["bottom_heights_m"]["red"]
            raised = 1 - progress(max(0, height), .045)
            alignment = progress(np.linalg.norm(delta[:2]), .12)
            above_goal = progress(delta[2] - .03, .04)
            placed = (info["red_supported_by_green"] and info["green_supported_by_table"] and
                      info["released"] and info["stable"] and info["centered"])
            dwell = info["stable_ticks"] / info["required_ticks"]
            potential = (.18 * near + grasped * (.18 + .16 * raised + .18 * raised * alignment +
                         .10 * alignment * above_goal) + .12 * placed + .08 * dwell)
            flags.extend((height, dwell, float(info["had_red_grasp"]), float(placed),
                          float(info["released"]), float(info["red_supported_by_green"])))
        drive = self.env.drives["right"]
        joint_speed = drive.arm.qvel[drive.indices]
        cubes = [np.r_[cube.pose.p, cube.pose.q, cube.body.linear_velocity, cube.body.angular_velocity]
                 for cube in self.env.cubes.values()]
        state = np.concatenate((self.targets.norm(obs["state"]["right_arm"]), joint_speed,
                                self.targets.norm(self.history.previous_target), jaw, *cubes, flags))
        return state.astype(np.float32), potential

    def step(self, proposals):
        block = np.atleast_2d(proposals)
        if block.shape != (self.execute, 6):
            raise ValueError(f"Expected {self.execute} six-axis proposals")
        total = 0.0
        limited = 0
        for index, proposal in enumerate(block):
            self.env.capture_images = not self.boundary_only or index == self.execute - 1
            critic, reward, terminated, truncated, info = self._control(proposal)
            total += reward if self.success_only else self.config.gamma ** index * reward
            limited += info["limited_axes"]
            if terminated or truncated:
                break
        info.update(controls=index + 1, limited_axes=limited)
        return critic, total, terminated, truncated, info

    def _control(self, proposal):
        action = self.history.command(proposal)
        obs, reward, terminated, truncated, info = self.env.step(action, observe_tick=self.observe_tick)
        self.interrupts.update(info.get("hold_interruptions", ()))
        self.last_info = info
        self.history.previous_target = np.asarray(info["applied_action"], dtype=np.float32)
        info["limited_axes"] = int(np.count_nonzero(
            np.abs(self.targets.norm(self.history.previous_target) - proposal) > 1e-5))
        observe = self.env.capture_images and not (terminated or truncated)
        if observe:
            self.inputs = self.history.encode(obs)
        if self.success_only:
            return None, float(info["reason"] == "success"), terminated, truncated, info
        critic, potential = self.measurements(obs, info)
        if observe:
            self.inputs["critic_state"] = critic
        progress_reward = self.config.shaping * (self.config.gamma * (0 if terminated else potential) -
                                                  self.potential)
        self.potential = potential
        task_reward = reward - self.config.fall_penalty * (info["reason"] == "fall")
        return critic, float(task_reward + progress_reward), terminated, truncated, info

    def episode(self):
        if not self.env.steps:
            return None
        info = self.last_info
        success = info["reason"] == "success"
        row = episode_metrics(self.env, self.seed, info, float(success), success, self.pickup, self.interrupts)
        row["reason"] = info["reason"] or "interrupted"
        row["completed"] = self.env.done
        row["contact"] = row["first_contact_s"] is not None
        row["grasped"] = row["first_grasp_s"] is not None
        row["pickup"] = row["first_pickup_s"] is not None
        if self.env.task == "lift":
            row["height_crossing"] = row["first_crossing_s"] is not None
            row["hold_1s"] = row["longest_hold_s"] >= 1
        row["success"] = success
        stages = ("success", "hold_1s", "height_crossing", "pickup", "grasped", "contact")
        row["stage"] = next((name for name in stages if row.get(name)), "no_contact")
        return row

    def close(self):
        self.env.close()
