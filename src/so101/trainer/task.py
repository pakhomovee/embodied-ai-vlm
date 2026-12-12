"""Training adapter with deployable observations and separate simulator measurements."""
import numpy as np
import sapien

from so101.actuator.targets import JointTargets
from so101.evaluation.rollouts import make_env
from so101.policy.observation import ObservationHistory


def progress(error, span):
    return float(np.clip(1 - abs(error) / span, 0, 1))


class TrainingTask:
    def __init__(self, task, model, targets, config, overrides):
        self.env = make_env(task, overrides)
        if self.env.config.control_hz != 30:
            raise ValueError("Training requires 30 Hz to match the demos and command adapter")
        if self.env.task == "lift" and not self.env.required_ticks:
            raise ValueError("Lift PPO requires a positive hold duration")
        self.config = config
        self.targets = JointTargets(**targets)
        self.history = ObservationHistory(self.targets, (model["width"], model["height"]))

    def reset(self, seed):
        self.history.reset()
        obs, _ = self.env.reset(seed=seed)
        self.targets.validate_drive(self.env.drives["right"])
        self.gripper = next(link for link in self.env.world.right.links if link.name == "gripper_link")
        self.inputs = self.history.encode(obs)
        critic, self.potential = self.measurements(obs, self.env.measure()[0])
        self.inputs["critic_state"] = critic

    def measurements(self, obs, info):
        red = self.env.cubes["red"]
        jaw = (self.gripper.pose * sapien.Pose([.018, 0, -.092])).p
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

    def step(self, proposal):
        action = self.history.command(proposal)
        obs, reward, terminated, truncated, info = self.env.step(action)
        self.history.previous_target = np.asarray(info["applied_action"], dtype=np.float32)
        following = self.history.encode(obs)
        critic, potential = self.measurements(obs, info)
        following["critic_state"] = critic
        progress_reward = self.config.shaping * (self.config.gamma * (0 if terminated else potential) -
                                                  self.potential)
        self.potential = potential
        self.inputs = following
        task_reward = reward - self.config.fall_penalty * (info["reason"] == "fall")
        return critic, float(task_reward + progress_reward), terminated, truncated, info

    def close(self):
        self.env.close()
