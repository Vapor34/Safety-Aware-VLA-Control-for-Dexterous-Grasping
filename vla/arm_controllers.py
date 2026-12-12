"""Interchangeable arm controllers for world-frame palm-pose commands.

The current PPO reach checkpoint has a 31D, position-only observation. It is
deliberately incompatible with the 32D pose-goal contract below. A future
pose-conditioned PPO checkpoint can use this backend without changing VLA or
hand-control code.
"""

from abc import ABC, abstractmethod
import json
from pathlib import Path

import mujoco
import numpy as np
from scipy.spatial.transform import Rotation

from move_ur10e_palm import path_collision, solve_palm_pose_ik


POSE_PPO_OBSERVATION_SCHEMA = "ur10e_world_palm_pose_goal_v1"
POSE_PPO_ACTION_SCHEMA = "normalized_arm_joint_increment_v1"
DEFAULT_POSE_PPO_DIR = Path(__file__).resolve().parents[1] / "rl" / "runs" / "ppo_pose_goal"


def pose_goal_observation(adapter, command):
    """Return 32 float32 values; the order is part of the PPO checkpoint contract.

    [arm_qpos6, arm_qvel6, palm_xyz3, palm_quat_wxyz4,
     target_xyz3, target_quat_wxyz4, xyz_error3, world_rotvec_error3].
    """
    data = adapter.data
    palm_xyz = data.site_xpos[adapter.site_id].copy()
    palm_rotation = data.site_xmat[adapter.site_id].reshape(3, 3)
    palm_xyzw = Rotation.from_matrix(palm_rotation).as_quat()
    palm_wxyz = np.r_[palm_xyzw[3], palm_xyzw[:3]]
    target_xyz = np.asarray(command.target_position_m, dtype=np.float64)
    target_wxyz = np.asarray(command.target_quaternion_wxyz, dtype=np.float64)
    w, x, y, z = target_wxyz
    target_rotation = Rotation.from_quat([x, y, z, w]).as_matrix()
    rotation_error = Rotation.from_matrix(target_rotation @ palm_rotation.T).as_rotvec()
    observation = np.concatenate((
        data.qpos[adapter.qpos_adr], data.qvel[adapter.dof_adr],
        palm_xyz, palm_wxyz, target_xyz, target_wxyz,
        target_xyz - palm_xyz, rotation_error,
    )).astype(np.float32)
    if observation.shape != (32,) or not np.isfinite(observation).all():
        raise ValueError("Pose-goal PPO observation must contain 32 finite values")
    return observation


class ArmController(ABC):
    """One arm-target provider; hand timing and physics steps remain shared."""

    name: str

    @abstractmethod
    def reset_episode(self, adapter):
        """Reset state after home settling."""

    @abstractmethod
    def begin_command(self, adapter, command):
        """Accept one validated world-frame palm-pose command."""

    @abstractmethod
    def begin_segment(self, adapter):
        """Start an arm motion segment (grasp has descend and close segments)."""

    @abstractmethod
    def desired_q(self, adapter, step_index, segment_steps):
        """Return six finite joint position-servo targets for this physics step."""

    def finish_command(self, adapter):
        """Optional backend-specific goal check after the shared physics loop."""

    def segment_targets(self, adapter, count):
        for step in range(count):
            yield self.desired_q(adapter, step, count)


class IKArmController(ArmController):
    """Existing fixed-reference six-dimensional IK plus smooth interpolation."""

    name = "ik"

    def reset_episode(self, adapter):
        self.initial_qpos = adapter.data.qpos.copy()
        self.seed_q = adapter.data.qpos[adapter.qpos_adr].copy()
        self.last_command = None
        self.goal_q = None
        self.segment_start_q = None

    def begin_command(self, adapter, command):
        target_position = np.asarray(command.target_position_m)
        w, x, y, z = command.target_quaternion_wxyz
        rotation = Rotation.from_quat([x, y, z, w]).as_matrix()
        if (command.phase == "hold" and self.last_command is not None and
                np.allclose(target_position, self.last_command.target_position_m,
                            atol=1e-8) and
                np.allclose(command.target_quaternion_wxyz,
                            self.last_command.target_quaternion_wxyz, atol=1e-8)):
            goal_q = self.seed_q.copy()
        else:
            goal_q = solve_palm_pose_ik(
                adapter.model, self.initial_qpos, self.seed_q,
                target_position, rotation, adapter.site_id, adapter.qpos_adr,
                adapter.dof_adr, adapter.lower, adapter.upper,
                adapter.object_body_id, check_path=(command.phase == "approach"),
            )
        self.goal_q = goal_q.copy()
        self.seed_q = goal_q.copy()
        self.last_command = command

    def begin_segment(self, adapter):
        if self.goal_q is None:
            raise RuntimeError("IK command has not been planned")
        self.segment_start_q = adapter.data.qpos[adapter.qpos_adr].copy()

    def desired_q(self, adapter, step_index, segment_steps):
        if self.segment_start_q is None or segment_steps < 1:
            raise RuntimeError("IK segment was not started")
        fraction = (step_index + 1) / segment_steps
        blend = fraction * fraction * (3 - 2 * fraction)
        return self.segment_start_q + blend * (self.goal_q - self.segment_start_q)


class PPOArmController(ArmController):
    """Runtime contract for a future six-dimensional palm-pose PPO policy."""

    name = "ppo"

    def __init__(self, controller_dir):
        from stable_baselines3 import PPO

        directory = Path(controller_dir).resolve()
        manifest_path = directory / "controller_manifest.json"
        if not manifest_path.is_file():
            raise ValueError(
                f"Missing pose-conditioned PPO controller manifest: {manifest_path}. "
                "The existing 31D reach PPO is position-only and cannot control a 6D palm pose."
            )
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
        if (manifest.get("schema_version") != 1 or
                manifest.get("observation_schema") != POSE_PPO_OBSERVATION_SCHEMA or
                manifest.get("action_schema") != POSE_PPO_ACTION_SCHEMA or
                manifest.get("observation_dim") != 32 or
                manifest.get("action_dim") != 6):
            raise ValueError("PPO checkpoint does not declare the required 32D pose-goal/6D action contract")
        self.max_joint_delta_rad = float(manifest["max_joint_delta_rad"])
        self.frame_skip = int(manifest["frame_skip"])
        self.position_tolerance_m = float(manifest["position_tolerance_m"])
        self.orientation_tolerance_rad = float(manifest["orientation_tolerance_rad"])
        self.clip_obs = float(manifest["clip_obs"])
        self.epsilon = float(manifest["epsilon"])
        if (not all(np.isfinite(value) and value > 0 for value in (
                self.max_joint_delta_rad, self.position_tolerance_m,
                self.orientation_tolerance_rad, self.clip_obs, self.epsilon)) or
                not 1 <= self.frame_skip <= 50 or
                self.max_joint_delta_rad > 0.1):
            raise ValueError("Invalid PPO timing, joint-step limit or normalization settings")
        model_path = directory / "policy.zip"
        stats_path = directory / "observation_stats.npz"
        if not model_path.is_file() or not stats_path.is_file():
            raise ValueError("Pose PPO requires policy.zip and observation_stats.npz")
        with np.load(stats_path, allow_pickle=False) as archive:
            self.obs_mean = np.asarray(archive["mean"], dtype=np.float64)
            self.obs_var = np.asarray(archive["var"], dtype=np.float64)
        if (self.obs_mean.shape != (32,) or self.obs_var.shape != (32,) or
                not np.isfinite(self.obs_mean).all() or
                not np.isfinite(self.obs_var).all() or np.any(self.obs_var < 0)):
            raise ValueError("PPO observation statistics must be finite 32-vectors with nonnegative variance")
        self.policy = PPO.load(str(model_path), device="cpu")
        from gymnasium import spaces

        if (self.policy.observation_space.shape != (32,) or
                not isinstance(self.policy.action_space, spaces.Box) or
                self.policy.action_space.shape != (6,) or
                not np.allclose(self.policy.action_space.low, -1.0) or
                not np.allclose(self.policy.action_space.high, 1.0)):
            raise ValueError("PPO policy spaces do not match the pose-goal controller manifest")
        self.command = None
        self.cached_target_q = None

    def reset_episode(self, adapter):
        self.command = None
        self.cached_target_q = adapter.data.qpos[adapter.qpos_adr].copy()

    def begin_command(self, adapter, command):
        self.command = command
        self.cached_target_q = adapter.data.qpos[adapter.qpos_adr].copy()

    def begin_segment(self, adapter):
        if self.command is None:
            raise RuntimeError("PPO command was not set")
        self.cached_target_q = adapter.data.qpos[adapter.qpos_adr].copy()

    def desired_q(self, adapter, step_index, segment_steps):
        if self.command is None:
            raise RuntimeError("PPO command was not set")
        if step_index % self.frame_skip == 0:
            observation = pose_goal_observation(adapter, self.command)
            normalized = np.clip(
                (observation - self.obs_mean) / np.sqrt(self.obs_var + self.epsilon),
                -self.clip_obs, self.clip_obs,
            ).astype(np.float32)
            action, _ = self.policy.predict(normalized, deterministic=True)
            action = np.asarray(action, dtype=np.float64)
            if action.shape != (6,) or not np.isfinite(action).all():
                raise RuntimeError("PPO action must be a finite six-vector")
            current_q = adapter.data.qpos[adapter.qpos_adr].copy()
            next_q = np.clip(current_q + self.max_joint_delta_rad * np.clip(action, -1, 1),
                             adapter.lower, adapter.upper)
            if self.command.phase == "approach":
                work = mujoco.MjData(adapter.model)
                collision = path_collision(
                    adapter.model, work, adapter.data.qpos.copy(), current_q,
                    next_q, adapter.qpos_adr, adapter.object_body_id,
                )
                if collision:
                    raise RuntimeError(f"PPO approach increment failed collision preview: {collision}")
            self.cached_target_q = next_q
        return self.cached_target_q

    def finish_command(self, adapter):
        palm_xyz = adapter.data.site_xpos[adapter.site_id]
        palm_rotation = adapter.data.site_xmat[adapter.site_id].reshape(3, 3)
        w, x, y, z = self.command.target_quaternion_wxyz
        target_rotation = Rotation.from_quat([x, y, z, w]).as_matrix()
        position_error = np.linalg.norm(np.asarray(self.command.target_position_m) - palm_xyz)
        orientation_error = Rotation.from_matrix(target_rotation @ palm_rotation.T).magnitude()
        if (position_error > self.position_tolerance_m or
                orientation_error > self.orientation_tolerance_rad):
            raise RuntimeError(
                f"PPO palm pose target not reached: {position_error:.3f} m, "
                f"{orientation_error:.3f} rad"
            )


def make_arm_controller(name, *, ppo_controller_dir=None):
    if name in ("grasp_direct_ik", "grasp_replanning_ik"):
        from vla.replanning_arm import GraspSupportedArm
        return GraspSupportedArm(recovery_enabled=name == "grasp_replanning_ik")
    if name in ("wrist_direct_ik", "wrist_replanning_ik"):
        from vla.replanning_arm import WristSupportedArm
        return WristSupportedArm(recovery_enabled=name == "wrist_replanning_ik")
    if name == "replanning_ik":
        from vla.replanning_arm import ReplanningArmController
        return ReplanningArmController()
    if name == "ik":
        if ppo_controller_dir is not None:
            raise ValueError("--ppo-controller-dir is only valid with --arm-controller ppo")
        return IKArmController()
    if name == "ppo":
        return PPOArmController(ppo_controller_dir or DEFAULT_POSE_PPO_DIR)
    raise ValueError(f"Unknown arm controller: {name}")
