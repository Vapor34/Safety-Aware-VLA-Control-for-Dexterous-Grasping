"""Two-camera MuJoCo observation and high-level palm-pose subtask interface.

This module defines the interface; it does not load or train a VLA policy.
Set MUJOCO_GL before importing mujoco when capturing images remotely.
"""

from dataclasses import dataclass

import mujoco
import numpy as np
from scipy.spatial.transform import Rotation

from core.hand_control import HandControl
from move_ur10e_palm import ARM_ACTUATORS, ARM_JOINTS, solve_palm_pose_ik
from scripted_grasp_lift import FINGER_PREFIXES, contact_metrics
from vla.camera_contract import apply_agentview_contract, check_agentview_contract


CAMERAS = {"agentview_rgb": "agentview", "eye_in_hand_rgb": "robot0_eye_in_hand"}
PHASES = frozenset(("approach", "grasp", "lift", "place", "hold"))
HAND_COMMANDS = frozenset(("open", "close", "hold"))
PALM_SITE = "hand_lh_palm_center"
DEFAULT_GRASP_SYNERGIES = {
    "grasp": 1.0, "curl": 1.0, "thumb_base": 0.8, "thumb_flex": 1.0,
}


@dataclass(frozen=True)
class SubtaskCommand:
    """Target palm-center pose in metres and unit wxyz quaternion, plus intent.

    Only ``world`` is executable in the current scene. The explicit frame_id
    keeps the JSON schema unambiguous when another platform is added later.
    """

    phase: str
    hand_command: str
    target_position_m: tuple[float, float, float]
    target_quaternion_wxyz: tuple[float, float, float, float]
    frame_id: str = "world"

    def __post_init__(self):
        if self.phase not in PHASES:
            raise ValueError(f"Unknown subtask phase: {self.phase}")
        if self.hand_command not in HAND_COMMANDS:
            raise ValueError(f"Unknown hand command: {self.hand_command}")
        if self.frame_id != "world":
            raise ValueError("Only world-frame target poses are supported for now")
        position = np.asarray(self.target_position_m, dtype=float)
        quaternion = np.asarray(self.target_quaternion_wxyz, dtype=float)
        if position.shape != (3,) or quaternion.shape != (4,):
            raise ValueError("Target position must have 3 values and quaternion must have 4")
        if not np.all(np.isfinite(position)) or not np.all(np.isfinite(quaternion)):
            raise ValueError("Target pose must contain only finite numbers")
        if not np.isclose(np.linalg.norm(quaternion), 1.0, atol=1e-4):
            raise ValueError("Target quaternion must have unit norm in wxyz order")
        object.__setattr__(self, "target_position_m", tuple(float(x) for x in position))
        object.__setattr__(self, "target_quaternion_wxyz", tuple(float(x) for x in quaternion))

    def to_dict(self):
        return {
            "phase": self.phase,
            "hand_command": self.hand_command,
            "frame_id": self.frame_id,
            "target_site": PALM_SITE,
            "target_position_m": list(self.target_position_m),
            "target_quaternion_wxyz": list(self.target_quaternion_wxyz),
        }

    @classmethod
    def from_dict(cls, payload):
        """Parse the exact JSON command schema emitted by ``to_dict``."""
        if not isinstance(payload, dict):
            raise ValueError("Subtask command must be a JSON object")
        fields = {"phase", "hand_command", "frame_id", "target_site",
                  "target_position_m", "target_quaternion_wxyz"}
        if set(payload) != fields:
            raise ValueError(f"Subtask command fields must be exactly {sorted(fields)}")
        if payload["target_site"] != PALM_SITE:
            raise ValueError(f"Only target_site={PALM_SITE} is supported")
        return cls(
            phase=payload["phase"], hand_command=payload["hand_command"],
            frame_id=payload["frame_id"],
            target_position_m=payload["target_position_m"],
            target_quaternion_wxyz=payload["target_quaternion_wxyz"],
        )


@dataclass
class VLAObservation:
    """Images and proprioception sampled at one MuJoCo simulation time."""

    time_s: float
    images: dict[str, np.ndarray]
    camera_metadata: dict[str, dict]
    arm_qpos_rad: np.ndarray
    arm_qvel_rad_s: np.ndarray
    hand_joint_qpos_rad: np.ndarray
    arm_control_target_rad: np.ndarray
    hand_control_target: np.ndarray
    palm_pose_world: np.ndarray


@dataclass
class GraspEpisode:
    """Synchronized samples and physics-step contact summary for one episode."""

    observations: list[VLAObservation]
    sample_phases: list[str]
    sample_contacts: list[dict]
    summary: dict


class MujocoVLAAdapter:
    """Capture two views and execute world-pose approach or grasp/lift macros."""

    def __init__(self, model, data, *, image_height=256, image_width=256,
                 object_body_name="target_object"):
        if image_height < 1 or image_width < 1:
            raise ValueError("Image height and width must be positive")
        self.model = model
        self.data = data
        apply_agentview_contract(model, data)
        self.image_height = int(image_height)
        self.image_width = int(image_width)
        self.site_id = model.site(PALM_SITE).id
        self.object_body_id = model.body(object_body_name).id
        joint_ids = np.array([model.joint(name).id for name in ARM_JOINTS])
        self.qpos_adr = model.jnt_qposadr[joint_ids]
        self.dof_adr = model.jnt_dofadr[joint_ids]
        self.arm_actuator_ids = np.array([model.actuator(name).id for name in ARM_ACTUATORS])
        self.gain = model.actuator_gainprm[self.arm_actuator_ids, 0]
        if np.any(self.gain <= 0):
            raise ValueError("UR10e position-servo gains must be positive")
        self.lower = np.maximum(model.jnt_range[joint_ids, 0],
                                model.actuator_ctrlrange[self.arm_actuator_ids, 0])
        self.upper = np.minimum(model.jnt_range[joint_ids, 1],
                                model.actuator_ctrlrange[self.arm_actuator_ids, 1])
        self.hand = HandControl(model, data)
        joint_names = (model.joint(i).name for i in range(model.njnt))
        self.hand_joint_names = tuple(
            name for name in joint_names if name and name.startswith("hand_lh_")
        )
        self.hand_qpos_adr = np.array([
            model.jnt_qposadr[model.joint(name).id] for name in self.hand_joint_names
        ])
        self.hand_actuator_names = tuple(self.hand.actuator_names[name]
                                         for name in self.hand.act_name_list)
        self.hand_actuator_ids = np.array([
            model.actuator(name).id for name in self.hand_actuator_names
        ])
        self.camera_ids = {key: model.camera(name).id for key, name in CAMERAS.items()}
        self.renderer = None

    def close(self):
        if self.renderer is not None:
            self.renderer.close()
            self.renderer = None

    def _camera_metadata(self, camera_id):
        fovy_rad = np.deg2rad(float(self.model.cam_fovy[camera_id]))
        focal = 0.5 * self.image_height / np.tan(0.5 * fovy_rad)
        camera_to_world = np.eye(4)
        camera_to_world[:3, :3] = self.data.cam_xmat[camera_id].reshape(3, 3)
        camera_to_world[:3, 3] = self.data.cam_xpos[camera_id]
        return {
            "name": self.model.camera(camera_id).name,
            "height": self.image_height,
            "width": self.image_width,
            "fovy_deg": float(self.model.cam_fovy[camera_id]),
            "intrinsics_px": [[float(focal), 0.0, (self.image_width - 1) / 2],
                              [0.0, float(focal), (self.image_height - 1) / 2],
                              [0.0, 0.0, 1.0]],
            "camera_to_world": camera_to_world.tolist(),
        }

    def capture(self):
        """Render both cameras at the same physics state without stepping it."""
        check_agentview_contract(self.model)
        if self.renderer is None:
            self.renderer = mujoco.Renderer(self.model, height=self.image_height,
                                            width=self.image_width)
        images = {}
        metadata = {}
        for key, camera_name in CAMERAS.items():
            self.renderer.update_scene(self.data, camera=camera_name)
            image = self.renderer.render().copy()
            if image.shape != (self.image_height, self.image_width, 3) or image.dtype != np.uint8:
                raise RuntimeError(f"Unexpected RGB image format from {camera_name}")
            images[key] = image
            metadata[key] = self._camera_metadata(self.camera_ids[key])
        rotation = Rotation.from_matrix(self.data.site_xmat[self.site_id].reshape(3, 3))
        xyzw = rotation.as_quat()
        palm_pose = np.r_[self.data.site_xpos[self.site_id], xyzw[3], xyzw[:3]]
        return VLAObservation(
            time_s=float(self.data.time), images=images, camera_metadata=metadata,
            arm_qpos_rad=self.data.qpos[self.qpos_adr].copy(),
            arm_qvel_rad_s=self.data.qvel[self.dof_adr].copy(),
            hand_joint_qpos_rad=self.data.qpos[self.hand_qpos_adr].copy(),
            arm_control_target_rad=self.data.ctrl[self.arm_actuator_ids].copy(),
            hand_control_target=self.data.ctrl[self.hand_actuator_ids].copy(),
            palm_pose_world=palm_pose,
        )

    def plan_approach(self, command):
        if command.phase != "approach" or command.hand_command != "open":
            raise NotImplementedError("Stage 2 executes free-space approach with an open hand only")
        w, x, y, z = command.target_quaternion_wxyz
        target_rotation = Rotation.from_quat([x, y, z, w]).as_matrix()
        return solve_palm_pose_ik(
            self.model, self.data.qpos.copy(), self.data.qpos[self.qpos_adr].copy(),
            np.asarray(command.target_position_m), target_rotation, self.site_id,
            self.qpos_adr, self.dof_adr, self.lower, self.upper,
            self.object_body_id, check_path=True,
        )

    def execute_approach(self, command, *, duration_s=4.0, settle_seconds=0.5,
                         capture_every=25):
        """Apply an open-hand approach and return images after sampled steps.

        Each observation records the control target just applied to the physics
        step that produced it. Images are two renders of the same state/time.
        """
        if (not np.isfinite(duration_s) or duration_s <= 0
                or not np.isfinite(settle_seconds) or settle_seconds < 0
                or capture_every < 1):
            raise ValueError("duration_s and capture_every must be positive; settle_seconds cannot be negative")
        goal_q = self.plan_approach(command)
        start_q = self.data.qpos[self.qpos_adr].copy()
        move_count = max(1, round(duration_s / self.model.opt.timestep))
        count = move_count + round(settle_seconds / self.model.opt.timestep)
        observations = []
        for step in range(count):
            fraction = min((step + 1) / move_count, 1.0)
            blend = fraction * fraction * (3 - 2 * fraction)
            desired_q = start_q + blend * (goal_q - start_q)
            self.data.ctrl[self.arm_actuator_ids] = np.clip(
                desired_q + self.data.qfrc_bias[self.dof_adr] / self.gain,
                self.model.actuator_ctrlrange[self.arm_actuator_ids, 0],
                self.model.actuator_ctrlrange[self.arm_actuator_ids, 1],
            )
            for group in ("grasp", "curl", "spread", "thumb_base", "thumb_flex", "wrist"):
                self.hand.set_synergy(group, 0.0)
            mujoco.mj_step(self.model, self.data)
            if (step + 1) % capture_every == 0 or step + 1 == count:
                observations.append(self.capture())
        return observations

    def execute_grasp_lift(self, commands, *, capture_every=100, min_lift_m=0.05,
                           phase_seconds=None, hand_synergies=None,
                           capture_observations=True):
        """Execute a preplanned approach/grasp/lift/hold episode.

        The grasp macro descends open before closing. Intentional hand/object
        contact is allowed only after approach; arm/object contact is recorded
        as a safety failure. Hold success uses every physics step, not the RGB
        sampling interval. ``place`` remains unsupported.
        """
        expected = (("approach", "open"), ("grasp", "close"),
                    ("lift", "hold"), ("hold", "hold"))
        if len(commands) != len(expected) or any(
            not isinstance(command, SubtaskCommand)
            or (command.phase, command.hand_command) != pair
            for command, pair in zip(commands, expected)
        ):
            raise ValueError("Expected approach/open, grasp/close, lift/hold, hold/hold commands")
        if not np.allclose(commands[2].target_position_m, commands[3].target_position_m,
                           atol=1e-8) or not np.allclose(
                               commands[2].target_quaternion_wxyz,
                               commands[3].target_quaternion_wxyz, atol=1e-8
                           ):
            raise ValueError("The hold command must keep the lift target pose")
        if capture_every < 1 or not np.isfinite(min_lift_m) or min_lift_m <= 0:
            raise ValueError("capture_every and min_lift_m must be positive")
        seconds = {"approach": 4.0, "descend": 1.5, "close": 2.0,
                   "lift": 1.5, "hold": 1.0}
        if phase_seconds is not None:
            if set(phase_seconds) != set(seconds):
                raise ValueError(f"phase_seconds must contain {sorted(seconds)}")
            seconds.update(phase_seconds)
        if any(not np.isfinite(value) or value <= 0 for value in seconds.values()):
            raise ValueError("All phase durations must be positive and finite")
        synergies = DEFAULT_GRASP_SYNERGIES.copy()
        if hand_synergies is not None:
            if set(hand_synergies) != set(synergies):
                raise ValueError(f"hand_synergies must contain {sorted(synergies)}")
            synergies.update(hand_synergies)
        if any(not np.isfinite(value) or not 0 <= value <= 1
               for value in synergies.values()):
            raise ValueError("Hand synergy targets must lie in [0, 1]")

        # Plan all waypoints against the same settled state, matching the
        # accepted deterministic grasp baseline. Only approach must be free of
        # contact with the target object.
        initial_qpos = self.data.qpos.copy()
        seed_q = self.data.qpos[self.qpos_adr].copy()
        goals = []
        for index, command in enumerate(commands[:3]):
            w, x, y, z = command.target_quaternion_wxyz
            rotation = Rotation.from_quat([x, y, z, w]).as_matrix()
            seed_q = solve_palm_pose_ik(
                self.model, initial_qpos, seed_q,
                np.asarray(command.target_position_m), rotation, self.site_id,
                self.qpos_adr, self.dof_adr, self.lower, self.upper,
                self.object_body_id, check_path=(index == 0),
            )
            goals.append(seed_q)

        object_start = self.data.xpos[self.object_body_id].copy()
        observations, phases, sampled_contacts = [], [], []
        hold_contacts = []
        all_contacts = []
        step_index = 0

        def contact_snapshot():
            digits, floor, arm_hit, force, penetration = contact_metrics(
                self.model, self.data, self.object_body_id
            )
            return {
                "object_xyz_m": self.data.xpos[self.object_body_id].copy().tolist(),
                "object_lift_m": float(self.data.xpos[self.object_body_id, 2]
                                       - object_start[2]),
                "thumb_contact": "th" in digits,
                "finger_contact": bool(digits.intersection(FINGER_PREFIXES)),
                "floor_contact": bool(floor),
                "arm_object_contact": bool(arm_hit),
                "max_hand_normal_force_n": float(force),
                "max_hand_penetration_m": float(penetration),
            }

        def move(phase, target_q, duration, hand_start, hand_end):
            nonlocal step_index
            start_q = self.data.qpos[self.qpos_adr].copy()
            count = max(1, round(duration / self.model.opt.timestep))
            for step in range(count):
                fraction = (step + 1) / count
                blend = fraction * fraction * (3 - 2 * fraction)
                desired_q = start_q + blend * (target_q - start_q)
                hand_fraction = hand_start + blend * (hand_end - hand_start)
                for name, value in synergies.items():
                    self.hand.set_synergy(name, hand_fraction * value)
                self.data.ctrl[self.arm_actuator_ids] = np.clip(
                    desired_q + self.data.qfrc_bias[self.dof_adr] / self.gain,
                    self.model.actuator_ctrlrange[self.arm_actuator_ids, 0],
                    self.model.actuator_ctrlrange[self.arm_actuator_ids, 1],
                )
                mujoco.mj_step(self.model, self.data)
                step_index += 1
                contact = contact_snapshot()
                all_contacts.append(contact)
                if phase == "hold":
                    hold_contacts.append(contact)
                if capture_observations and (step_index % capture_every == 0 or step + 1 == count):
                    observations.append(self.capture())
                    phases.append("grasp" if phase in ("descend", "close") else phase)
                    sampled_contacts.append(contact)

        # The first sample is the settled pre-action state. Its actuator
        # controls belong to the home-settle step, not to the approach command.
        if capture_observations:
            observations.append(self.capture())
            phases.append("initial")
            sampled_contacts.append(contact_snapshot())
        move("approach", goals[0], seconds["approach"], 0.0, 0.0)
        move("descend", goals[1], seconds["descend"], 0.0, 0.0)
        move("close", goals[1], seconds["close"], 0.0, 1.0)
        move("lift", goals[2], seconds["lift"], 1.0, 1.0)
        move("hold", goals[2], seconds["hold"], 1.0, 1.0)

        opposing_fraction = sum(
            contact["thumb_contact"] and contact["finger_contact"]
            for contact in hold_contacts
        ) / len(hold_contacts)
        sustained = all(
            contact["object_lift_m"] >= min_lift_m
            and not contact["floor_contact"] for contact in hold_contacts
        )
        arm_hit_count = sum(contact["arm_object_contact"] for contact in all_contacts)
        summary = {
            "object_start_xyz_m": object_start.tolist(),
            "min_object_lift_during_hold_m": min(
                contact["object_lift_m"] for contact in hold_contacts
            ),
            "final_object_lift_m": all_contacts[-1]["object_lift_m"],
            "max_object_lift_m": max(contact["object_lift_m"] for contact in all_contacts),
            "floor_contact_fraction_during_hold": sum(
                contact["floor_contact"] for contact in hold_contacts
            ) / len(hold_contacts),
            "opposing_contact_fraction_during_hold": opposing_fraction,
            "hold_physics_steps": len(hold_contacts),
            "arm_object_contact_steps": arm_hit_count,
            "max_hand_normal_force_n": max(
                contact["max_hand_normal_force_n"] for contact in all_contacts
            ),
            "max_hand_penetration_m": max(
                contact["max_hand_penetration_m"] for contact in all_contacts
            ),
            "grasp_lift_success": bool(sustained and opposing_fraction >= 0.5
                                       and arm_hit_count == 0),
            "min_lift_m": min_lift_m,
            "phase_seconds": seconds,
            "hand_synergies": synergies,
        }
        return GraspEpisode(observations, phases, sampled_contacts, summary)
