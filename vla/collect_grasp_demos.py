"""Collect scripted world-pose grasp/lift episodes with synchronized RGB.

This is an expert-controller baseline and dataset probe, not VLA or PPO training.
Run from STAMAN_JW with DISPLAY=:3 MUJOCO_GL=glfw on this server.
"""

import argparse
import csv
import json
from pathlib import Path

import mujoco
import numpy as np
from scipy.spatial.transform import Rotation

from move_ur10e_palm import ARM_JOINTS, SCENE, solve_palm_ik
from vla.interface import (CAMERAS, DEFAULT_GRASP_SYNERGIES,
                           MujocoVLAAdapter, SubtaskCommand)


PHASE_IDS = {"initial": 255, "approach": 0, "grasp": 1, "lift": 2, "hold": 3}


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--scene", type=Path, default=SCENE)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--episodes", type=int, default=21,
                        help="One fixed baseline followed by N-1 varied object starts")
    parser.add_argument("--seed", type=int, default=20261114)
    parser.add_argument("--jitter-xy-m", type=float, default=0.01)
    parser.add_argument("--jitter-yaw-deg", type=float, default=15.0)
    parser.add_argument("--image-size", type=int, default=128)
    parser.add_argument("--capture-every", type=int, default=250)
    parser.add_argument("--grasp", type=float, default=DEFAULT_GRASP_SYNERGIES["grasp"])
    parser.add_argument("--curl", type=float, default=DEFAULT_GRASP_SYNERGIES["curl"])
    parser.add_argument("--thumb-base", type=float, default=DEFAULT_GRASP_SYNERGIES["thumb_base"])
    parser.add_argument("--thumb-flex", type=float, default=DEFAULT_GRASP_SYNERGIES["thumb_flex"])
    args = parser.parse_args()
    if (args.episodes < 1 or args.image_size < 1 or args.capture_every < 1
            or not np.isfinite(args.jitter_xy_m) or args.jitter_xy_m < 0
            or not np.isfinite(args.jitter_yaw_deg) or args.jitter_yaw_deg < 0
            or any(not np.isfinite(value) or not 0 <= value <= 1 for value in
                   (args.grasp, args.curl, args.thumb_base, args.thumb_flex))):
        parser.error("episodes, image-size, capture-every must be positive; jitters nonnegative; hand synergies in [0,1]")
    return args


def commands_for_object(model, data, adapter, *, yaw_follow_gain=0.0,
                        rotate_offsets_with_object=False,
                        pregrasp_offset=(-0.04, 0.0, 0.30),
                        grasp_offset=(-0.04, 0.0, 0.19)):
    object_xyz = data.xpos[adapter.object_body_id].copy()
    object_rotation = data.xmat[adapter.object_body_id].reshape(3, 3)
    object_yaw_rad = float(np.arctan2(object_rotation[1, 0], object_rotation[0, 0]))
    pregrasp_offset = np.asarray(pregrasp_offset, dtype=float)
    grasp_offset = np.asarray(grasp_offset, dtype=float)
    if rotate_offsets_with_object:
        rotate_xy = Rotation.from_euler("z", object_yaw_rad).as_matrix()
        pregrasp_offset = rotate_xy @ pregrasp_offset
        grasp_offset = rotate_xy @ grasp_offset
    pregrasp_xyz = object_xyz + pregrasp_offset
    grasp_xyz = object_xyz + grasp_offset
    lift_xyz = grasp_xyz + np.array([0.0, 0.0, 0.10])
    reference_q = solve_palm_ik(
        model, data.qpos.copy(), data.qpos[adapter.qpos_adr].copy(),
        grasp_xyz, adapter.site_id, adapter.qpos_adr, adapter.dof_adr,
        adapter.lower, adapter.upper, adapter.object_body_id, 0.003,
        check_path=False,
    )
    reference_data = mujoco.MjData(model)
    reference_data.qpos[:] = data.qpos
    reference_data.qpos[adapter.qpos_adr] = reference_q
    mujoco.mj_forward(model, reference_data)
    rotation = (Rotation.from_euler("z", np.deg2rad(-12) + yaw_follow_gain * object_yaw_rad).as_matrix()
                @ reference_data.site_xmat[adapter.site_id].reshape(3, 3))
    x, y, z, w = Rotation.from_matrix(rotation).as_quat()
    quaternion = (w, x, y, z)
    return [
        SubtaskCommand("approach", "open", tuple(pregrasp_xyz), quaternion),
        SubtaskCommand("grasp", "close", tuple(grasp_xyz), quaternion),
        SubtaskCommand("lift", "hold", tuple(lift_xyz), quaternion),
        SubtaskCommand("hold", "hold", tuple(lift_xyz), quaternion),
    ]


def settle_home(model, data, adapter):
    home_q = data.qpos[adapter.qpos_adr].copy()
    for _ in range(round(0.2 / model.opt.timestep)):
        for name in ("grasp", "curl", "thumb_base", "thumb_flex"):
            adapter.hand.set_synergy(name, 0.0)
        data.ctrl[adapter.arm_actuator_ids] = np.clip(
            home_q + data.qfrc_bias[adapter.dof_adr] / adapter.gain,
            model.actuator_ctrlrange[adapter.arm_actuator_ids, 0],
            model.actuator_ctrlrange[adapter.arm_actuator_ids, 1],
        )
        mujoco.mj_step(model, data)


def reset_object_pose(model, data, dx, dy, yaw_deg):
    """Reset home and apply a world-frame XY/yaw object perturbation."""
    object_id = model.body("target_object").id
    joint_id = int(model.body_jntadr[object_id])
    if (model.body_jntnum[object_id] != 1
            or model.jnt_type[joint_id] != mujoco.mjtJoint.mjJNT_FREE):
        raise ValueError("target_object must have one free joint")
    address = int(model.jnt_qposadr[joint_id])
    mujoco.mj_resetDataKeyframe(model, data, model.key("home").id)
    data.qpos[address:address + 2] += (dx, dy)
    original = data.qpos[address + 3:address + 7].copy()
    object_rotation = Rotation.from_euler("z", yaw_deg, degrees=True) * Rotation.from_quat(
        [original[1], original[2], original[3], original[0]]
    )
    x, y, z, w = object_rotation.as_quat()
    data.qpos[address + 3:address + 7] = (w, x, y, z)
    mujoco.mj_forward(model, data)
    return data.qpos[address:address + 7].copy()


def pack_episode(episode):
    observations = episode.observations
    archive = {
        "time_s": np.array([obs.time_s for obs in observations], dtype=np.float64),
        "phase_id": np.array([PHASE_IDS[p] for p in episode.sample_phases], dtype=np.uint8),
        "arm_qpos_rad": np.stack([obs.arm_qpos_rad for obs in observations]),
        "arm_qvel_rad_s": np.stack([obs.arm_qvel_rad_s for obs in observations]),
        "hand_joint_qpos_rad": np.stack([obs.hand_joint_qpos_rad for obs in observations]),
        "arm_control_target_rad": np.stack([obs.arm_control_target_rad for obs in observations]),
        "hand_control_target": np.stack([obs.hand_control_target for obs in observations]),
        "palm_pose_world": np.stack([obs.palm_pose_world for obs in observations]),
        "object_xyz_m_label": np.array([
            contact["object_xyz_m"] for contact in episode.sample_contacts
        ], dtype=np.float64),
        "object_lift_m_label": np.array([
            contact["object_lift_m"] for contact in episode.sample_contacts
        ], dtype=np.float64),
    }
    for label in ("thumb_contact", "finger_contact", "floor_contact",
                  "arm_object_contact"):
        archive[label + "_label"] = np.array([
            contact[label] for contact in episode.sample_contacts
        ], dtype=np.bool_)
    for key in CAMERAS:
        archive[key] = np.stack([obs.images[key] for obs in observations])
        archive[key.removesuffix("_rgb") + "_camera_to_world"] = np.array([
            obs.camera_metadata[key]["camera_to_world"] for obs in observations
        ], dtype=np.float64)
    return archive


def main():
    args = parse_args()
    output_dir = args.output_dir.resolve()
    if output_dir.exists() and any(output_dir.iterdir()):
        raise SystemExit(f"Output directory is not empty: {output_dir}")
    output_dir.mkdir(parents=True, exist_ok=True)

    model = mujoco.MjModel.from_xml_path(str(args.scene.resolve()))
    rng = np.random.default_rng(args.seed)
    hand_synergies = {"grasp": args.grasp, "curl": args.curl,
                     "thumb_base": args.thumb_base, "thumb_flex": args.thumb_flex}
    rows = []
    for episode_id in range(args.episodes):
        role = "fixed_baseline" if episode_id == 0 else "variation_probe"
        dx, dy, yaw = ((0.0, 0.0, 0.0) if episode_id == 0 else
                       (float(rng.uniform(-args.jitter_xy_m, args.jitter_xy_m)),
                        float(rng.uniform(-args.jitter_xy_m, args.jitter_xy_m)),
                        float(rng.uniform(-args.jitter_yaw_deg, args.jitter_yaw_deg))))
        episode_dir = output_dir / f"episode_{episode_id:03d}"
        episode_dir.mkdir()
        data = mujoco.MjData(model)
        initial_object_qpos = reset_object_pose(model, data, dx, dy, yaw)
        adapter = MujocoVLAAdapter(model, data, image_height=args.image_size,
                                   image_width=args.image_size)
        manifest = {
            "schema_version": 1,
            "role": role,
            "episode_id": episode_id,
            "seed": args.seed,
            "coordinate_frame": "world",
            "task_instruction": "Grasp the target object, lift it, and hold it for one second.",
            "scene": str(args.scene.resolve()),
            "mujoco_version": mujoco.__version__,
            "initial_object_offset_xy_m": [dx, dy],
            "initial_object_yaw_offset_deg": yaw,
            "initial_object_qpos_world_label": initial_object_qpos.tolist(),
            "rgb_keys_to_mujoco_cameras": CAMERAS,
            "phase_ids": PHASE_IDS,
            "capture_every_physics_steps": args.capture_every,
            "requested_hand_synergies": hand_synergies,
            "control_alignment": "Initial sample follows home settling; later samples follow the actuator target for their physics step",
            "object_fields_are_privileged_labels": True,
            "arm_joint_names": list(ARM_JOINTS),
            "hand_joint_names": list(adapter.hand_joint_names),
            "hand_actuator_names": list(adapter.hand_actuator_names),
        }
        row = {"episode_id": episode_id, "role": role, "dx_m": dx,
               "dy_m": dy, "yaw_deg": yaw, "status": "planning_failed",
               "success": False, "min_hold_lift_m": "", "opposing_contact_fraction": "",
               "arm_object_contact_steps": "", "sample_count": 0}
        execution_started = False
        try:
            settle_home(model, data, adapter)
            commands = commands_for_object(model, data, adapter)
            manifest["commands"] = [command.to_dict() for command in commands]
            execution_started = True
            result = adapter.execute_grasp_lift(
                commands, capture_every=args.capture_every,
                hand_synergies=hand_synergies,
            )
            archive = pack_episode(result)
            np.savez_compressed(episode_dir / "observations.npz", **archive)
            manifest["status"] = "completed"
            manifest["result"] = result.summary
            manifest["sample_count"] = len(result.observations)
            manifest["sample_time_range_s"] = [
                result.observations[0].time_s, result.observations[-1].time_s
            ]
            manifest["camera_metadata_first"] = result.observations[0].camera_metadata
            manifest["camera_metadata_last"] = result.observations[-1].camera_metadata
            row.update(status="completed", success=result.summary["grasp_lift_success"],
                       min_hold_lift_m=result.summary["min_object_lift_during_hold_m"],
                       opposing_contact_fraction=result.summary["opposing_contact_fraction_during_hold"],
                       arm_object_contact_steps=result.summary["arm_object_contact_steps"],
                       sample_count=len(result.observations))
        except (ValueError, RuntimeError) as exc:
            manifest["status"] = "execution_error" if execution_started else "planning_failed"
            manifest["error"] = str(exc)
            row["status"] = manifest["status"]
        finally:
            adapter.close()
        (episode_dir / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n",
                                                   encoding="utf-8")
        rows.append(row)
        print(f"episode {episode_id:03d}: {row['status']}, success={row['success']}", flush=True)

    with (output_dir / "episodes.csv").open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    varied = rows[1:]
    summary = {
        "scene": str(args.scene.resolve()),
        "seed": args.seed,
        "episodes": len(rows),
        "fixed_baseline_success": rows[0]["success"],
        "variation_episodes": len(varied),
        "variation_completed": sum(row["status"] == "completed" for row in varied),
        "variation_successes": sum(row["success"] for row in varied),
        "variation_success_rate_all_attempts": (
            sum(row["success"] for row in varied) / len(varied) if varied else None
        ),
        "jitter_xy_m": args.jitter_xy_m,
        "jitter_yaw_deg": args.jitter_yaw_deg,
        "image_size": args.image_size,
        "capture_every_physics_steps": args.capture_every,
        "hand_synergies": hand_synergies,
        "source": "scripted world-pose expert, not VLA or PPO",
    }
    (output_dir / "summary.json").write_text(json.dumps(summary, indent=2) + "\n",
                                             encoding="utf-8")
    print(json.dumps(summary, indent=2))
    return 0 if summary["fixed_baseline_success"] else 2


if __name__ == "__main__":
    raise SystemExit(main())
