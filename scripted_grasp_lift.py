"""Scripted, measurable grasp-and-lift probe for the mounted Shadow Hand.

This is a control baseline, not reinforcement learning. Run from STAMAN_JW:
    ../.venv312/bin/python scripted_grasp_lift.py --output-dir rl/runs/scripted_grasp_lift/probe_01
"""

import argparse
import csv
import json
import os
import time
from pathlib import Path

import mujoco
import numpy as np
from scipy.spatial.transform import Rotation

from core.hand_control import HandControl
from move_ur10e_palm import (ARM_ACTUATORS, ARM_JOINTS, SCENE, path_collision,
                             solve_palm_ik, solve_palm_pose_ik)


PALM_SITE = "hand_lh_palm_center"
OBJECT_BODY = "target_object"
FINGER_PREFIXES = ("ff", "mf", "rf", "lf")


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--scene", type=Path, default=SCENE)
    parser.add_argument("--object-body", default=OBJECT_BODY)
    parser.add_argument("--pregrasp-offset", type=float, nargs=3, default=(-0.04, 0.0, 0.30),
                        metavar=("X", "Y", "Z"), help="Palm site offset from object body, metres")
    parser.add_argument("--grasp-offset", type=float, nargs=3, default=(-0.04, 0.0, 0.19),
                        metavar=("X", "Y", "Z"), help="Palm site offset during finger closure, metres")
    parser.add_argument("--lift-height", type=float, default=0.10)
    parser.add_argument("--approach-seconds", type=float, default=4.0)
    parser.add_argument("--descend-seconds", type=float, default=1.5)
    parser.add_argument("--close-seconds", type=float, default=2.0)
    parser.add_argument("--lift-seconds", type=float, default=1.5)
    parser.add_argument("--hold-seconds", type=float, default=0.5)
    parser.add_argument("--grasp", type=float, default=0.8)
    parser.add_argument("--curl", type=float, default=0.8)
    parser.add_argument("--thumb-base", type=float, default=0.6)
    parser.add_argument("--thumb-flex", type=float, default=0.8)
    parser.add_argument("--wrist3-angle", type=float, default=0.0,
                        help="UR10e wrist_3 joint angle used at each scripted waypoint, radians")
    parser.add_argument("--pose-offset-deg", type=float, nargs=3, default=None,
                        metavar=("RX", "RY", "RZ"),
                        help="Enable 6D IK; world XYZ rotation in degrees relative to the default grasp pose")
    parser.add_argument("--min-lift", type=float, default=0.05,
                        help="Required sustained object rise for success, metres")
    parser.add_argument("--sample-every", type=int, default=10, help="Physics steps between CSV rows")
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--viewer", action="store_true")
    parser.add_argument("--debug-contacts", action="store_true",
                        help="Print object contacts at the end of each motion phase")
    parser.add_argument("--slowdown", type=float, default=1.0,
                        help="Viewer wall-clock seconds per simulated second")
    args = parser.parse_args()
    if (any(v <= 0 for v in (args.lift_height, args.approach_seconds,
                            args.descend_seconds, args.close_seconds,
                            args.lift_seconds, args.hold_seconds, args.min_lift,
                            args.slowdown)) or args.sample_every < 1):
        parser.error("durations, heights, slowdown, and sample-every must be positive")
    if any(not np.all(np.isfinite(v)) for v in (args.pregrasp_offset, args.grasp_offset)):
        parser.error("offsets must be finite")
    if any(not 0 <= v <= 1 for v in (args.grasp, args.curl, args.thumb_base, args.thumb_flex)):
        parser.error("hand synergy targets must lie in [0, 1]")
    if not np.isfinite(args.wrist3_angle):
        parser.error("wrist3-angle must be finite")
    if args.pose_offset_deg is not None:
        if not np.all(np.isfinite(args.pose_offset_deg)):
            parser.error("pose-offset-deg must be finite")
        if args.wrist3_angle != 0.0:
            parser.error("pose-offset-deg and wrist3-angle cannot be combined")
    if args.viewer and not os.environ.get("DISPLAY"):
        parser.error("--viewer needs a graphical DISPLAY, for example DISPLAY=:3")
    return args


def contact_metrics(model, data, object_body_id):
    digits = set()
    floor_contact = False
    arm_object_contact = False
    max_normal_force = 0.0
    max_penetration = 0.0
    force = np.zeros(6)
    for i in range(data.ncon):
        contact = data.contact[i]
        body1 = int(model.geom_bodyid[contact.geom1])
        body2 = int(model.geom_bodyid[contact.geom2])
        if object_body_id not in (body1, body2):
            continue
        other = body2 if body1 == object_body_id else body1
        if other == 0:
            floor_contact = True
            continue
        body_name = mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_BODY, other) or ""
        if body_name.startswith("hand_lh_"):
            short_name = body_name[len("hand_lh_"):]
            for digit in (*FINGER_PREFIXES, "th"):
                if short_name.startswith(digit):
                    digits.add(digit)
                    break
            mujoco.mj_contactForce(model, data, i, force)
            max_normal_force = max(max_normal_force, abs(float(force[0])))
            max_penetration = max(max_penetration, -float(contact.dist))
        else:
            arm_object_contact = True
    return digits, floor_contact, arm_object_contact, max_normal_force, max_penetration


def run(args):
    output_dir = args.output_dir.resolve()
    if output_dir.exists() and any(output_dir.iterdir()):
        raise SystemExit(f"Output directory is not empty: {output_dir}")

    model = mujoco.MjModel.from_xml_path(str(args.scene.resolve()))
    data = mujoco.MjData(model)
    object_body_id = model.body(args.object_body).id
    palm_site_id = model.site(PALM_SITE).id
    joint_ids = np.array([model.joint(name).id for name in ARM_JOINTS])
    qpos_adr = model.jnt_qposadr[joint_ids]
    dof_adr = model.jnt_dofadr[joint_ids]
    actuator_ids = np.array([model.actuator(name).id for name in ARM_ACTUATORS])
    gain = model.actuator_gainprm[actuator_ids, 0]
    lower = np.maximum(model.jnt_range[joint_ids, 0],
                       model.actuator_ctrlrange[actuator_ids, 0])
    upper = np.minimum(model.jnt_range[joint_ids, 1],
                       model.actuator_ctrlrange[actuator_ids, 1])
    if not lower[-1] <= args.wrist3_angle <= upper[-1]:
        raise ValueError("wrist3-angle is outside the actuator and joint range")
    hand = HandControl(model, data)
    mujoco.mj_resetDataKeyframe(model, data, model.key("home").id)
    mujoco.mj_forward(model, data)
    home_q = data.qpos[qpos_adr].copy()
    rows = []
    viewer = None
    viewer_start_wall = None
    step_index = 0
    object_start = None

    def physics_step(target_q, hand_fraction, phase):
        nonlocal step_index
        for name, value in (("grasp", args.grasp), ("curl", args.curl),
                            ("thumb_base", args.thumb_base), ("thumb_flex", args.thumb_flex)):
            hand.set_synergy(name, hand_fraction * value)
        data.ctrl[actuator_ids] = np.clip(
            target_q + data.qfrc_bias[dof_adr] / gain,
            model.actuator_ctrlrange[actuator_ids, 0],
            model.actuator_ctrlrange[actuator_ids, 1],
        )
        if viewer is None:
            mujoco.mj_step(model, data)
        else:
            if not viewer.is_running():
                raise RuntimeError("Viewer closed before scripted motion finished")
            with viewer.lock():
                mujoco.mj_step(model, data)
            if step_index % max(1, round(1 / (30 * model.opt.timestep))) == 0:
                viewer.sync()
                time.sleep(max(0.0, viewer_start_wall + data.time * args.slowdown
                               - time.monotonic()))
        step_index += 1
        if object_start is not None and (step_index % args.sample_every == 0 or phase == "hold"):
            digits, floor, arm_hit, force, penetration = contact_metrics(model, data, object_body_id)
            palm = data.site_xpos[palm_site_id]
            obj = data.xpos[object_body_id]
            rows.append({
                "sim_time_s": float(data.time), "phase": phase,
                "palm_x_m": float(palm[0]), "palm_y_m": float(palm[1]),
                "palm_z_m": float(palm[2]),
                "object_x_m": float(obj[0]), "object_y_m": float(obj[1]),
                "object_z_m": float(obj[2]),
                "object_lift_m": float(obj[2] - object_start[2]),
                "digit_contacts": ",".join(sorted(digits)),
                "thumb_contact": "th" in digits,
                "finger_contact": bool(digits.intersection(FINGER_PREFIXES)),
                "floor_contact": floor,
                "arm_object_contact": arm_hit,
                "max_hand_normal_force_n": force,
                "max_hand_penetration_m": penetration,
            })

    def move(phase, target_q, seconds, hand_start, hand_end):
        start_q = data.qpos[qpos_adr].copy()
        count = max(1, round(seconds / model.opt.timestep))
        for i in range(count):
            fraction = (i + 1) / count
            blend = fraction * fraction * (3 - 2 * fraction)
            physics_step(start_q + blend * (target_q - start_q),
                         hand_start + blend * (hand_end - hand_start), phase)
        if args.debug_contacts:
            details = []
            force = np.zeros(6)
            for contact_id in range(data.ncon):
                contact = data.contact[contact_id]
                body1 = int(model.geom_bodyid[contact.geom1])
                body2 = int(model.geom_bodyid[contact.geom2])
                if object_body_id not in (body1, body2):
                    continue
                other = body2 if body1 == object_body_id else body1
                other_name = mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_BODY, other)
                mujoco.mj_contactForce(model, data, contact_id, force)
                details.append({
                    "other": other_name or "world", "position": contact.pos.round(3).tolist(),
                    "normal": contact.frame[:3].round(3).tolist(),
                    "force_n": round(float(force[0]), 2),
                })
            print(phase, "object xyz", data.xpos[object_body_id].round(3),
                  "contacts", details, flush=True)

    try:
        if args.viewer:
            from mujoco import viewer as mujoco_viewer
            viewer = mujoco_viewer.launch_passive(model, data)
            viewer_start_wall = time.monotonic()
        for _ in range(round(0.2 / model.opt.timestep)):
            physics_step(home_q, 0.0, "settle")
        object_start = data.xpos[object_body_id].copy()
        initial_qpos = data.qpos.copy()
        pregrasp_goal = object_start + np.asarray(args.pregrasp_offset)
        grasp_goal = object_start + np.asarray(args.grasp_offset)
        lift_goal = grasp_goal + np.array([0.0, 0.0, args.lift_height])
        if args.pose_offset_deg is None:
            pregrasp_q = solve_palm_ik(
                model, initial_qpos, data.qpos[qpos_adr].copy(), pregrasp_goal,
                palm_site_id, qpos_adr, dof_adr, lower, upper, object_body_id, 0.003,
            )
            grasp_q = solve_palm_ik(
                model, initial_qpos, pregrasp_q, grasp_goal,
                palm_site_id, qpos_adr, dof_adr, lower, upper, object_body_id, 0.003,
                check_path=False,
            )
            lift_q = solve_palm_ik(
                model, initial_qpos, grasp_q, lift_goal,
                palm_site_id, qpos_adr, dof_adr, lower, upper, object_body_id, 0.003,
                check_path=False,
            )
            for waypoint in (pregrasp_q, grasp_q, lift_q):
                waypoint[-1] = args.wrist3_angle
        else:
            # Build a reproducible orientation reference from the existing XYZ
            # grasp waypoint; then hold that orientation through all phases.
            reference_q = solve_palm_ik(
                model, initial_qpos, data.qpos[qpos_adr].copy(), grasp_goal,
                palm_site_id, qpos_adr, dof_adr, lower, upper, object_body_id,
                0.003, check_path=False,
            )
            reference_data = mujoco.MjData(model)
            reference_data.qpos[:] = initial_qpos
            reference_data.qpos[qpos_adr] = reference_q
            mujoco.mj_forward(model, reference_data)
            reference_rotation = reference_data.site_xmat[palm_site_id].reshape(3, 3)
            desired_rotation = (Rotation.from_euler("xyz", args.pose_offset_deg,
                                                   degrees=True).as_matrix()
                                @ reference_rotation)

            def pose_waypoint(start_q, position, check_path):
                return solve_palm_pose_ik(
                    model, initial_qpos, start_q, position, desired_rotation,
                    palm_site_id, qpos_adr, dof_adr, lower, upper, object_body_id,
                    check_path=check_path,
                )

            pregrasp_q = pose_waypoint(data.qpos[qpos_adr].copy(), pregrasp_goal, True)
            grasp_q = pose_waypoint(pregrasp_q, grasp_goal, False)
            lift_q = pose_waypoint(grasp_q, lift_goal, False)
        pregrasp_check = mujoco.MjData(model)
        pregrasp_hit = path_collision(
            model, pregrasp_check, initial_qpos, data.qpos[qpos_adr].copy(),
            pregrasp_q, qpos_adr, object_body_id,
        )
        if pregrasp_hit:
            raise RuntimeError(f"Pregrasp path after wrist adjustment is unsafe: {pregrasp_hit}")
        print("Object start:", object_start, "pregrasp:", pregrasp_goal,
              "grasp:", grasp_goal, "lift:", lift_goal, flush=True)
        move("approach", pregrasp_q, args.approach_seconds, 0.0, 0.0)
        move("descend", grasp_q, args.descend_seconds, 0.0, 0.0)
        move("close", grasp_q, args.close_seconds, 0.0, 1.0)
        move("lift", lift_q, args.lift_seconds, 1.0, 1.0)
        move("hold", lift_q, args.hold_seconds, 1.0, 1.0)
    finally:
        if viewer is not None:
            viewer.close()
            time.sleep(1.0)

    hold_rows = [row for row in rows if row["phase"] == "hold"]
    min_hold_lift = min((row["object_lift_m"] for row in hold_rows), default=None)
    floor_contact_fraction = (sum(row["floor_contact"] for row in hold_rows)
                              / len(hold_rows)) if hold_rows else None
    sustained_lift = bool(hold_rows) and all(
        row["object_lift_m"] >= args.min_lift and not row["floor_contact"]
        for row in hold_rows
    )
    opposing_contact_fraction = (sum(
        row["thumb_contact"] and row["finger_contact"] for row in hold_rows
    ) / len(hold_rows)) if hold_rows else 0.0
    summary = {
        "scene": str(args.scene.resolve()),
        "object_body": args.object_body,
        "object_start_xyz_m": object_start.tolist(),
        "pregrasp_goal_xyz_m": pregrasp_goal.tolist(),
        "grasp_goal_xyz_m": grasp_goal.tolist(),
        "lift_goal_xyz_m": lift_goal.tolist(),
        "max_object_lift_m": max(row["object_lift_m"] for row in rows),
        "final_object_lift_m": rows[-1]["object_lift_m"],
        "min_object_lift_during_hold_m": min_hold_lift,
        "floor_contact_fraction_during_hold": floor_contact_fraction,
        "hold_physics_steps": len(hold_rows),
        "sustained_lift": sustained_lift,
        "opposing_contact_fraction_during_hold": opposing_contact_fraction,
        "grasp_lift_success": sustained_lift and opposing_contact_fraction >= 0.5,
        "max_hand_normal_force_n": max(row["max_hand_normal_force_n"] for row in rows),
        "max_hand_penetration_m": max(row["max_hand_penetration_m"] for row in rows),
        "arm_object_contact_steps_sampled": sum(row["arm_object_contact"] for row in rows),
        "configuration": {
            "pregrasp_offset_m": args.pregrasp_offset,
            "grasp_offset_m": args.grasp_offset,
            "lift_height_m": args.lift_height,
            "min_lift_m": args.min_lift,
            "phase_seconds": {
                "approach": args.approach_seconds,
                "descend": args.descend_seconds,
                "close": args.close_seconds,
                "lift": args.lift_seconds,
                "hold": args.hold_seconds,
            },
            "wrist3_angle_rad": args.wrist3_angle,
            "pose_offset_deg": args.pose_offset_deg,
            "hand_synergies": {name: getattr(args, name) for name in
                               ("grasp", "curl", "thumb_base", "thumb_flex")},
        },
    }
    output_dir.mkdir(parents=True, exist_ok=True)
    with (output_dir / "trajectory.csv").open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    (output_dir / "summary.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(summary, indent=2))
    print(f"Saved trajectory and summary to {output_dir}")
    return 0 if summary["grasp_lift_success"] else 2


if __name__ == "__main__":
    raise SystemExit(run(parse_args()))
