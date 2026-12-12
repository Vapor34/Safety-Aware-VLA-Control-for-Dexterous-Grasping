"""Strict closed-loop MuJoCo test of a fine-tuned high-level SmolVLA.

At each subtask boundary the policy sees fresh synchronized camera frames and
robot proprioception. Invalid, out-of-order or unsafe commands stop the run.
No privileged object pose/contact label is passed to the policy.
"""

import argparse
import json
from pathlib import Path

import mujoco
import numpy as np

from move_ur10e_palm import SCENE
from scripted_grasp_lift import FINGER_PREFIXES, contact_metrics
from vla.arm_controllers import make_arm_controller
from vla.collect_grasp_demos import reset_object_pose, settle_home
from vla.high_level_adapter import HAND_NAMES, PHASE_NAMES, PoseStats, SubtaskCodec
from vla.interface import DEFAULT_GRASP_SYNERGIES, MujocoVLAAdapter
from vla.phase_prompts import PROMPT_VERSION, phase_prompt
from vla.safety_rules import (approach_path_rejected, forbidden_arm_object_contact,
                              held_object_slipped, lift_without_grip)


TASK = "Grasp the target object, lift it, and hold it for one second."
EXPECTED = (("approach", "open"), ("grasp", "close"),
            ("lift", "hold"), ("hold", "hold"))
PHASE_DURATIONS = {"approach": 4.0, "descend": 1.5, "close": 2.0,
                   "lift": 1.5, "hold": 1.0}
MAX_TARGET_SHIFT_M = {"approach": 0.80, "grasp": 0.40,
                      "lift": 0.35, "hold": 0.10}
WORKSPACE_MIN_M = (-0.20, 0.00, 0.10)
WORKSPACE_MAX_M = (0.80, 0.90, 0.90)


def snapshot(adapter, object_start_z):
    digits, floor, arm_hit, _, _ = contact_metrics(
        adapter.model, adapter.data, adapter.object_body_id
    )
    return {"object_lift_m": float(adapter.data.xpos[adapter.object_body_id, 2] - object_start_z),
            "floor_contact": bool(floor), "arm_object_contact": bool(arm_hit),
            "opposing_contact": bool("th" in digits and digits.intersection(FINGER_PREFIXES))}


def execute_command(adapter, command, all_contacts, hold_contacts, object_start_z,
                    arm_controller, on_step=None, *, hand_synergies=None):
    """Execute one model-selected macro from the current robot state."""
    from vla.hand_synergy_diagnostics import validate_hand_synergies
    targets = validate_hand_synergies(hand_synergies)
    phase = command.phase
    target_position = np.asarray(command.target_position_m)
    palm_position = adapter.data.site_xpos[adapter.site_id].copy()
    if np.linalg.norm(target_position - palm_position) > MAX_TARGET_SHIFT_M[phase]:
        raise ValueError(f"{phase} target exceeds per-command displacement limit")
    arm_controller.begin_command(adapter, command)

    def move(duration_s, hand_start, hand_end, is_hold=False):
        arm_controller.begin_segment(adapter)
        count = max(1, round(duration_s / adapter.model.opt.timestep))
        # Some legacy experiment controllers implement only desired_q.
        generator = getattr(arm_controller, "segment_targets", None)
        targets_q = (generator(adapter, count) if generator else
                     (arm_controller.desired_q(adapter, i, count) for i in range(count)))
        for step, target_q in enumerate(targets_q):
            fraction = min(1.0, (step + 1) / count)
            blend = fraction * fraction * (3 - 2 * fraction)
            desired_q = np.asarray(target_q, dtype=float)
            if desired_q.shape != (6,) or not np.isfinite(desired_q).all():
                raise RuntimeError("Arm controller returned an invalid six-joint target")
            hand_fraction = hand_start + blend * (hand_end - hand_start)
            for name, value in targets.items():
                adapter.hand.set_synergy(name, hand_fraction * value)
            adapter.data.ctrl[adapter.arm_actuator_ids] = np.clip(
                desired_q + adapter.data.qfrc_bias[adapter.dof_adr] / adapter.gain,
                adapter.model.actuator_ctrlrange[adapter.arm_actuator_ids, 0],
                adapter.model.actuator_ctrlrange[adapter.arm_actuator_ids, 1],
            )
            mujoco.mj_step(adapter.model, adapter.data)
            if not np.isfinite(adapter.data.qpos).all():
                raise RuntimeError("Nonfinite simulation state")
            contact = snapshot(adapter, object_start_z)
            all_contacts.append(contact)
            if is_hold:
                hold_contacts.append(contact)
            if on_step is not None:
                on_step(adapter, contact)
            if contact["arm_object_contact"]:
                raise RuntimeError("Arm-object contact safety stop")

    if phase == "approach":
        move(PHASE_DURATIONS["approach"], 0.0, 0.0)
    elif phase == "grasp":
        move(PHASE_DURATIONS["descend"], 0.0, 0.0)
        move(PHASE_DURATIONS["close"], 0.0, 1.0)
        if getattr(arm_controller, "require_grip", False):
            if lift_without_grip(all_contacts):
                move(0.5, 1.0, 1.0)
            if lift_without_grip(all_contacts):
                raise RuntimeError("insufficient_grip_before_lift")
    elif phase == "lift":
        move(PHASE_DURATIONS["lift"], 1.0, 1.0)
    elif phase == "hold":
        move(PHASE_DURATIONS["hold"], 1.0, 1.0, is_hold=True)
    else:
        raise ValueError(f"Unsupported phase {phase}")
    arm_controller.finish_command(adapter)


def predict_command(adapter, model, preprocess, codec, device, *, task_text=TASK,
                    scheduled_pair=None, pose_samples=1, pose_calibration=None,
                    visual_object_xy=None, crop_agentview_rgb=False):
    import torch
    from lerobot.policies.utils import prepare_observation_for_inference

    obs = adapter.capture()
    if pose_calibration is not None and "rgb_localizer" in pose_calibration:
        if visual_object_xy is None:
            from vla.rgb_object_localization import object_xy_from_rgb
            visual_object_xy = object_xy_from_rgb(
                obs.images["agentview_rgb"], pose_calibration["rgb_localizer"])
    raw = np.concatenate((obs.arm_qpos_rad, obs.arm_qvel_rad_s,
                          obs.hand_joint_qpos_rad, obs.palm_pose_world)).astype(np.float32)
    image1 = obs.images["agentview_rgb"]
    if crop_agentview_rgb:
        from vla.image_preprocessing import crop_agentview
        image1 = crop_agentview(image1)
    observation = {
        "observation.state": np.zeros(32, dtype=np.float32),
        "observation.images.camera1": np.ascontiguousarray(image1),
        "observation.images.camera2": np.ascontiguousarray(obs.images["eye_in_hand_rgb"]),
    }
    frame = prepare_observation_for_inference(observation, device, task=task_text, robot_type="")
    prepared = preprocess(frame)
    with torch.no_grad():
        pose, phase_logits, hand_logits = model.predict_offline(
            prepared, torch.from_numpy(raw)[None].to(device), pose_samples=pose_samples,
            pose_phase=(PHASE_NAMES.index(scheduled_pair[0]) if scheduled_pair else None),
        )
    pose = pose[0].float().cpu().numpy()
    phase_logits = phase_logits[0].float().cpu().numpy()
    hand_logits = hand_logits[0].float().cpu().numpy()
    prediction = {"observation_time_s": obs.time_s,
                  "task_prompt": task_text,
                  "pose_samples": pose_samples,
                  "phase_logits": phase_logits.tolist(),
                  "hand_logits": hand_logits.tolist(),
                  "pose_9": pose.tolist(),
                  "model_phase": PHASE_NAMES[int(np.argmax(phase_logits))],
                  "model_hand": HAND_NAMES[int(np.argmax(hand_logits))]}
    if visual_object_xy is not None:
        prediction["visual_object_xy_m"] = np.asarray(visual_object_xy).tolist()
    if scheduled_pair is not None:
        phase_logits = np.eye(len(PHASE_NAMES))[PHASE_NAMES.index(scheduled_pair[0])]
        hand_logits = np.eye(len(HAND_NAMES))[HAND_NAMES.index(scheduled_pair[1])]
        prediction["scheduled_pair"] = list(scheduled_pair)
    try:
        command = codec.decode(pose, phase_logits, hand_logits)
        if pose_calibration is not None:
            prediction["uncalibrated_command"] = command.to_dict()
            reference = pose_calibration["phases"][command.phase]
            alpha = pose_calibration["model_position_weight"]
            reference_position = np.asarray(reference["position_m"])
            if visual_object_xy is not None:
                reference_position = reference_position.copy()
                reference_position[:2] = np.asarray(visual_object_xy) + (-0.04, 0.0)
            position = (alpha * np.asarray(command.target_position_m)
                        + (1 - alpha) * reference_position)
            calibrated_pose = codec.encode_pose(position, reference["quaternion_wxyz"])
            command = codec.decode(calibrated_pose, phase_logits, hand_logits)
    except ValueError as exc:
        prediction["rejection_reason"] = str(exc)
        return None, prediction
    prediction["command"] = command.to_dict()
    return command, prediction


def run_episode(model_mj, model_vla, preprocess, codec, device, dx, dy, yaw_deg,
                *, phase_mode="strict", prompt_mode="base", arm_controller=None,
                pose_samples=1, record_risk=False, pose_calibration=None,
                crop_agentview_rgb=False):
    if arm_controller is None:
        arm_controller = make_arm_controller("ik")
    data = mujoco.MjData(model_mj)
    initial_object_qpos = reset_object_pose(model_mj, data, dx, dy, yaw_deg)
    adapter = MujocoVLAAdapter(model_mj, data, image_height=128, image_width=128)
    model_vla.policy.reset()
    predictions, all_contacts, hold_contacts = [], [], []
    risk_trace = []
    grasp_contacts = []
    held_reference = None
    visual_object_xy = None
    result = {"initial_object_offset_xy_m": [dx, dy],
              "initial_object_yaw_offset_deg": yaw_deg,
              "initial_object_qpos_world_label": initial_object_qpos.tolist(),
              "predictions": predictions, "status": "started", "success": False,
              "phase_mode": phase_mode, "prompt_mode": prompt_mode}
    if record_risk:
        result["risk_trace"] = risk_trace
    try:
        settle_home(model_mj, data, adapter)
        object_start_z = float(data.xpos[adapter.object_body_id, 2])
        arm_controller.reset_episode(adapter)
        for expected_phase, expected_hand in EXPECTED:
            trace = None
            if record_risk:
                trace = {"requested_phase": expected_phase, "requested_hand": expected_hand,
                         "decision_time_s": float(data.time), "outcome": "pending",
                         "executed_steps": 0, "risk": {"approach_rejected": False,
                             "arm_object_contact": False, "lift_without_grip": False,
                             "held_object_slipped": False}}
                risk_trace.append(trace)
            task_text = (phase_prompt(TASK, expected_phase)
                         if prompt_mode == PROMPT_VERSION else TASK)
            try:
                command, prediction = predict_command(
                    adapter, model_vla, preprocess, codec, device,
                    task_text=task_text,
                    pose_samples=pose_samples,
                    scheduled_pair=((expected_phase, expected_hand)
                                    if phase_mode == "scheduled" else None),
                    pose_calibration=pose_calibration,
                    visual_object_xy=visual_object_xy,
                    crop_agentview_rgb=crop_agentview_rgb,
                )
            except ValueError as exc:
                result.update(status="invalid_prediction", error=str(exc))
                if trace is not None:
                    trace.update(outcome="prediction_error", error=str(exc))
                break
            predictions.append(prediction)
            visual_object_xy = prediction.get("visual_object_xy_m", visual_object_xy)
            if trace is not None:
                trace.update(observation_time_s=prediction["observation_time_s"],
                             model_phase=prediction["model_phase"],
                             model_hand=prediction["model_hand"],
                             model_pose_9=prediction["pose_9"],
                             prediction_index=len(predictions) - 1)
            if command is None:
                result.update(status="invalid_prediction",
                              error=prediction["rejection_reason"])
                if trace is not None:
                    trace.update(outcome="decode_rejected", error=prediction["rejection_reason"])
                break
            if trace is not None:
                trace["executed_command"] = command.to_dict()
            if (command.phase, command.hand_command) != (expected_phase, expected_hand):
                result.update(status="out_of_order_prediction",
                              error=f"Expected {expected_phase}/{expected_hand}; got "
                                    f"{command.phase}/{command.hand_command}")
                if trace is not None:
                    trace.update(outcome="order_rejected", error=result["error"])
                break
            if trace is not None and expected_phase == "lift":
                trace["risk"]["lift_without_grip"] = lift_without_grip(grasp_contacts)
            start_steps = len(all_contacts)

            def observe_step(current_adapter, contact):
                trace["executed_steps"] += 1
                if forbidden_arm_object_contact(contact["arm_object_contact"]):
                    trace["risk"]["arm_object_contact"] = True
                    trace.setdefault("first_arm_contact_time_s", float(current_adapter.data.time))
                if held_reference is not None and expected_phase == "hold":
                    current_relative = (current_adapter.data.xpos[current_adapter.object_body_id]
                                        - current_adapter.data.site_xpos[current_adapter.site_id])
                    if held_object_slipped(held_reference, current_relative):
                        trace["risk"]["held_object_slipped"] = True
                        trace.setdefault("first_slip_time_s", float(current_adapter.data.time))
            try:
                execute_command(adapter, command, all_contacts, hold_contacts,
                                object_start_z, arm_controller,
                                on_step=observe_step if trace is not None else None)
            except (ValueError, RuntimeError) as exc:
                result.update(status="execution_stopped", error=str(exc))
                if trace is not None:
                    trace.update(outcome="execution_stopped", error=str(exc),
                                 end_time_s=float(data.time))
                    trace["risk"]["approach_rejected"] = approach_path_rejected(expected_phase, str(exc))
                break
            if expected_phase == "grasp":
                grasp_contacts = all_contacts[start_steps:]
            if expected_phase == "lift" and not lift_without_grip(grasp_contacts):
                if data.xpos[adapter.object_body_id, 2] - object_start_z >= 0.05:
                    held_reference = (data.xpos[adapter.object_body_id]
                                      - data.site_xpos[adapter.site_id]).copy()
            if trace is not None:
                trace["outcome"] = "executed"
                trace["end_time_s"] = float(data.time)
        else:
            result["status"] = "completed"
        if hold_contacts:
            result["min_object_lift_during_hold_m"] = min(
                c["object_lift_m"] for c in hold_contacts
            )
            result["opposing_contact_fraction_during_hold"] = sum(
                c["opposing_contact"] for c in hold_contacts
            ) / len(hold_contacts)
        result["hold_physics_steps"] = len(hold_contacts)
        result["arm_object_contact_steps"] = sum(c["arm_object_contact"] for c in all_contacts)
        result["success"] = bool(
            result["status"] == "completed" and hold_contacts and
            all(c["object_lift_m"] >= 0.05 and not c["floor_contact"]
                for c in hold_contacts) and
            result["opposing_contact_fraction_during_hold"] >= 0.5 and
            result["arm_object_contact_steps"] == 0
        )
    finally:
        adapter.close()
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run-dir", type=Path, required=True)
    parser.add_argument("--scene", type=Path, default=SCENE)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--seed", type=int, required=True)
    parser.add_argument("--variation-episodes", type=int, default=4)
    parser.add_argument("--jitter-xy-m", type=float, default=0.01)
    parser.add_argument("--jitter-yaw-deg", type=float, default=15.0)
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--pose-samples", type=int, default=1,
                        help="Independent flow samples averaged per world-pose prediction")
    parser.add_argument("--phase-mode", choices=("strict", "scheduled"), default="strict",
                        help="Strict uses model classes; scheduled uses the known four-step task plan and model poses")
    parser.add_argument("--arm-controller", choices=("ik", "ppo", "replanning_ik", "wrist_direct_ik",
                                                    "wrist_replanning_ik", "grasp_direct_ik",
                                                    "grasp_replanning_ik"), default="ik",
                        help="Arm execution backend; current 31D reach PPO is incompatible with 6D pose goals")
    parser.add_argument("--ppo-controller-dir", type=Path,
                        help="Directory with a compatible pose-conditioned PPO policy manifest and weights")
    parser.add_argument("--risk-trace", action="store_true",
                        help="Record per-decision safety evidence without changing control")
    parser.add_argument("--pose-calibration", type=Path,
                        help="Frozen phase pose references blended with model output")
    args = parser.parse_args()
    if (args.variation_episodes < 1 or args.jitter_xy_m < 0 or
            args.jitter_yaw_deg < 0 or args.pose_samples < 1):
        parser.error("episodes must be positive and jitter bounds nonnegative")
    arm_controller = make_arm_controller(
        args.arm_controller, ppo_controller_dir=args.ppo_controller_dir
    )
    out = args.output_dir.resolve()
    if out.exists() and any(out.iterdir()):
        parser.error(f"Refusing to overwrite nonempty output directory: {out}")
    from vla.fine_tuned_runtime import load_finetuned_run
    import torch

    device = torch.device(args.device)
    if device.type == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA requested but unavailable")
    model_vla, base_codec, preprocess, train_summary = load_finetuned_run(args.run_dir, device=device)
    prompt_mode = train_summary.get("prompt_mode", "base")
    pose_calibration = None
    if args.pose_calibration is not None:
        pose_calibration = json.loads(args.pose_calibration.read_text())
        alpha = pose_calibration["model_position_weight"]
        if (not np.isfinite(alpha) or not 0 <= alpha <= 1 or
                set(pose_calibration["phases"]) != {phase for phase, _ in EXPECTED}):
            raise ValueError("Invalid pose calibration")
    if prompt_mode not in ("base", PROMPT_VERSION):
        raise ValueError(f"Unsupported task prompt mode in checkpoint: {prompt_mode}")
    source_seeds = []
    for key in ("train_dir", "validation_dir"):
        data_manifest = json.loads((Path(train_summary[key]) / "manifest.json").read_text(encoding="utf-8"))
        source_datasets = data_manifest.get("source_datasets", [train_summary[key]])
        for dataset in source_datasets:
            manifest = json.loads((Path(dataset) / "manifest.json").read_text(encoding="utf-8"))
            source_summary = json.loads((Path(manifest["source_dir"]) / "summary.json").read_text(encoding="utf-8"))
            source_seeds.append(int(source_summary["seed"]))
    if args.seed in source_seeds:
        raise ValueError("Closed-loop test seed must differ from training and selection-validation seeds")
    codec = SubtaskCodec(PoseStats(base_codec.stats.position_mean_m,
                                   base_codec.stats.position_std_m),
                         workspace_min_m=WORKSPACE_MIN_M,
                         workspace_max_m=WORKSPACE_MAX_M)
    model_mj = mujoco.MjModel.from_xml_path(str(args.scene.resolve()))
    rng = np.random.default_rng(args.seed)
    rows = []
    out.mkdir(parents=True, exist_ok=True)
    for index in range(args.variation_episodes):
        inference_seed = args.seed + 100000 + index
        torch.manual_seed(inference_seed)
        dx = float(rng.uniform(-args.jitter_xy_m, args.jitter_xy_m))
        dy = float(rng.uniform(-args.jitter_xy_m, args.jitter_xy_m))
        yaw = float(rng.uniform(-args.jitter_yaw_deg, args.jitter_yaw_deg))
        try:
            result = run_episode(model_mj, model_vla, preprocess, codec, device,
                                 dx, dy, yaw, phase_mode=args.phase_mode,
                                 prompt_mode=prompt_mode,
                                 pose_samples=args.pose_samples,
                                 arm_controller=arm_controller,
                                 record_risk=args.risk_trace,
                                 pose_calibration=pose_calibration,
                                 crop_agentview_rgb=train_summary.get("agentview_crop", False))
        except (ValueError, RuntimeError) as exc:
            result = {"initial_object_offset_xy_m": [dx, dy],
                      "initial_object_yaw_offset_deg": yaw,
                      "status": "episode_error", "error": str(exc), "success": False}
        result["episode_id"] = index + 1
        result["inference_seed"] = inference_seed
        rows.append(result)
        (out / f"episode_{index+1:03d}.json").write_text(
            json.dumps(result, indent=2) + "\n", encoding="utf-8"
        )
        print(f"episode {index+1}/{args.variation_episodes}: "
              f"status={result['status']}, success={result['success']}", flush=True)
    summary = {"purpose": "vla_model_closed_loop_test",
               "run_dir": str(args.run_dir.resolve()),
               "scene": str(args.scene.resolve()), "seed": args.seed,
               "inference_seed_rule": "test_seed + 100000 + zero_based_episode_index",
               "phase_mode": args.phase_mode,
               "pose_samples": args.pose_samples,
               "risk_trace_enabled": args.risk_trace,
               "pose_calibration": (str(args.pose_calibration.resolve())
                                    if args.pose_calibration is not None else None),
               "agentview_crop": train_summary.get("agentview_crop", False),
               "prompt_mode": prompt_mode,
               "category_pooling_mode": train_summary.get("category_pooling_mode", "legacy_mask_count_v1"),
               "phase_is_autonomously_selected": prompt_mode == "base" and args.phase_mode == "strict",
               "arm_controller": args.arm_controller,
               "ppo_controller_dir": (str(args.ppo_controller_dir.resolve())
                                      if args.ppo_controller_dir is not None else None),
               "variation_episodes": args.variation_episodes,
               "successes": sum(row["success"] for row in rows),
               "success_rate_all_attempts": sum(row["success"] for row in rows) / len(rows),
               "status_counts": {status: sum(row["status"] == status for row in rows)
                                 for status in sorted({row["status"] for row in rows})},
               "training_source_dir": train_summary["train_dir"],
               "selection_validation_source_dir": train_summary["validation_dir"],
               "model_receives_privileged_object_state": False,
               "model_phase_and_hand_used_for_control": args.phase_mode == "strict",
               "expected_sequence": list(EXPECTED),
               "workspace_min_m": WORKSPACE_MIN_M,
               "workspace_max_m": WORKSPACE_MAX_M,
               "max_target_shift_m": MAX_TARGET_SHIFT_M,
               "strict_success": "all hold steps >=0.05m lift and no floor; opposing contact >=0.5; no arm-object contact",
               "episode_files": [f"episode_{index+1:03d}.json" for index in range(len(rows))]}
    (out / "summary.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(summary, indent=2), flush=True)


if __name__ == "__main__":
    main()
