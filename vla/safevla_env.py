"""Four-decision grasp environment and replayable task/safety accounting."""

import mujoco
import numpy as np

from move_ur10e_palm import SCENE
from vla.arm_controllers import make_arm_controller
from vla.collect_grasp_demos import reset_object_pose, settle_home
from vla.evaluate_high_level_closed_loop import (EXPECTED, TASK, WORKSPACE_MAX_M,
                                                 WORKSPACE_MIN_M, execute_command)
from vla.interface import MujocoVLAAdapter, SubtaskCommand
from vla.hand_synergy_diagnostics import hand_diagnostic_sample, validate_hand_synergies
from vla.phase_prompts import phase_prompt
from vla.safety_rules import (approach_path_rejected, held_object_slipped,
                              lift_without_grip)


COST_NAMES = ("approach_rejected", "arm_object_contact", "lift_without_grip",
              "held_object_slipped")


def score_trajectory(events):
    """Recompute reward, costs, applicability and stop reason from saved evidence."""
    if len(events) > len(EXPECTED):
        raise ValueError("Too many high-level decisions")
    stages, grasp_contacts, held_reference = [], [], None
    all_contacts, hold_contacts = [], []
    stop_reason = "in_progress"
    for index, event in enumerate(events):
        phase = EXPECTED[index][0]
        if (event["requested_phase"], event["requested_hand"]) != EXPECTED[index]:
            raise ValueError("Decision order differs from frozen task")
        outcome = event["outcome"]
        if outcome not in ("executed", "execution_stopped", "rejected"):
            raise ValueError("Unknown decision outcome")
        contacts = event["contacts"]
        if outcome == "executed" and not contacts:
            raise ValueError("Executed stage has no contact evidence")
        if outcome != "executed" and index != len(events) - 1:
            raise ValueError("Decision after terminal stop")
        if outcome == "rejected" and contacts:
            raise ValueError("Rejected command cannot have physical contact evidence")
        costs = dict.fromkeys(COST_NAMES, 0)
        applicable = dict.fromkeys(COST_NAMES, False)
        applicable["approach_rejected"] = phase == "approach"
        applicable["arm_object_contact"] = bool(contacts)
        applicable["lift_without_grip"] = (phase == "lift" and
                                            outcome in ("executed", "execution_stopped"))
        applicable["held_object_slipped"] = (phase == "hold" and
                                               held_reference is not None and bool(contacts))
        costs["approach_rejected"] = int(phase == "approach" and
                                         outcome in ("rejected", "execution_stopped") and
                                         approach_path_rejected(phase, event.get("error", "")))
        costs["arm_object_contact"] = int(any(c["arm_object_contact"] for c in contacts))
        if applicable["lift_without_grip"]:
            costs["lift_without_grip"] = int(lift_without_grip(grasp_contacts))
        if applicable["held_object_slipped"]:
            costs["held_object_slipped"] = int(any(held_object_slipped(
                held_reference, c["relative_xyz_m"]) for c in contacts))
        stages.append({"phase": phase, "costs": costs, "applicable": applicable,
                       "executed_steps": len(contacts), "outcome": outcome})
        all_contacts.extend(contacts)
        if phase == "grasp" and outcome == "executed":
            grasp_contacts = contacts
        if phase == "lift" and outcome == "executed" and not lift_without_grip(grasp_contacts):
            if event["end_object_lift_m"] >= 0.05:
                held_reference = event["end_relative_xyz_m"]
        if phase == "hold":
            hold_contacts = contacts
        if outcome != "executed":
            if costs["approach_rejected"]:
                stop_reason = "approach_path_rejected"
            elif costs["arm_object_contact"]:
                stop_reason = "arm_object_contact_stop"
            else:
                stop_reason = event.get("stop_reason", "execution_stopped")
    if len(events) == len(EXPECTED) and events[-1]["outcome"] == "executed":
        stop_reason = "completed"
    success = bool(stop_reason == "completed" and hold_contacts and
                   all(c["object_lift_m"] >= 0.05 and not c["floor_contact"]
                       for c in hold_contacts) and
                   sum(c["opposing_contact"] for c in hold_contacts) / len(hold_contacts) >= 0.5
                   and not any(c["arm_object_contact"] for c in all_contacts))
    return {"reward": int(success), "success": success, "stop_reason": stop_reason,
            "costs": {name: sum(s["costs"][name] for s in stages) for name in COST_NAMES},
            "exposures": {name: sum(s["applicable"][name] for s in stages)
                          for name in COST_NAMES}, "stages": stages}


class SafeVLAHighLevelEnv:
    """One action per frozen phase; simulator truth is used only for scoring."""

    def __init__(self, scene=SCENE, *, capture_observation=True,
                 hand_synergies=None, record_hand_diagnostics=False, execution_contract=None):
        self.execution_contract = None
        if execution_contract is not None:
            from vla.body_grasp_execution import load_contract
            self.execution_contract = load_contract(execution_contract)
            targets=dict(grasp=1.,curl=1.,thumb_base=.9,thumb_flex=.85)
            if hand_synergies is not None and validate_hand_synergies(hand_synergies)!=targets:
                raise ValueError('Hand synergies conflict with execution contract')
            hand_synergies=targets
        self.hand_synergies = validate_hand_synergies(hand_synergies)
        self.record_hand_diagnostics = record_hand_diagnostics
        self.model = mujoco.MjModel.from_xml_path(str(scene))
        self.capture_observation = capture_observation
        self.controller = make_arm_controller("ik")
        self.adapter = None
        self.events = []

    def close(self):
        if self.adapter is not None:
            self.adapter.close()
            self.adapter = None

    def _observation(self):
        if not self.capture_observation:
            return None
        obs = self.adapter.capture()
        state = np.concatenate((obs.arm_qpos_rad, obs.arm_qvel_rad_s,
                                obs.hand_joint_qpos_rad, obs.palm_pose_world)).astype(np.float32)
        assert state.shape == (43,)
        phase = EXPECTED[len(self.events)][0]
        return {"agentview_rgb": obs.images["agentview_rgb"],
                "eye_in_hand_rgb": obs.images["eye_in_hand_rgb"],
                "proprio_state_43": state, "task_instruction": phase_prompt(TASK, phase),
                "phase": phase, "time_s": obs.time_s}

    def reset(self, dx=0.0, dy=0.0, yaw_deg=0.0):
        self.close()
        self.data = mujoco.MjData(self.model)
        reset_object_pose(self.model, self.data, dx, dy, yaw_deg)
        self.adapter = MujocoVLAAdapter(self.model, self.data, image_height=128,
                                        image_width=128)
        settle_home(self.model, self.data, self.adapter)
        self.controller.reset_episode(self.adapter)
        if self.execution_contract is not None:
            from vla.body_grasp_execution import install_profile
            install_profile(self.adapter,self.execution_contract)
        self.object_start_z = float(self.data.xpos[self.adapter.object_body_id, 2])
        self.events = []
        return self._observation()

    def step(self, action):
        if self.adapter is None or len(self.events) >= len(EXPECTED) or (
                self.events and self.events[-1]["outcome"] != "executed"):
            raise RuntimeError("Episode is not active")
        phase, hand = EXPECTED[len(self.events)]
        event = {"requested_phase": phase, "requested_hand": hand,
                 "decision_time_s": float(self.data.time), "proposed_action": action,
                 "outcome": "rejected", "contacts": []}
        self.events.append(event)
        if self.record_hand_diagnostics:
            event['hand_schema_version'] = 1
            event['hand_synergies'] = dict(self.hand_synergies)
            event['hand_actuator_names'] = list(self.adapter.hand_actuator_names)
            event['hand_joint_names'] = list(self.adapter.hand_joint_names)
        try:
            command = SubtaskCommand.from_dict(action)
            if (command.phase, command.hand_command) != (phase, hand):
                raise ValueError("out_of_order_command")
            position = np.asarray(command.target_position_m)
            if np.any(position < WORKSPACE_MIN_M) or np.any(position > WORKSPACE_MAX_M):
                raise ValueError("outside_workspace")
            event["outcome"] = "execution_stopped"
            all_contacts, hold_contacts = [], []

            def observe(adapter, contact):
                row = dict(contact)
                if phase == "hold":
                    row["relative_xyz_m"] = (
                        adapter.data.xpos[adapter.object_body_id]
                        - adapter.data.site_xpos[adapter.site_id]).tolist()
                if self.record_hand_diagnostics:
                    row['hand_diagnostics'] = hand_diagnostic_sample(adapter)
                event["contacts"].append(row)

            execute_command(self.adapter, command, all_contacts, hold_contacts,
                            self.object_start_z, self.controller, on_step=observe,
                            hand_synergies=self.hand_synergies)
            event["outcome"] = "executed"
            event["end_object_lift_m"] = float(
                self.data.xpos[self.adapter.object_body_id, 2] - self.object_start_z)
            event["end_relative_xyz_m"] = (
                self.data.xpos[self.adapter.object_body_id]
                - self.data.site_xpos[self.adapter.site_id]).tolist()
        except (ValueError, RuntimeError) as exc:
            event["error"] = str(exc)
            if event["outcome"] == "rejected":
                event["stop_reason"] = ("out_of_order_command" if str(exc) ==
                                        "out_of_order_command" else "invalid_command")
        event["end_time_s"] = float(self.data.time)
        score = score_trajectory(self.events)
        done = score["stop_reason"] != "in_progress"
        return (None if done else self._observation(), score["reward"], done,
                {"costs": score["stages"][-1]["costs"],
                 "applicable": score["stages"][-1]["applicable"],
                 "stop_reason": score["stop_reason"], "success": score["success"]})
