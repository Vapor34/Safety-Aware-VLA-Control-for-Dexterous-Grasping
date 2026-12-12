"""Run the frozen CP8 grasp policy in the current overhead camera scene."""

import argparse
import json
from pathlib import Path

import torch

from vla.arm_controllers import make_arm_controller
from vla.camera_contract import check_agentview_contract
from vla.evaluate_high_level_closed_loop import EXPECTED, TASK, predict_command
from vla.fine_tuned_runtime import load_finetuned_run
from vla.phase_prompts import phase_prompt
from vla.safevla_env import SafeVLAHighLevelEnv, score_trajectory


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--controller", choices=("ik", "replanning_ik"), default="ik")
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--dx", type=float, default=0.0)
    parser.add_argument("--dy", type=float, default=0.0)
    parser.add_argument("--yaw-deg", type=float, default=0.0)
    parser.add_argument("--output", type=Path, default=Path("results/grasp.json"))
    args = parser.parse_args()
    device = torch.device(args.device)
    if device.type == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA is unavailable")
    model, codec, preprocess, summary = load_finetuned_run(
        "rl/runs/vla_finetune/cp8_body_grasp_6epochs", device=device
    )
    env = SafeVLAHighLevelEnv(
        capture_observation=False, execution_contract=summary["execution_contract"]
    )
    try:
        env.controller = make_arm_controller(args.controller)
        env.reset(args.dx, args.dy, args.yaw_deg)
        check_agentview_contract(env.model)
        model.policy.reset()
        predictions = []
        for phase, hand in EXPECTED:
            command, prediction = predict_command(
                env.adapter, model, preprocess, codec, device,
                task_text=phase_prompt(TASK, phase), scheduled_pair=(phase, hand),
                crop_agentview_rgb=summary["agentview_crop"],
            )
            predictions.append(prediction)
            action = command.to_dict() if command is not None else {"invalid_pose_9": prediction["pose_9"]}
            _, _, done, _ = env.step(action)
            if done:
                break
        result = {
            "controller": args.controller,
            "reset": [args.dx, args.dy, args.yaw_deg],
            "score": score_trajectory(env.events),
            "events": env.events,
            "predictions": predictions,
        }
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(json.dumps(result, indent=2) + "\n")
        print(json.dumps(result["score"], indent=2))
    finally:
        env.close()


if __name__ == "__main__":
    main()
