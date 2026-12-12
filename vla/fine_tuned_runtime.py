"""Load an audited SmolVLA world-palm checkpoint for offline or simulation use."""

import json
from pathlib import Path

import numpy as np
import torch

from vla.high_level_adapter import PoseStats, SubtaskCodec
from vla.high_level_model import SmolVLASubtaskModel
import hashlib


def sha256(path):
    with Path(path).open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def load_finetuned_run(run_dir, *, device="cuda:0"):
    from lerobot.policies import make_pre_post_processors

    run_dir = Path(run_dir).resolve()
    summary = json.loads((run_dir / "summary.json").read_text(encoding="utf-8"))
    if summary.get("purpose") not in ("stage8_offline_finetune", "smolvla_world_palm_finetune"):
        raise ValueError("Expected a compatible world-palm SmolVLA fine-tune run")
    if summary.get('execution_contract'):
        from vla.body_grasp_execution import load_contract
        path=Path(summary['execution_contract'])
        if sha256(path)!=summary['execution_contract_sha256']:
            raise ValueError('Execution contract hash differs from training run')
        load_contract(path)
    base = Path(summary["base_checkpoint"])
    if sha256(base / "model.safetensors") != summary["base_model_sha256"]:
        raise ValueError("Base checkpoint hash differs from the training run")
    with np.load(summary["normalization"], allow_pickle=False) as archive:
        state_mean, state_std = archive["state_mean_43"], archive["state_std_43"]
        codec = SubtaskCodec(PoseStats(archive["position_mean_m"], archive["position_std_m"]))
    model = SmolVLASubtaskModel.from_base_checkpoint(
        str(base), state_mean, state_std, device=torch.device(device),
        pooling_mode=summary.get("category_pooling_mode", "legacy_mask_count_v1"),
        pose_mode=summary.get("pose_mode", "flow"),
        tune_visual=summary.get("tune_visual", False),
        pose_xy_weight=summary.get("pose_xy_weight", 1.0),
        pose_rotation_weight=summary.get("pose_rotation_weight", 1.0),
        phase_pose_head=summary.get("phase_pose_head", False),
        approach_pose_weight=summary.get("approach_pose_weight", 1.0),
    )
    model.load_trainable_weights(run_dir / summary["best_trainable_checkpoint"])
    model.eval()
    preprocess, _ = make_pre_post_processors(
        model.policy.config, str(base),
        preprocessor_overrides={"device_processor": {"device": str(device)}},
    )
    return model, codec, preprocess, summary
