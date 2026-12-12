"""SmolVLA high-level subtask wrapper; predictions are offline until validated."""

import torch
from torch import nn

from vla.high_level_adapter import MODEL_STATE_DIM, RAW_STATE_DIM, POSE_DIM, StateAdapter


class SmolVLASubtaskModel(nn.Module):
    """Reuse pretrained flow weights for pose and add trainable phase/hand heads.

    The categorical heads read the contextualized final state token, which can
    attend to both camera images and task text. Their weights start random.
    """

    def __init__(self, policy, state_mean, state_std, *, pooling_mode="state_token_v2",
                 pose_mode="flow", tune_visual=False, pose_xy_weight=1.0,
                 pose_rotation_weight=1.0, phase_pose_head=False,
                 approach_pose_weight=1.0):
        super().__init__()
        if pooling_mode not in ("state_token_v2", "legacy_mask_count_v1"):
            raise ValueError(f"Unsupported category pooling mode: {pooling_mode}")
        self.pooling_mode = pooling_mode
        if pose_mode not in ("flow", "direct_regression"):
            raise ValueError(f"Unsupported pose mode: {pose_mode}")
        self.pose_mode = pose_mode
        self.phase_pose_head = phase_pose_head
        if min(pose_xy_weight, pose_rotation_weight, approach_pose_weight) < 1:
            raise ValueError("pose weights must be at least 1")
        self.pose_xy_weight = pose_xy_weight
        self.pose_rotation_weight = pose_rotation_weight
        self.approach_pose_weight = approach_pose_weight
        self.policy = policy
        self.tune_visual = tune_visual
        if tune_visual:
            vision = policy.model.vlm_with_expert.get_vlm_model().vision_model
            for parameter in vision.encoder.layers[-1].parameters():
                parameter.requires_grad = True
            connector = policy.model.vlm_with_expert.get_vlm_model().connector
            for parameter in connector.parameters():
                parameter.requires_grad = True
        self.state_adapter = StateAdapter(state_mean, state_std)
        hidden = policy.model.vlm_with_expert.config.text_config.hidden_size
        self.phase_head = nn.Linear(hidden, 4)
        self.hand_head = nn.Linear(hidden, 3)
        if pose_mode == "direct_regression":
            self.pose_head = nn.Linear(hidden, POSE_DIM * (4 if phase_pose_head else 1))

    @classmethod
    def from_base_checkpoint(cls, checkpoint, state_mean, state_std, *, device="cpu",
                             pooling_mode="state_token_v2", pose_mode="flow",
                             tune_visual=False, pose_xy_weight=1.0,
                             pose_rotation_weight=1.0, phase_pose_head=False,
                             approach_pose_weight=1.0):
        from lerobot.configs import FeatureType, PolicyFeature
        from lerobot.policies.smolvla import SmolVLAPolicy
        from lerobot.policies.smolvla.configuration_smolvla import SmolVLAConfig

        config = SmolVLAConfig.from_pretrained(checkpoint)
        config.device = str(device)
        config.load_vlm_weights = False
        config.input_features["observation.state"] = PolicyFeature(FeatureType.STATE, (MODEL_STATE_DIM,))
        config.output_features["action"] = PolicyFeature(FeatureType.ACTION, (POSE_DIM,))
        config.chunk_size = 1
        config.n_action_steps = 1
        policy = SmolVLAPolicy.from_pretrained(checkpoint, config=config, strict=True)
        return cls(policy, state_mean, state_std, pooling_mode=pooling_mode,
                   pose_mode=pose_mode, tune_visual=tune_visual,
                   pose_xy_weight=pose_xy_weight,
                   pose_rotation_weight=pose_rotation_weight,
                   phase_pose_head=phase_pose_head,
                   approach_pose_weight=approach_pose_weight).to(device)

    def _with_projected_state(self, batch, raw_state):
        if raw_state.ndim != 2 or raw_state.shape[1] != RAW_STATE_DIM:
            raise ValueError("Expected raw state (B,43)")
        updated = dict(batch)
        updated["observation.state"] = self.state_adapter(raw_state)
        return updated

    def load_trainable_weights(self, path):
        """Restore only fine-tuned tensors over the strict official base load."""
        from safetensors.torch import load_file

        saved = load_file(str(path), device="cpu")
        expected = {name: param for name, param in self.named_parameters() if param.requires_grad}
        if set(saved) != set(expected):
            raise ValueError("Fine-tuned tensor names do not match this model architecture")
        with torch.no_grad():
            for name, param in expected.items():
                if saved[name].shape != param.shape or not torch.isfinite(saved[name]).all():
                    raise ValueError(f"Invalid fine-tuned tensor: {name}")
                param.copy_(saved[name].to(device=param.device, dtype=param.dtype))

    def contextual_state(self, batch):
        from lerobot.policies.common.vla_utils import make_att_2d_masks

        images, image_masks = self.policy.prepare_images(batch)
        state = self.policy.prepare_state(batch)
        tokens = batch["observation.language.tokens"]
        token_masks = batch["observation.language.attention_mask"]
        prefix, pad_mask, att_mask = self.policy.model.embed_prefix(
            images, image_masks, tokens, token_masks, state=state
        )
        context, _ = self.policy.model.vlm_with_expert.forward(
            attention_mask=make_att_2d_masks(pad_mask, att_mask),
            position_ids=torch.cumsum(pad_mask, dim=1) - 1,
            past_key_values=None,
            inputs_embeds=[prefix, None],
            # Prefix-only VLM calls require cache prefill in LeRobot 0.7.0;
            # the no-cache cross-attention path expects an expert suffix.
            use_cache=True,
        )
        if self.pooling_mode == "legacy_mask_count_v1":
            last_real = pad_mask.long().sum(dim=1) - 1
        else:
            # Language padding is internal: the valid state token is appended
            # after it. Counting valid tokens is not an index into this layout.
            indices = torch.arange(pad_mask.shape[1], device=pad_mask.device)
            last_real = indices[None, :].expand_as(pad_mask).masked_fill(~pad_mask.bool(), -1).max(dim=1).values
        state_token = context[0][torch.arange(len(last_real), device=last_real.device), last_real]
        state_token = state_token.float()
        return state_token

    def category_logits(self, batch):
        state_token = self.contextual_state(batch)
        return self.phase_head(state_token), self.hand_head(state_token)

    def training_loss(self, prepared_batch, raw_state_43, pose_target_9, phase_class, hand_class):
        import torch.nn.functional as F

        batch = self._with_projected_state(prepared_batch, raw_state_43)
        if self.pose_mode == "direct_regression":
            state_token = self.contextual_state(batch)
            pose_prediction = self.pose_head(state_token)
            if self.phase_pose_head:
                pose_prediction = pose_prediction.view(-1, 4, POSE_DIM)[
                    torch.arange(len(phase_class), device=phase_class.device), phase_class]
            pose_error = F.smooth_l1_loss(pose_prediction, pose_target_9, reduction="none")
            per_sample_pose_loss = (pose_error.mean(dim=1) + (self.pose_xy_weight - 1)
                                    * pose_error[:, :2].sum(dim=1) / POSE_DIM
                                    + (self.pose_rotation_weight - 1)
                                    * pose_error[:, 3:].sum(dim=1) / POSE_DIM)
            phase_weight = torch.where(phase_class == 0, self.approach_pose_weight, 1.0)
            pose_loss = (per_sample_pose_loss * phase_weight).mean()
            phase_logits = self.phase_head(state_token)
            hand_logits = self.hand_head(state_token)
        else:
            batch["action"] = pose_target_9[:, None, :]
            pose_loss, _ = self.policy(batch)
            phase_logits, hand_logits = self.category_logits(batch)
        phase_loss = F.cross_entropy(phase_logits, phase_class)
        hand_loss = F.cross_entropy(hand_logits, hand_class)
        total = pose_loss + phase_loss + hand_loss
        pose_name = ("pose_direct_smooth_l1" if self.pose_mode == "direct_regression"
                     else "pose_flow_mse")
        return total, {pose_name: pose_loss, "phase_ce": phase_loss, "hand_ce": hand_loss}

    @torch.no_grad()
    def predict_offline(self, prepared_batch, raw_state_43, *, pose_samples=1,
                        pose_phase=None):
        """Return mean sampled pose9 and class logits; do not command a robot.

        Multiple independent flow samples can reduce action-sampling variance.
        The six rotation channels are averaged before SO(3) projection by the
        existing codec. One sample preserves the previous behavior exactly.
        """
        if not isinstance(pose_samples, int) or pose_samples < 1:
            raise ValueError("pose_samples must be a positive integer")
        self.eval()
        batch = self._with_projected_state(prepared_batch, raw_state_43)
        if self.pose_mode == "direct_regression":
            state_token = self.contextual_state(batch)
            phase_logits = self.phase_head(state_token)
            pose = self.pose_head(state_token)
            if self.phase_pose_head:
                selected = (phase_logits.argmax(dim=1) if pose_phase is None else
                            torch.full((len(pose),), pose_phase, device=pose.device, dtype=torch.long))
                pose = pose.view(-1, 4, POSE_DIM)[torch.arange(len(pose), device=pose.device),
                                                  selected]
            return pose, phase_logits, self.hand_head(state_token)
        if pose_samples == 1:
            pose = self.policy.predict_action_chunk(batch)[:, 0, :]
        else:
            batch_size = raw_state_43.shape[0]
            repeated = {
                key: (value.repeat_interleave(pose_samples, dim=0)
                      if isinstance(value, torch.Tensor) and value.ndim >= 1
                      and value.shape[0] == batch_size else value)
                for key, value in batch.items()
            }
            sampled = self.policy.predict_action_chunk(repeated)[:, 0, :]
            pose = sampled.reshape(batch_size, pose_samples, -1).mean(dim=1)
        phase, hand = self.category_logits(batch)
        return pose, phase, hand
