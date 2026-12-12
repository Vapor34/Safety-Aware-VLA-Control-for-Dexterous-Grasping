"""High-level world-palm command codec and 43D-to-32D state adapter.

These components define the trainable interface for future SmolVLA fine-tuning.
They do not make the unadapted base checkpoint's actions executable.
"""

from dataclasses import dataclass

import numpy as np
import torch
from scipy.spatial.transform import Rotation
from torch import nn

from vla.interface import SubtaskCommand


PHASE_NAMES = ("approach", "grasp", "lift", "hold")
HAND_NAMES = ("open", "close", "hold")
VALID_PHASE_HAND = frozenset({
    ("approach", "open"), ("grasp", "close"),
    ("lift", "hold"), ("hold", "hold"),
})
POSE_DIM = 9
RAW_STATE_DIM = 43
MODEL_STATE_DIM = 32


def fit_mean_std(samples: np.ndarray, *, min_std: float = 1e-4):
    """Fit feature-wise normalization on a *training* split only."""
    values = np.asarray(samples, dtype=np.float32)
    if values.ndim != 2 or values.shape[0] < 2 or not np.isfinite(values).all():
        raise ValueError("Expected at least two finite training samples")
    mean = values.mean(axis=0, dtype=np.float64).astype(np.float32)
    std = np.maximum(values.std(axis=0, dtype=np.float64), min_std).astype(np.float32)
    return mean, std


class StateAdapter(nn.Module):
    """Normalize complete UR10e/Shadow Hand proprioception, then project to 32D."""

    def __init__(self, train_mean, train_std):
        super().__init__()
        mean = torch.as_tensor(train_mean, dtype=torch.float32)
        std = torch.as_tensor(train_std, dtype=torch.float32)
        if mean.shape != (RAW_STATE_DIM,) or std.shape != (RAW_STATE_DIM,):
            raise ValueError("State statistics must each have 43 values")
        if not torch.isfinite(mean).all() or not torch.isfinite(std).all() or torch.any(std <= 0):
            raise ValueError("State statistics must be finite with positive standard deviation")
        self.register_buffer("train_mean", mean.clone())
        self.register_buffer("train_std", std.clone())
        self.projection = nn.Sequential(
            nn.Linear(RAW_STATE_DIM, 64), nn.GELU(), nn.Linear(64, MODEL_STATE_DIM),
        )

    def forward(self, state_43: torch.Tensor) -> torch.Tensor:
        if state_43.ndim != 2 or state_43.shape[1] != RAW_STATE_DIM:
            raise ValueError("Expected batched raw proprioception of shape (B,43)")
        return self.projection((state_43 - self.train_mean) / self.train_std)


@dataclass(frozen=True)
class PoseStats:
    """World-position normalization fitted from the training partition only."""

    position_mean_m: np.ndarray
    position_std_m: np.ndarray

    def __post_init__(self):
        mean = np.asarray(self.position_mean_m, dtype=np.float32)
        std = np.asarray(self.position_std_m, dtype=np.float32)
        if mean.shape != (3,) or std.shape != (3,) or not np.isfinite(mean).all() or not np.isfinite(std).all() or np.any(std <= 0):
            raise ValueError("Position statistics must be finite 3-vectors with positive std")
        object.__setattr__(self, "position_mean_m", mean.copy())
        object.__setattr__(self, "position_std_m", std.copy())


def rotation_matrix_from_6d(values) -> np.ndarray:
    """Decode first two column vectors using Gram-Schmidt; reject degeneracy."""
    vectors = np.asarray(values, dtype=np.float64)
    if vectors.shape != (6,) or not np.isfinite(vectors).all():
        raise ValueError("Rotation 6D must contain six finite values")
    first, second = vectors.reshape(2, 3)
    first_norm = np.linalg.norm(first)
    if first_norm < 1e-6:
        raise ValueError("First rotation vector is degenerate")
    x_axis = first / first_norm
    y_axis = second - np.dot(x_axis, second) * x_axis
    second_norm = np.linalg.norm(y_axis)
    if second_norm < 1e-6:
        raise ValueError("Rotation vectors are parallel")
    y_axis /= second_norm
    return np.column_stack((x_axis, y_axis, np.cross(x_axis, y_axis)))


class SubtaskCodec:
    """Encode supervised labels and validate decoded model predictions."""

    def __init__(self, position_stats: PoseStats, *, workspace_min_m=None, workspace_max_m=None):
        self.stats = position_stats
        if (workspace_min_m is None) != (workspace_max_m is None):
            raise ValueError("Both workspace bounds must be given together")
        self.workspace_min_m = None
        self.workspace_max_m = None
        if workspace_min_m is not None:
            lower = np.asarray(workspace_min_m, dtype=np.float64)
            upper = np.asarray(workspace_max_m, dtype=np.float64)
            if lower.shape != (3,) or upper.shape != (3,) or not np.isfinite(lower).all() or not np.isfinite(upper).all() or np.any(lower >= upper):
                raise ValueError("Workspace bounds must be finite ordered 3-vectors")
            self.workspace_min_m, self.workspace_max_m = lower, upper

    def encode_pose(self, position_m, quaternion_wxyz) -> np.ndarray:
        command = SubtaskCommand("approach", "open", tuple(position_m), tuple(quaternion_wxyz))
        w, x, y, z = command.target_quaternion_wxyz
        matrix = Rotation.from_quat([x, y, z, w]).as_matrix()
        normalized_position = (np.asarray(command.target_position_m) - self.stats.position_mean_m) / self.stats.position_std_m
        return np.r_[normalized_position, matrix[:, :2].T.reshape(6)].astype(np.float32)

    def decode(self, pose_9, phase_logits, hand_logits) -> SubtaskCommand:
        pose = np.asarray(pose_9, dtype=np.float64)
        phase_scores = np.asarray(phase_logits, dtype=np.float64)
        hand_scores = np.asarray(hand_logits, dtype=np.float64)
        if pose.shape != (POSE_DIM,) or phase_scores.shape != (4,) or hand_scores.shape != (3,):
            raise ValueError("Expected pose (9), phase logits (4), and hand logits (3)")
        if not np.isfinite(pose).all() or not np.isfinite(phase_scores).all() or not np.isfinite(hand_scores).all():
            raise ValueError("Model outputs must be finite")
        phase = PHASE_NAMES[int(np.argmax(phase_scores))]
        hand_command = HAND_NAMES[int(np.argmax(hand_scores))]
        if (phase, hand_command) not in VALID_PHASE_HAND:
            raise ValueError(f"Invalid phase/hand pair: {phase}/{hand_command}")
        position = pose[:3] * self.stats.position_std_m + self.stats.position_mean_m
        if self.workspace_min_m is not None and (
            np.any(position < self.workspace_min_m) or np.any(position > self.workspace_max_m)
        ):
            raise ValueError("Predicted palm target lies outside configured workspace")
        matrix = rotation_matrix_from_6d(pose[3:])
        x, y, z, w = Rotation.from_matrix(matrix).as_quat()
        return SubtaskCommand(
            phase=phase, hand_command=hand_command,
            target_position_m=tuple(position), target_quaternion_wxyz=(w, x, y, z),
        )
