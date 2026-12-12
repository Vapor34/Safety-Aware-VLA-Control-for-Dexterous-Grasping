"""Locate the brown target bottle in the fixed RGB camera for this scene."""

import argparse
import json
from pathlib import Path

import mujoco
import numpy as np

from move_ur10e_palm import SCENE
from vla.collect_grasp_demos import reset_object_pose, settle_home
from vla.interface import MujocoVLAAdapter


def bottle_features(image):
    pixels = np.asarray(image, dtype=np.float32)
    if pixels.shape != (128, 128, 3):
        raise ValueError("Expected a 128 by 128 RGB image")
    red, green, blue = pixels.transpose(2, 0, 1)
    mask = (red > 55) & (red > 1.15 * green) & (green > 1.13 * blue)
    y, x = np.nonzero(mask)
    if len(x) < 30 or len(x) > 500:
        raise ValueError(f"Brown bottle mask has {len(x)} pixels")
    return np.array([1.0, x.mean(), y.mean()], dtype=np.float64)


def object_xy_from_rgb(image, calibration):
    return bottle_features(image) @ np.asarray(calibration["coefficients"], dtype=np.float64)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--seed", type=int, default=20261211)
    parser.add_argument("--samples", type=int, default=120)
    args = parser.parse_args()
    if args.output.exists() or args.samples < 30:
        parser.error("Output must be new and at least 30 samples are required")
    model = mujoco.MjModel.from_xml_path(str(SCENE.resolve()))
    rng = np.random.default_rng(args.seed)
    features, positions = [], []
    for index in range(args.samples):
        data = mujoco.MjData(model)
        dx, dy = rng.uniform(-0.01, 0.01, 2)
        yaw = float(rng.uniform(-15, 15))
        reset_object_pose(model, data, float(dx), float(dy), yaw)
        adapter = MujocoVLAAdapter(model, data, image_height=128, image_width=128)
        try:
            settle_home(model, data, adapter)
            image = adapter.capture().images["agentview_rgb"]
            features.append(bottle_features(image))
            positions.append(data.xpos[adapter.object_body_id, :2].copy())
        finally:
            adapter.close()
    features, positions = np.asarray(features), np.asarray(positions)
    split = args.samples * 3 // 4
    coefficients = np.linalg.lstsq(features[:split], positions[:split], rcond=None)[0]
    error = np.linalg.norm(features[split:] @ coefficients - positions[split:], axis=1)
    result = {"scene": str(SCENE.resolve()), "seed": args.seed,
              "samples": args.samples, "fit_samples": split,
              "heldout_samples": args.samples - split,
              "coefficients": coefficients.tolist(),
              "heldout_mean_xy_error_m": float(error.mean()),
              "heldout_max_xy_error_m": float(error.max()),
              "uses_simulator_object_state_for_fitting": True,
              "inference_uses_only_agentview_rgb": True}
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(result, indent=2) + "\n")
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
