"""Shared fixed-camera crop for the current single-bottle SmolVLA task."""

import numpy as np
from PIL import Image


def crop_agentview(image):
    if image.shape != (128, 128, 3) or image.dtype != np.uint8:
        raise ValueError("Agentview crop expects 128x128 uint8 RGB")
    return np.asarray(Image.fromarray(image[50:98, 58:106]).resize(
        (128, 128), Image.Resampling.BILINEAR)).copy()
