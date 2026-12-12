"""Apply the R03 fixed overhead RGB camera to archived scene models."""
import json
from pathlib import Path

import numpy as np


def configure_agentview(model, path):
    config = json.loads(Path(path).read_text())
    camera = model.camera(config['name']).id
    if model.cam_bodyid[camera] != 0:
        raise ValueError('agentview must be attached to the world')
    position = np.asarray(config['position_world_m'], dtype=float)
    quaternion = np.asarray(config['quaternion_wxyz'], dtype=float)
    if position.shape != (3,) or quaternion.shape != (4,):
        raise ValueError('Invalid camera pose dimensions')
    if not np.isfinite(position).all() or not np.isfinite(quaternion).all():
        raise ValueError('Camera pose must be finite')
    if not np.isclose(np.linalg.norm(quaternion), 1.):
        raise ValueError('Camera quaternion must be normalized')
    model.cam_pos[camera] = position
    model.cam_quat[camera] = quaternion
    model.cam_fovy[camera] = config['fovy_deg']
    return config
