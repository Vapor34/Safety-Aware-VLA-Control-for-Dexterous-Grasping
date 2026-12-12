"""The fixed observation camera is overhead; the wrist mount stays unchanged."""
from pathlib import Path

import mujoco
import numpy as np

from vla.r03_camera_config import configure_agentview


CONFIG = Path(__file__).resolve().parents[1] / 'configs/safevla/r03/agentview_topdown.json'


def check_agentview_contract(model):
    camera = model.camera('agentview').id
    if (model.cam_bodyid[camera] != 0 or
            model.cam_mode[camera] != mujoco.mjtCamLight.mjCAMLIGHT_FIXED or
            not np.allclose(model.cam_pos[camera], [.30, .40, 1.20], atol=1e-12, rtol=0) or
            not np.allclose(model.cam_quat[camera], [1., 0., 0., 0.], atol=1e-12, rtol=0) or
            not np.isclose(model.cam_fovy[camera], 55., atol=1e-12, rtol=0)):
        raise ValueError('Fixed agentview must use the approved overhead camera contract')


def apply_agentview_contract(model, data):
    configure_agentview(model, CONFIG)
    check_agentview_contract(model)
    # Refresh camera transforms only; no integration or control modification.
    mujoco.mj_camlight(model, data)
