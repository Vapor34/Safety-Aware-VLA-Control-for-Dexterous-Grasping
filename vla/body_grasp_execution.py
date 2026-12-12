"""Apply the accepted hand profile without using object pose or oracle targets."""
import json
from pathlib import Path
import numpy as np


def load_contract(path):
    contract=json.loads(Path(path).read_text())
    # Only the independently checked baseline is supported in this checkpoint.
    if contract['finger_profile'] != [1,1,0,0]:
        raise ValueError('Unsupported finger profile')
    if contract['thumb_base'] != .9 or contract['thumb_flex'] != .85:
        raise ValueError('Unsupported thumb synergy amplitudes')
    profile=np.asarray(contract['pose']['thumb_profile'],dtype=float)
    if profile.shape != (2,5) or not np.isfinite(profile).all():
        raise ValueError('Expected finite thumb profile [2,5]')
    return contract


def install_profile(adapter, contract):
    opening,closing=np.asarray(contract['pose']['thumb_profile'],dtype=float)
    hand=adapter.hand
    ids=[hand._actuator_id(f'THJ{i}') for i in range(5,0,-1)]
    limits=adapter.model.actuator_ctrlrange[ids]
    if not np.all((np.array([opening,closing])>=limits[:,0]) &
                  (np.array([opening,closing])<=limits[:,1])):
        raise ValueError('Thumb profile outside actuator limits')
    original=hand.set_synergy
    def set_synergy(group,value):
        original(group,value)
        if group=='thumb_flex':
            blend=value/contract['thumb_flex']
            for aid,target in zip(ids,opening+(closing-opening)*blend):
                hand.set_actuator_target(hand.act_id_to_name[aid],target)
    hand.set_synergy=set_synergy
