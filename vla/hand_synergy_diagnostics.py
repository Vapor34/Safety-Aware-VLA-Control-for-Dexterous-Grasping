"""Validated four-group hand targets and read-only MuJoCo diagnostics."""

import json
from pathlib import Path

import mujoco
import numpy as np

from vla.interface import DEFAULT_GRASP_SYNERGIES


def validate_hand_synergies(targets=None):
    if targets is None:
        targets = DEFAULT_GRASP_SYNERGIES
    if not isinstance(targets, dict) or set(targets) != set(DEFAULT_GRASP_SYNERGIES):
        raise ValueError('Expected exactly grasp, curl, thumb_base and thumb_flex')
    result = {}
    for name in DEFAULT_GRASP_SYNERGIES:
        value = targets[name]
        if isinstance(value, (bool, np.bool_, str)) or not np.isscalar(value):
            raise ValueError(f'{name} must be a number in [0,1]')
        try:
            value = float(value)
        except (ValueError, TypeError, OverflowError) as exc:
            raise ValueError(f'{name} must be a number in [0,1]') from exc
        if not np.isfinite(value) or not 0 <= value <= 1:
            raise ValueError(f'{name} must be a number in [0,1]')
        result[name] = value
    return result


def load_hand_config(path):
    config = json.loads(Path(path).read_text())
    if (not isinstance(config, dict) or set(config) != {'schema_version', 'targets'}
            or type(config['schema_version']) is not int or config['schema_version'] != 1):
        raise ValueError('Expected hand config schema_version=1 and targets')
    return validate_hand_synergies(config['targets'])


def relative_positions(palm_xyz, palm_rotation, object_xyz):
    world = np.asarray(object_xyz) - np.asarray(palm_xyz)
    return world, np.asarray(palm_rotation).reshape(3, 3).T @ world


def hand_diagnostic_sample(adapter):
    """Called after mj_step; never writes controls or advances physics."""
    model, data = adapter.model, adapter.data
    digits = ('th', 'ff', 'mf', 'rf', 'lf')
    normal_forces = dict.fromkeys(digits, 0.0)
    contact_pairs = []
    object_digits = set()
    force = np.zeros(6)
    prefix = adapter.hand.hand_prefix
    for index in range(data.ncon):
        contact = data.contact[index]
        geoms = (int(contact.geom1), int(contact.geom2))
        bodies = [int(model.geom_bodyid[g]) for g in geoms]
        names = [model.body(b).name or 'world' for b in bodies]
        touched = []
        for side, name in enumerate(names):
            short = name[len(prefix):] if name.startswith(prefix) else ''
            digit = next((d for d in digits if short.startswith(d)), None)
            if digit:
                touched.append((side, digit))
        if not touched:
            continue
        mujoco.mj_contactForce(model, data, index, force)
        normal = abs(float(force[0]))
        contact_pairs.append({'bodies': names, 'geom_ids': list(geoms),
                              'normal_force_N': normal, 'distance_m': float(contact.dist)})
        for side, digit in touched:
            if bodies[1-side] == adapter.object_body_id:
                object_digits.add(digit)
                normal_forces[digit] += normal
    palm_xyz = data.site_xpos[adapter.site_id]
    palm_rotation = data.site_xmat[adapter.site_id].reshape(3, 3)
    object_xyz = data.xpos[adapter.object_body_id]
    world, local = relative_positions(palm_xyz, palm_rotation, object_xyz)
    return {
        'time_s': float(data.time), 'contact_pairs': contact_pairs,
        'object_contact_by_digit': {d: d in object_digits for d in digits},
        'object_normal_force_sum_N_by_digit': normal_forces,
        'actuator_target': data.ctrl[adapter.hand_actuator_ids].tolist(),
        'actuator_length': data.actuator_length[adapter.hand_actuator_ids].tolist(),
        'actuator_velocity': data.actuator_velocity[adapter.hand_actuator_ids].tolist(),
        'joint_qpos_rad': data.qpos[adapter.hand_qpos_adr].tolist(),
        'palm_xyz_world_m': palm_xyz.tolist(), 'palm_rotation_world': palm_rotation.tolist(),
        'object_xyz_world_m': object_xyz.tolist(),
        'object_rotation_world': data.xmat[adapter.object_body_id].reshape(3, 3).tolist(),
        'relative_world_m': world.tolist(), 'relative_palm_m': local.tolist(),
    }


def contact_timeline(events):
    """First instantaneous loss and 100ms continuous loss after opposing contact."""
    first_contact, first_loss, sustained_loss = None, None, None
    loss_run = 0
    phases = []
    for event in events:
        phase = event['requested_phase']
        rows = event['contacts']
        for row in rows:
            location = {'phase': phase, 'time_s': row['hand_diagnostics']['time_s']}
            if row['opposing_contact']:
                if first_contact is None:
                    first_contact = location
                loss_run = 0
            elif first_contact is not None:
                if first_loss is None:
                    first_loss = location
                loss_run += 1
                if loss_run >= 50 and sustained_loss is None:
                    sustained_loss = location
        phases.append({'phase': phase, 'physics_steps': len(rows),
                       'opposing_fraction': (sum(r['opposing_contact'] for r in rows)/len(rows)
                                             if rows else None)})
    hold = [r for e in events if e['requested_phase'] == 'hold' for r in e['contacts']]
    lift = next((e for e in events if e['requested_phase'] == 'lift' and e['contacts']), None)
    displacement = {}
    if lift is not None and hold:
        reference = lift['contacts'][-1]['hand_diagnostics']
        for frame in ('world', 'palm'):
            key = f'relative_{frame}_m'
            displacement[f'max_hold_displacement_{frame}_m'] = max(float(np.linalg.norm(
                np.asarray(r['hand_diagnostics'][key])-reference[key])) for r in hold)
    return {'first_opposing_contact': first_contact,
            'first_instantaneous_opposing_loss': first_loss,
            'first_100ms_continuous_loss_confirmed': sustained_loss,
            'phases': phases, **displacement}
