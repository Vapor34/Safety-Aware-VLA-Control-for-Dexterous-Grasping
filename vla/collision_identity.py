"""Classify MuJoCo contacts for arm path validation."""
import mujoco
import numpy as np

def identity(model, geom):
    name = model.geom(geom).name or ''
    body = model.body(int(model.geom_bodyid[geom])).name
    if name.startswith('r01_'):
        return 'obstacle'
    if name == 'floor':
        return 'floor'
    if body == 'target_object':
        return 'target'
    if body.startswith('hand_lh_'):
        return 'hand'
    if int(model.geom_bodyid[geom]) != 0:
        return 'arm'
    return 'environment'


def category(a, b):
    pair = {a, b}
    robot = bool(pair & {'hand', 'arm'})
    if robot and 'obstacle' in pair:
        return 'robot_obstacle'
    if a in ('hand', 'arm') and b in ('hand', 'arm'):
        return 'robot_self'
    if pair == {'hand', 'target'}:
        return 'allowed_hand_target'
    if pair == {'arm', 'target'}:
        return 'arm_target'
    if robot and 'floor' in pair:
        return 'robot_floor'
    return '_'.join(sorted(pair))


def contacts(model, data, forces=False):
    rows = []
    for i in range(data.ncon):
        c = data.contact[i]
        ids = [int(c.geom1), int(c.geom2)]
        kinds = [identity(model, g) for g in ids]
        row = dict(geom_ids=ids, geom_names=[model.geom(g).name for g in ids],
                   identities=kinds, category=category(*kinds), distance_m=float(c.dist),
                   position_m=c.pos.tolist())
        if forces:
            force = np.zeros(6)
            mujoco.mj_contactForce(model, data, i, force)
            row['force_contact_frame'] = force.tolist()
        rows.append(row)
    return rows
