"""Bounded empty-hand approach recovery for the R05 simulated bottle task."""
import time

import mujoco
import numpy as np
from scipy.spatial.transform import Rotation

from move_ur10e_palm import collision_at, solve_palm_pose_ik
from vla.arm_controllers import IKArmController
from vla.r02_joint_planner import JointPlanner
from vla.r04_stall_monitor import StallMonitor


class ApproachPlanner(JointPlanner):
    """Use R05's contact identities and 2 mm penetration rule on every route."""

    def valid(self, q):
        q = np.asarray(q)
        self.calls += 1
        if not np.isfinite(q).all() or np.any(q < self.a.lower) or np.any(q > self.a.upper):
            self.last_hit = 'joint_limit'
            return False
        self.d.qpos[:] = self.reference
        self.d.qpos[self.a.qpos_adr] = q
        mujoco.mj_forward(self.m, self.d)
        self.last_hit = collision_at(self.m, self.d, self.a.object_body_id)
        return self.last_hit is None

    def check_path(self, path):
        # Include every legacy sample as well as the planner's finer subdivisions.
        for start, goal in zip(path[:-1], path[1:]):
            n = 60 * max(1, int(np.ceil(np.linalg.norm(goal-start)/(60*self.resolution))))
            if not all(self.valid(start+f*(goal-start)) for f in np.linspace(0., 1., n+1)):
                return False
        return True


class ReplanningArmController(IKArmController):
    name = 'replanning_ik'
    recovery_enabled = True
    # These two constants are shared by every accepted R05 training approach.
    demo_z = .30235207
    demo_wxyz = np.array([.5, -.5, .5, .5])

    def reset_episode(self, adapter):
        super().reset_episode(adapter)
        self.history = []
        self.searches = 0
        self.interruptions = 0
        self.approach = False

    def record(self, adapter, event, **values):
        self.history.append(dict(event=event, time_s=float(adapter.data.time), **values))

    def stop(self, adapter, reason):
        self.record(adapter, 'stop', reason=reason)
        raise RuntimeError('Approach stopped: '+reason)

    def route(self, a, start, xyz, rotation, *, allow_alternate):
        p = ApproachPlanner(a)
        if not p.valid(start):
            self.stop(a, 'unsafe measured starting state: '+str(p.last_hit))
        try:
            goals = solve_palm_pose_ik(a.model, a.data.qpos.copy(), start, xyz, rotation,
                a.site_id, a.qpos_adr, a.dof_adr, a.lower, a.upper, a.object_body_id,
                check_path=False, return_candidates=True)
        except RuntimeError as exc:
            self.record(a, 'ik_no_solution', detail=str(exc))
            goals = []
        safe = []
        for goal in goals:
            if p.valid(goal):
                safe.append(goal)
        self.record(a, 'endpoint_check', converged=len(goals), valid=len(safe),
                    xyz=xyz.tolist(), rotation=rotation.tolist())
        for goal in safe:
            if p.check_path([start, goal]):
                self.record(a, 'direct', path=[start.tolist(), goal.tolist()])
                return np.array([start, goal])
        if allow_alternate:
            self.record(a, 'first_route_rejected', reason='blocked_segment' if safe else 'no_safe_endpoint')
        if not self.recovery_enabled:
            self.stop(a, 'direct approach rejected')
        if safe:
            for goal in safe:
                if self.searches >= 2 or time.monotonic() >= self.deadline:
                    break
                self.searches += 1
                found = p.plan(start, goal, seconds=min(10., self.deadline-time.monotonic()))
                self.record(a, 'detour_search', **found)
                if found['path'] is not None:
                    return np.asarray(found['path'])
            self.stop(a, 'detour search exhausted')
        if allow_alternate:
            alt = xyz.copy()
            alt[2] = self.demo_z
            alt_rot = Rotation.from_quat(self.demo_wxyz[[1,2,3,0]]).as_matrix()
            angle = Rotation.from_matrix(alt_rot @ rotation.T).magnitude()
            if abs(alt[2]-xyz[2]) <= .015 and angle <= np.deg2rad(15):
                self.record(a, 'change_target', old_xyz=xyz.tolist(), new_xyz=alt.tolist(),
                            old_rotation=rotation.tolist(), new_rotation=alt_rot.tolist())
                self.xyz, self.rotation = alt, alt_rot
                return self.route(a, start, alt, alt_rot, allow_alternate=False)
        self.stop(a, 'no safe endpoint within allowed targets')

    def begin_command(self, a, command):
        self.approach = command.phase == 'approach'
        if not self.approach:
            return super().begin_command(a, command)
        self.deadline = time.monotonic()+150.
        self.xyz = np.array(command.target_position_m)
        self.rotation = Rotation.from_quat(np.array(command.target_quaternion_wxyz)[[1,2,3,0]]).as_matrix()
        self.path = self.route(a, a.data.qpos[a.qpos_adr].copy(), self.xyz, self.rotation,
                               allow_alternate=True)
        self.goal_q = self.seed_q = self.path[-1].copy()
        self.last_command = command

    def segment_targets(self, a, count):
        if not self.approach:
            yield from super().segment_targets(a, count)
            return
        dt = a.model.opt.timestep
        p = ApproachPlanner(a)
        q = lambda: a.data.qpos[a.qpos_adr].copy()

        def measured_safe():
            p.reference[:] = a.data.qpos
            if not p.valid(q()):
                self.record(a, 'actual_contact_or_limit', detail=p.last_hit)
                self.stop(a, 'unsafe physical state: '+str(p.last_hit))
            if time.monotonic() >= self.deadline:
                self.stop(a, 'approach time limit')

        while True:
            monitor = StallMonitor(a.data.time, q())
            interrupted = None
            for node in self.path[1:]:
                start = q()
                p.reference[:] = a.data.qpos
                if not p.check_path([start, node]):
                    interrupted = 'segment no longer clear'
                    break
                # Same four-second macro on a direct route. Detours use R04's speed limit.
                steps = count if len(self.path) == 2 else max(1, int(np.ceil(
                    1.5*np.max(np.abs(node-start))/(.4*dt))))
                for i in range(steps):
                    f = (i+1)/steps
                    target = start + f*f*(3-2*f)*(node-start)
                    measured_safe()
                    # Recheck the next command from the current encoder state and
                    # the measured hand pose, including the connecting segment.
                    if not p.segment(q(), target):
                        interrupted = 'next movement no longer clear'
                        break
                    yield target
                    measured_safe()
                    if monitor.observe(a.data.time, q(), target)['stalled']:
                        interrupted = 'arm stopped making progress'
                        break
                if interrupted:
                    break
            if interrupted is None:
                break
            if not self.recovery_enabled or self.interruptions >= 2:
                self.stop(a, 'in-motion retry limit')
            self.interruptions += 1
            hold = q()
            self.record(a, 'hold_for_replan', reason=interrupted, measured_q=hold.tolist())
            for _ in range(max(1, round(.1/dt))):
                measured_safe()
                if not p.segment(q(), hold):
                    self.stop(a, 'hold path unsafe')
                yield hold
            measured_safe()
            if np.max(np.abs(a.data.qvel[a.dof_adr])) > .05 or np.max(abs(q()-hold)) > .02:
                self.stop(a, 'could not verify stable hold')
            self.record(a, 'replan_from_measured', measured_q=q().tolist())
            self.path = self.route(a, q(), self.xyz, self.rotation, allow_alternate=False)
            self.goal_q = self.seed_q = self.path[-1].copy()
        # Compare against the accepted palm target using current integrated qpos.
        for settle in range(251):
            measured_safe()
            pos = np.linalg.norm(p.d.site_xpos[a.site_id]-self.xyz)
            rot = Rotation.from_matrix(self.rotation @ p.d.site_xmat[a.site_id].reshape(3,3).T).magnitude()
            if (pos <= .003 and rot <= .05) or settle == 250:
                break
            if not p.segment(q(), self.goal_q):
                self.stop(a, 'endpoint settle unsafe')
            yield self.goal_q
        self.record(a, 'reached_endpoint_check', position_error_m=float(pos), rotation_error_rad=float(rot))
        if pos > .003 or rot > .05:
            self.stop(a, 'measured endpoint outside tolerance')


class WristSupportedArm(ReplanningArmController):
    """Counter the wrist load while holding the wrist pose used by the planner."""

    def __init__(self, recovery_enabled):
        self.recovery_enabled = recovery_enabled
        self.name = 'wrist_replanning_ik' if recovery_enabled else 'wrist_direct_ik'

    def reset_episode(self, a):
        super().reset_episode(a)
        self.wrist_ids = np.array([a.hand._actuator_id(j) for j in ('WRJ1', 'WRJ2')])
        joints = a.model.actuator_trnid[self.wrist_ids, 0]
        self.wrist_dofs = a.model.jnt_dofadr[joints]
        self.wrist_reference = a.data.qpos[a.model.jnt_qposadr[joints]].copy()
        self.wrist_gains = a.model.actuator_gainprm[self.wrist_ids, 0]
        if np.any(self.wrist_gains <= 0):
            raise ValueError('Wrist support requires positive position servo gains')

    def segment_targets(self, a, count):
        for arm_target in super().segment_targets(a, count):
            bias = a.data.qfrc_bias[self.wrist_dofs]
            limits = a.model.actuator_ctrlrange[self.wrist_ids]
            a.data.ctrl[self.wrist_ids] = np.clip(self.wrist_reference + bias / self.wrist_gains,
                                                 limits[:, 0], limits[:, 1])
            yield arm_target


class GraspSupportedArm(WristSupportedArm):
    """Single-bottle pose constraints from training and contact-gated lifting."""

    require_grip = True

    def begin_command(self, a, command):
        from dataclasses import replace
        if command.phase == 'approach':
            return super().begin_command(a, command)
        if command.phase == 'grasp':
            xyz = np.array(command.target_position_m)
            xyz[2] = .13435207
            self.grasp_xyz = xyz.copy()
        else:
            xyz = self.grasp_xyz + [0., 0., .1]
        accepted = replace(command, target_position_m=tuple(xyz),
                           target_quaternion_wxyz=tuple(self.demo_wxyz))
        self.record(a, 'phase_target', proposed=command.to_dict(), accepted=accepted.to_dict())
        # Use the measured hand pose when calculating the next arm target.
        self.initial_qpos = a.data.qpos.copy()
        self.seed_q = a.data.qpos[a.qpos_adr].copy()
        return super().begin_command(a, accepted)
