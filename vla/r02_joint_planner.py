"""R02 standalone OMPL adapter. Geometry is explicitly MuJoCo truth."""
import time
import mujoco
import numpy as np
from ompl import base as ob, geometric as og
from scipy.spatial.transform import Rotation
from vla.collision_identity import contacts, identity


class JointPlanner:
    def __init__(self, adapter, *, attached=False, margin=.003, resolution=.005):
        self.a = adapter
        self.m = adapter.model
        self.d = mujoco.MjData(self.m)
        self.reference = adapter.data.qpos.copy()
        self.margin, self.resolution = margin, resolution
        self.attached = attached
        self.calls = 0
        self.last_hit = None
        self.minimum_margin = 1.
        self.obstacles = [g for g in range(self.m.ngeom) if identity(self.m,g)=='obstacle']
        self.moving = [g for g in range(self.m.ngeom) if identity(self.m,g) in ('arm','hand') and (self.m.geom_contype[g] or self.m.geom_conaffinity[g])]
        if attached:
            self.moving += [self.m.geom('target_object_geom').id]
            obj = adapter.object_body_id
            p = adapter.data.site_xpos[adapter.site_id]
            R = adapter.data.site_xmat[adapter.site_id].reshape(3,3)
            self.relative_p = R.T @ (adapter.data.xpos[obj]-p)
            self.relative_R = R.T @ adapter.data.xmat[obj].reshape(3,3)
            self.object_adr = self.m.jnt_qposadr[self.m.body_jntadr[obj]]

    def valid(self, q):
        a,m,d = self.a,self.m,self.d
        self.calls += 1
        q = np.asarray(q)
        self.last_hit = None
        if not np.isfinite(q).all() or np.any(q<a.lower) or np.any(q>a.upper):
            self.last_hit = {'category':'joint_limit'}
            return False
        d.qpos[:] = self.reference
        d.qpos[a.qpos_adr] = q
        mujoco.mj_forward(m,d)
        if self.attached:
            R = d.site_xmat[a.site_id].reshape(3,3)
            adr = self.object_adr
            d.qpos[adr:adr+3] = d.site_xpos[a.site_id]+R@self.relative_p
            d.qpos[adr+3:adr+7] = Rotation.from_matrix(R@self.relative_R).as_quat()[[3,0,1,2]]
            mujoco.mj_forward(m,d)
        for row in contacts(m,d):
            cat = row['category']
            forbidden = cat in ('robot_self','robot_floor','arm_target','robot_obstacle')
            if self.attached and cat in ('obstacle_target','floor_target'): forbidden = True
            threshold = 0 if cat in ('robot_obstacle','obstacle_target') else -.002
            if forbidden and row['distance_m'] < threshold:
                self.last_hit = row
                return False
        for o in self.obstacles:
            for g in self.moving:
                dist = float(mujoco.mj_geomDistance(m,d,g,o,.05,None))
                self.minimum_margin = min(self.minimum_margin,dist)
                if dist < self.margin:
                    self.last_hit = dict(category='obstacle_clearance',geom_ids=[g,o],distance_m=dist)
                    return False
        return True

    def segment(self, start, goal):
        n = max(1,int(np.ceil(np.linalg.norm(goal-start)/self.resolution)))
        for f in np.linspace(0,1,n+1):
            if not self.valid(start+f*(goal-start)):
                return False
        return True

    def check_path(self,path):
        return all(self.segment(x,y) for x,y in zip(path[:-1],path[1:]))

    def plan(self,start,goal,seconds=10.):
        begin=time.monotonic()
        for name,q in [('start',start),('goal',goal)]:
            if not self.valid(q):
                return dict(status=name+'_invalid',hit=self.last_hit,seconds=time.monotonic()-begin,path=None)
        space=ob.RealVectorStateSpace(6)
        bounds=ob.RealVectorBounds(6)
        for i in range(6):
            bounds.setLow(i,float(self.a.lower[i]));bounds.setHigh(i,float(self.a.upper[i]))
        space.setBounds(bounds)
        ss=og.SimpleSetup(space)
        ss.setStateValidityChecker(lambda s:self.valid([s[i] for i in range(6)]))
        ss.getSpaceInformation().setStateValidityCheckingResolution(self.resolution/space.getMaximumExtent())
        s,g=space.allocState(),space.allocState()
        for i in range(6):s[i]=float(start[i]);g[i]=float(goal[i])
        ss.setStartAndGoalStates(s,g)
        planner=og.RRTConnect(ss.getSpaceInformation());planner.setRange(.3);ss.setPlanner(planner)
        result=ss.solve(max(.001,seconds-(time.monotonic()-begin)))
        if not ss.haveExactSolutionPath():
            return dict(status='budget_exhausted',ompl_status=str(result),seconds=time.monotonic()-begin,path=None)
        path=np.array([[s[i] for i in range(6)] for s in ss.getSolutionPath().getStates()])
        if not self.check_path(path):
            return dict(status='postcheck_rejected',hit=self.last_hit,seconds=time.monotonic()-begin,path=None)
        return dict(status='exact',seconds=time.monotonic()-begin,path=path.tolist(),length_rad=float(np.linalg.norm(np.diff(path,axis=0),axis=1).sum()),validity_calls=self.calls)
