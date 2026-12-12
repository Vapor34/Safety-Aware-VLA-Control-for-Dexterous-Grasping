"""Move the mounted Shadow Hand palm center to a world-frame XYZ target.

Examples (run inside STAMAN_JW):
    python3 move_ur10e_palm.py --target -0.10 0.65 0.45
    python3 move_ur10e_palm.py --target -0.10 0.65 0.45 --headless
    python3 move_ur10e_palm.py --target -0.10 0.65 0.45 --check-only
"""

import argparse
import time
from pathlib import Path

import mujoco
import mujoco.viewer
import numpy as np
from scipy.spatial.transform import Rotation


SCENE = Path(__file__).resolve().parent / "configs" / "scene_ur10e_shadow.xml"
PALM_SITE = "hand_lh_palm_center"
ARM_JOINTS = (
    "shoulder_pan_joint", "shoulder_lift_joint", "elbow_joint",
    "wrist_1_joint", "wrist_2_joint", "wrist_3_joint",
)
ARM_ACTUATORS = (
    "shoulder_pan", "shoulder_lift", "elbow", "wrist_1", "wrist_2", "wrist_3",
)


def named_id(model, kind, name):
    idx = mujoco.mj_name2id(model, kind, name)
    if idx < 0:
        raise RuntimeError(f"模型缺少 {kind.name}: {name}")
    return idx


def collision_at(model, data, target_object_body_id, margin=0.002):
    """Return the first penetrating robot contact, ignoring object-floor contact."""
    for i in range(data.ncon):
        contact = data.contact[i]
        if contact.dist >= -margin:
            continue
        b1 = model.geom_bodyid[contact.geom1]
        b2 = model.geom_bodyid[contact.geom2]
        robot1 = b1 not in (0, target_object_body_id)
        robot2 = b2 not in (0, target_object_body_id)
        if robot1 or robot2:
            g1 = mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_GEOM, contact.geom1)
            g2 = mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_GEOM, contact.geom2)
            return f"{g1 or contact.geom1} / {g2 or contact.geom2} ({contact.dist:.4f} m)"
    return None


def path_collision(model, data, initial_qpos, q_start, q_goal, qpos_adr, target_object_body_id):
    """Check a sampled joint-space path with MuJoCo's collision geometry."""
    data.qpos[:] = initial_qpos
    for fraction in np.linspace(0.0, 1.0, 61):
        data.qpos[qpos_adr] = q_start + fraction * (q_goal - q_start)
        mujoco.mj_forward(model, data)
        hit = collision_at(model, data, target_object_body_id)
        if hit:
            return f"路径 {fraction:.0%} 处碰撞：{hit}"
    return None


def solve_palm_ik(model, initial_qpos, q_start, target, site_id, qpos_adr,
                  dof_adr, lower, upper, target_object_body_id, tolerance,
                  check_path=True):
    """Position-only damped-least-squares IK; optionally allow an intentional contact path."""
    work = mujoco.MjData(model)
    seeds = [q_start.copy()]
    for joint_index, offset in ((0, 0.5), (0, -0.5), (1, 0.5),
                                (1, -0.5), (2, 0.5), (2, -0.5),
                                (3, 0.5), (4, -0.5)):
        seed = q_start.copy()
        seed[joint_index] += offset
        seeds.append(np.clip(seed, lower, upper))

    best_error = float("inf")
    collision_reason = None
    solutions = []
    for seed in seeds:
        q = seed.copy()
        for _ in range(350):
            work.qpos[:] = initial_qpos
            work.qpos[qpos_adr] = q
            mujoco.mj_forward(model, work)
            error = target - work.site_xpos[site_id]
            error_norm = float(np.linalg.norm(error))
            best_error = min(best_error, error_norm)
            if error_norm <= tolerance:
                break

            jacp = np.zeros((3, model.nv))
            mujoco.mj_jacSite(model, work, jacp, None, site_id)
            jac = jacp[:, dof_adr]
            damping = 0.04
            step = jac.T @ np.linalg.solve(
                jac @ jac.T + damping * damping * np.eye(3), error
            )
            step_norm = np.linalg.norm(step)
            if step_norm > 0.18:
                step *= 0.18 / step_norm

            # Backtracking prevents large steps from increasing the position error.
            accepted = False
            for factor in (1.0, 0.5, 0.25, 0.125):
                candidate = np.clip(q + factor * step, lower, upper)
                if np.allclose(candidate, q, atol=1e-9):
                    continue
                work.qpos[qpos_adr] = candidate
                mujoco.mj_forward(model, work)
                if np.linalg.norm(target - work.site_xpos[site_id]) < error_norm:
                    q = candidate
                    accepted = True
                    break
            if not accepted:
                break

        work.qpos[:] = initial_qpos
        work.qpos[qpos_adr] = q
        mujoco.mj_forward(model, work)
        error_norm = float(np.linalg.norm(target - work.site_xpos[site_id]))
        best_error = min(best_error, error_norm)
        if error_norm > tolerance:
            continue
        if check_path:
            hit = path_collision(model, work, initial_qpos, q_start, q,
                                 qpos_adr, target_object_body_id)
            if hit:
                collision_reason = hit
                continue
        solutions.append(q.copy())

    if not solutions:
        detail = collision_reason or f"最小位置误差 {best_error:.4f} m"
        raise RuntimeError(f"没有找到无碰撞的可达解：{detail}")

    # Position alone is under-constrained; prefer the solution nearest home.
    return min(solutions, key=lambda q: np.linalg.norm(q - q_start))


def solve_palm_pose_ik(model, initial_qpos, q_start, target_position,
                       target_rotation, site_id, qpos_adr, dof_adr, lower,
                       upper, target_object_body_id, position_tolerance=0.003,
                       orientation_tolerance=0.05, check_path=True, *, return_candidates=False):
    """Solve a palm site position and world-frame rotation with six arm joints.

    The rotational residual is log(R_target R_current.T), represented as a
    world-frame rotation vector. The angular Jacobian has the same frame.
    """
    target_position = np.asarray(target_position, dtype=float)
    target_rotation = np.asarray(target_rotation, dtype=float)
    if target_position.shape != (3,) or target_rotation.shape != (3, 3):
        raise ValueError("target_position must be (3,) and target_rotation must be (3, 3)")
    if not np.all(np.isfinite(target_position)) or not np.all(np.isfinite(target_rotation)):
        raise ValueError("target pose must be finite")
    if not np.allclose(target_rotation.T @ target_rotation, np.eye(3), atol=1e-5) or not np.isclose(
            np.linalg.det(target_rotation), 1.0, atol=1e-5):
        raise ValueError("target_rotation must be a proper rotation matrix")

    work = mujoco.MjData(model)
    seeds = [q_start.copy()]
    for joint_index, offset in ((0, 0.5), (0, -0.5), (1, 0.5),
                                (1, -0.5), (2, 0.5), (2, -0.5),
                                (3, 0.5), (4, -0.5), (5, 0.5), (5, -0.5)):
        seed = q_start.copy()
        seed[joint_index] += offset
        seeds.append(np.clip(seed, lower, upper))

    def residual(q):
        work.qpos[:] = initial_qpos
        work.qpos[qpos_adr] = q
        mujoco.mj_forward(model, work)
        position_error = target_position - work.site_xpos[site_id]
        rotation_error = Rotation.from_matrix(
            target_rotation @ work.site_xmat[site_id].reshape(3, 3).T
        ).as_rotvec()
        return position_error, rotation_error

    best_cost = float("inf")
    best_errors = None
    collision_reason = None
    solutions = []
    rotation_scale = 0.12  # 1 radian of orientation error equals 0.12 m in the search cost.
    for seed in seeds:
        q = seed.copy()
        for _ in range(350):
            p_error, r_error = residual(q)
            p_norm, r_norm = np.linalg.norm(p_error), np.linalg.norm(r_error)
            cost = p_norm**2 + (rotation_scale * r_norm)**2
            if cost < best_cost:
                best_cost, best_errors = cost, (p_norm, r_norm)
            if p_norm <= position_tolerance and r_norm <= orientation_tolerance:
                break

            jacp = np.zeros((3, model.nv))
            jacr = np.zeros((3, model.nv))
            mujoco.mj_jacSite(model, work, jacp, jacr, site_id)
            jac = np.vstack((jacp[:, dof_adr], rotation_scale * jacr[:, dof_adr]))
            error = np.concatenate((p_error, rotation_scale * r_error))
            damping = 0.04
            step = jac.T @ np.linalg.solve(jac @ jac.T + damping**2 * np.eye(6), error)
            step_norm = np.linalg.norm(step)
            if step_norm > 0.18:
                step *= 0.18 / step_norm
            accepted = False
            for factor in (1.0, 0.5, 0.25, 0.125):
                candidate = np.clip(q + factor * step, lower, upper)
                if np.allclose(candidate, q, atol=1e-9):
                    continue
                next_p, next_r = residual(candidate)
                next_cost = np.dot(next_p, next_p) + rotation_scale**2 * np.dot(next_r, next_r)
                if next_cost < cost - 1e-12:
                    q, accepted = candidate, True
                    break
            if not accepted:
                break

        p_error, r_error = residual(q)
        if np.linalg.norm(p_error) > position_tolerance or np.linalg.norm(r_error) > orientation_tolerance:
            continue
        if check_path:
            hit = path_collision(model, work, initial_qpos, q_start, q,
                                 qpos_adr, target_object_body_id)
            if hit:
                collision_reason = hit
                continue
        solutions.append(q.copy())

    if not solutions:
        p_best, r_best = best_errors
        detail = collision_reason or f"best position error {p_best:.4f} m, rotation error {r_best:.3f} rad"
        raise RuntimeError(f"No collision-free palm pose IK solution: {detail}")
    if return_candidates:
        return sorted(solutions, key=lambda q: np.linalg.norm(q - q_start))
    return min(solutions, key=lambda q: np.linalg.norm(q - q_start))


def run_motion(model, data, viewer, start_q, goal_q, actuator_ids, dof_adr,
               palm_site_id, target, duration, settle, tolerance, realtime):
    dt = model.opt.timestep
    steps = max(1, round((duration + settle) / dt))
    sync_every = max(1, round((1 / 60) / dt))
    start_wall = time.monotonic()
    completed = True
    servo_gain = model.actuator_gainprm[actuator_ids, 0]
    ctrl_lower = model.actuator_ctrlrange[actuator_ids, 0]
    ctrl_upper = model.actuator_ctrlrange[actuator_ids, 1]

    def compensated_command(desired_q):
        # UR10e general actuators are PD position servos. The bias term offsets
        # gravity (and motion-dependent forces), avoiding steady-state sag.
        return np.clip(desired_q + data.qfrc_bias[dof_adr] / servo_gain,
                       ctrl_lower, ctrl_upper)

    for step_index in range(steps):
        if viewer is not None and not viewer.is_running():
            completed = False
            break
        elapsed = step_index * dt
        phase = min(1.0, elapsed / duration)
        blend = phase * phase * (3.0 - 2.0 * phase)
        desired_q = start_q + blend * (goal_q - start_q)
        if viewer is None:
            data.ctrl[actuator_ids] = compensated_command(desired_q)
            mujoco.mj_step(model, data)
        else:
            with viewer.lock():
                data.ctrl[actuator_ids] = compensated_command(desired_q)
                mujoco.mj_step(model, data)
            if step_index % sync_every == 0:
                viewer.sync()
                if realtime:
                    time.sleep(max(0.0, start_wall + elapsed - time.monotonic()))

    if viewer is not None and viewer.is_running():
        viewer.sync()
    if not completed:
        print("查看器已关闭，运动提前结束。")
        return False

    actual = data.site_xpos[palm_site_id].copy()
    error = float(np.linalg.norm(target - actual))
    print(f"实际掌心位置: {np.array2string(actual, precision=4)} m")
    print(f"目标位置误差: {error:.4f} m（容差 {tolerance:.4f} m）")
    if viewer is not None:
        print("查看器保持打开；关闭窗口或按 Ctrl+C 退出。")
        while viewer.is_running():
            with viewer.lock():
                data.ctrl[actuator_ids] = compensated_command(goal_q)
                mujoco.mj_step(model, data)
            viewer.sync()
            time.sleep(dt)
    return error <= tolerance


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--target", nargs=3, type=float, metavar=("X", "Y", "Z"),
                        required=True, help="掌心目标世界坐标，单位米")
    parser.add_argument("--duration", type=float, default=4.0, help="移动时间，秒")
    parser.add_argument("--settle", type=float, default=2.0, help="到达后稳定时间，秒")
    parser.add_argument("--tolerance", type=float, default=0.01, help="到位容差，米")
    parser.add_argument("--check-only", action="store_true", help="只求逆运动学，不打开界面")
    parser.add_argument("--headless", action="store_true", help="运行仿真但不打开界面")
    args = parser.parse_args()
    if args.duration <= 0 or args.settle < 0 or args.tolerance <= 0:
        parser.error("duration 和 tolerance 必须为正，settle 不能为负")
    target = np.asarray(args.target, dtype=float)
    if not np.all(np.isfinite(target)):
        parser.error("目标坐标必须是有限数字")

    model = mujoco.MjModel.from_xml_path(str(SCENE))
    data = mujoco.MjData(model)
    home_id = named_id(model, mujoco.mjtObj.mjOBJ_KEY, "home")
    mujoco.mj_resetDataKeyframe(model, data, home_id)
    mujoco.mj_forward(model, data)

    palm_site_id = named_id(model, mujoco.mjtObj.mjOBJ_SITE, PALM_SITE)
    target_object_body_id = named_id(model, mujoco.mjtObj.mjOBJ_BODY, "target_object")
    joint_ids = [named_id(model, mujoco.mjtObj.mjOBJ_JOINT, n) for n in ARM_JOINTS]
    actuator_ids = np.array(
        [named_id(model, mujoco.mjtObj.mjOBJ_ACTUATOR, n) for n in ARM_ACTUATORS]
    )
    gain = model.actuator_gainprm[actuator_ids, 0]
    if (np.any(gain <= 0)
            or not np.allclose(model.actuator_biasprm[actuator_ids, 1], -gain)
            or not np.allclose(model.actuator_gear[actuator_ids, 0], 1)):
        raise RuntimeError("UR10e 执行器参数不是预期的位置伺服形式")
    qpos_adr = np.array([model.jnt_qposadr[j] for j in joint_ids])
    dof_adr = np.array([model.jnt_dofadr[j] for j in joint_ids])
    start_q = data.qpos[qpos_adr].copy()
    lower = np.maximum(model.jnt_range[joint_ids, 0], model.actuator_ctrlrange[actuator_ids, 0])
    upper = np.minimum(model.jnt_range[joint_ids, 1], model.actuator_ctrlrange[actuator_ids, 1])
    if np.any(lower >= upper):
        raise RuntimeError("机械臂关节范围与执行器控制范围不一致")
    initial_qpos = data.qpos.copy()
    start_palm = data.site_xpos[palm_site_id].copy()
    print(f"起始掌心位置: {np.array2string(start_palm, precision=4)} m")
    print(f"目标掌心位置: {np.array2string(target, precision=4)} m")

    try:
        goal_q = solve_palm_ik(model, initial_qpos, start_q, target, palm_site_id,
                               qpos_adr, dof_adr, lower, upper, target_object_body_id,
                               min(args.tolerance / 3.0, 0.003))
    except RuntimeError as exc:
        print(f"[未执行] {exc}")
        return 2
    print(f"求解关节角(rad): {np.array2string(goal_q, precision=4)}")

    # Verify the predicted final palm location without altering live simulation data.
    prediction = mujoco.MjData(model)
    prediction.qpos[:] = initial_qpos
    prediction.qpos[qpos_adr] = goal_q
    mujoco.mj_forward(model, prediction)
    print(f"逆运动学预测误差: {np.linalg.norm(target - prediction.site_xpos[palm_site_id]):.4f} m")
    if args.check_only:
        return 0

    if args.headless:
        reached = run_motion(model, data, None, start_q, goal_q, actuator_ids, dof_adr,
                             palm_site_id, target, args.duration, args.settle,
                             args.tolerance, False)
    else:
        with mujoco.viewer.launch_passive(model, data) as viewer:
            # Green sphere shows the requested palm-center position.
            with viewer.lock():
                mujoco.mjv_initGeom(
                    viewer.user_scn.geoms[0],
                    type=mujoco.mjtGeom.mjGEOM_SPHERE,
                    size=[0.015, 0, 0],
                    pos=target,
                    mat=np.eye(3).flatten(),
                    rgba=[0.1, 0.9, 0.1, 0.8],
                )
                viewer.user_scn.ngeom = 1
            viewer.sync()
            reached = run_motion(model, data, viewer, start_q, goal_q, actuator_ids,
                                 dof_adr,
                                 palm_site_id, target, args.duration, args.settle,
                                 args.tolerance, True)
    return 0 if reached else 2


if __name__ == "__main__":
    raise SystemExit(main())
