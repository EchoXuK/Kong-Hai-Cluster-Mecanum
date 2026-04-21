from typing import NamedTuple, Tuple

import jax.numpy as jnp
import numpy as np


# MuJoCo XML actuator order in Car.xml. All controller outputs use this order.
MOTOR_LABELS = ("FL", "FR", "BL", "BR")
ACTUATOR_NAMES = (
    "front_left_wheel_rolling_joint",
    "front_right_wheel_rolling_joint",
    "back_left_wheel_rolling_joint",
    "back_right_wheel_rolling_joint",
)
ACTION_MODES = ("motor_torque", "twist_body", "wrench_body")


class MecanumParams(NamedTuple):
    """SE(2) mecanum platform parameters.

    Motor order is always [FL, FR, BL, BR].
    """

    mass: float
    inertia_z: float
    wheel_radius: float
    lx: float
    ly: float
    max_torque: float
    damping: jnp.ndarray
    k_p: jnp.ndarray
    k_v: jnp.ndarray
    k_R: float
    k_omega: float
    k_twist: jnp.ndarray
    max_twist: jnp.ndarray


def create_default_params() -> MecanumParams:
    """Conservative defaults aligned with the current Car.xml literals."""

    return MecanumParams(
        mass=3.68,
        inertia_z=0.2507340146,
        wheel_radius=0.0315,
        lx=0.099,
        ly=0.08875,
        max_torque=0.5,
        damping=jnp.array([8.0, 12.0, 1.5], dtype=jnp.float32),
        # Pose outer-loop gains. These produce desired body twist, not wrench.
        k_p=jnp.array([2.0, 2.0], dtype=jnp.float32),
        k_v=jnp.array([0.2, 0.2], dtype=jnp.float32),
        k_R=4.0,
        k_omega=0.5,
        # Velocity inner-loop gains: [vx, vy, omega].
        k_twist=jnp.array([16.0, 16.0, 10.0], dtype=jnp.float32),
        max_twist=jnp.array([1.0, 0.8, 2.0], dtype=jnp.float32),
    )


def create_params_from_mujoco_model(model, data=None) -> MecanumParams:
    """Create params from MuJoCo model metadata where it is reliable.

    Geometry still comes from the current XML constants. Mass and torque limits
    are read from MuJoCo. If `data` is supplied after `mj_forward`, yaw inertia
    is approximated by summing body inertias plus parallel-axis terms.
    """

    params = create_default_params()
    mass = float(np.sum(model.body_mass))
    ctrlrange = np.asarray(model.actuator_ctrlrange, dtype=np.float64)
    max_torque = float(np.min(np.abs(ctrlrange)))

    inertia_z = params.inertia_z
    if data is not None:
        base_id = -1
        try:
            import mujoco

            base_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, "base")
        except Exception:
            base_id = -1
        if base_id >= 0 and hasattr(data, "xipos"):
            origin = np.asarray(data.xipos[base_id], dtype=np.float64)
            iz = 0.0
            for body_id in range(model.nbody):
                body_mass = float(model.body_mass[body_id])
                if body_mass <= 0.0:
                    continue
                p = np.asarray(data.xipos[body_id], dtype=np.float64) - origin
                iz += float(model.body_inertia[body_id, 2]) + body_mass * float(
                    p[0] * p[0] + p[1] * p[1]
                )
            inertia_z = iz

    return params._replace(mass=mass, inertia_z=inertia_z, max_torque=max_torque)


def get_actuator_ids(model):
    """Return MuJoCo actuator ids in controller order [FL, FR, BL, BR]."""

    import mujoco

    ids = [
        mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_ACTUATOR, name)
        for name in ACTUATOR_NAMES
    ]
    if any(i < 0 for i in ids):
        missing = [name for name, idx in zip(ACTUATOR_NAMES, ids) if idx < 0]
        raise ValueError(f"missing required actuators: {missing}")
    return np.asarray(ids, dtype=np.int32)


def assert_model_actuator_order(model) -> None:
    """Fail fast if Car.xml actuator order drifts away from controller order."""

    import mujoco

    actual = tuple(
        mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_ACTUATOR, i)
        for i in range(model.nu)
    )
    if actual != ACTUATOR_NAMES:
        raise ValueError(
            "controller expects actuator order "
            f"{ACTUATOR_NAMES}, but MuJoCo model has {actual}"
        )


def get_rotation_matrix(theta: float) -> jnp.ndarray:
    c, s = jnp.cos(theta), jnp.sin(theta)
    return jnp.array([[c, -s], [s, c]])


def wrap_angle(angle: float) -> float:
    return jnp.arctan2(jnp.sin(angle), jnp.cos(angle))


def so2_error(theta: float, theta_des: float) -> float:
    """Current-minus-desired SO(2) error in [-pi, pi]."""

    return wrap_angle(theta - theta_des)


def pose_error_to_target(theta: float, pos: jnp.ndarray, pos_des: jnp.ndarray) -> jnp.ndarray:
    """Target-minus-current position error expressed in the body frame."""

    return get_rotation_matrix(theta).T @ (pos_des - pos)


def world_to_body_velocity(theta: float, vel_global: jnp.ndarray) -> jnp.ndarray:
    return get_rotation_matrix(theta).T @ vel_global


def body_to_world_velocity(theta: float, vel_body: jnp.ndarray) -> jnp.ndarray:
    return get_rotation_matrix(theta) @ vel_body


def _check_action_shape(action: jnp.ndarray, expected_shape: Tuple[int, ...], name: str) -> None:
    if tuple(action.shape) != expected_shape:
        raise ValueError(f"{name} expected shape {expected_shape}, got {tuple(action.shape)}")


def get_rl_observations(
    pos: jnp.ndarray,
    theta: float,
    vel_global: jnp.ndarray,
    omega: float,
    pos_des: jnp.ndarray,
    theta_des: float,
) -> jnp.ndarray:
    """Yaw-invariant observation for policy input.

    Layout:
    [target_position_error_body(2), velocity_body(2), sin(theta_err),
     cos(theta_err), omega]
    """

    err_pos_body = pose_error_to_target(theta, pos, pos_des)
    vel_body = world_to_body_velocity(theta, vel_global)
    theta_err = wrap_angle(theta_des - theta)
    return jnp.concatenate(
        [
            err_pos_body,
            vel_body,
            jnp.array([jnp.sin(theta_err), jnp.cos(theta_err), omega]),
        ]
    )


def wrench_matrix(params: MecanumParams) -> jnp.ndarray:
    """Map motor torques [FL, FR, BL, BR] to body wrench [Fx, Fy, tau_z]."""

    r = params.wheel_radius
    L = params.lx + params.ly
    return (1.0 / r) * jnp.array(
        [
            [1.0, 1.0, 1.0, 1.0],
            [-1.0, 1.0, 1.0, -1.0],
            [-L, L, -L, L],
        ],
        dtype=jnp.float32,
    )


def motor_torques_to_wrench(params: MecanumParams, motor_torques: jnp.ndarray) -> jnp.ndarray:
    return wrench_matrix(params) @ motor_torques


def allocate_wrench(params: MecanumParams, wrench_body: jnp.ndarray) -> jnp.ndarray:
    motor_commands, _ = allocate_wrench_with_debug(params, wrench_body)
    return motor_commands


def allocate_wrench_with_debug(
    params: MecanumParams, wrench_body: jnp.ndarray
) -> Tuple[jnp.ndarray, jnp.ndarray]:
    """Allocate body wrench to motors with yaw priority.

    Motor order is [FL, FR, BL, BR]. Debug layout:
    [xy_scale, yaw_clipped, motor_clipped, max_abs_u, max_abs_u_xy].
    """

    F_x, F_y, tau_z = wrench_body[0], wrench_body[1], wrench_body[2]
    r = params.wheel_radius
    L = params.lx + params.ly
    U_max = params.max_torque

    u_yaw = (tau_z * r / (4.0 * L)) * jnp.array([-1.0, 1.0, -1.0, 1.0])
    u_yaw_clipped = jnp.clip(u_yaw, -U_max, U_max)
    u_rem = U_max - jnp.abs(u_yaw_clipped)

    u_xy = (r / 4.0) * jnp.array(
        [
            F_x - F_y,
            F_x + F_y,
            F_x + F_y,
            F_x - F_y,
        ]
    )
    scale_factors = u_rem / (jnp.abs(u_xy) + 1e-8)
    xy_scale = jnp.clip(jnp.min(scale_factors), 0.0, 1.0)

    motor_commands = jnp.clip(u_yaw_clipped + xy_scale * u_xy, -U_max, U_max)
    yaw_clipped = jnp.where(jnp.any(jnp.abs(u_yaw) > (U_max + 1e-6)), 1.0, 0.0)
    motor_clipped = jnp.where(
        jnp.any(jnp.abs(motor_commands) >= (U_max - 1e-6)), 1.0, 0.0
    )
    alloc_debug = jnp.array(
        [
            xy_scale,
            yaw_clipped,
            motor_clipped,
            jnp.max(jnp.abs(motor_commands)),
            jnp.max(jnp.abs(u_xy)),
        ]
    )
    return motor_commands, alloc_debug


# Backward-compatible names used by older scripts.
prioritized_allocation = allocate_wrench
prioritized_allocation_with_debug = allocate_wrench_with_debug


def motor_torque_action(
    params: MecanumParams, action: jnp.ndarray, normalized: bool = True
) -> jnp.ndarray:
    """Direct motor interface. Action/output order is [FL, FR, BL, BR]."""

    _check_action_shape(action, (4,), "motor_torque action")
    if normalized:
        return params.max_torque * jnp.clip(action, -1.0, 1.0)
    return jnp.clip(action, -params.max_torque, params.max_torque)


def wrench_body_action(
    params: MecanumParams, action: jnp.ndarray, normalized: bool = True
) -> Tuple[jnp.ndarray, jnp.ndarray]:
    """Optional RL interface for direct body wrench commands."""

    _check_action_shape(action, (3,), "wrench_body action")
    if normalized:
        max_force = 4.0 * params.max_torque / params.wheel_radius
        max_tau = 4.0 * (params.lx + params.ly) * params.max_torque / params.wheel_radius
        wrench = jnp.clip(action, -1.0, 1.0) * jnp.array(
            [max_force, max_force, max_tau]
        )
    else:
        wrench = action
    return allocate_wrench_with_debug(params, wrench)


def twist_body_controller_with_debug(
    params: MecanumParams,
    theta: float,
    vel_global: jnp.ndarray,
    omega: float,
    twist_des_body: jnp.ndarray,
) -> Tuple[jnp.ndarray, jnp.ndarray]:
    """Track body twist [vx, vy, omega] and return motor torque.

    Debug layout:
    [twist_des(3), twist_meas(3), twist_err(3), wrench_des(3), alloc_debug(5)].
    """

    twist_des_body = jnp.clip(twist_des_body, -params.max_twist, params.max_twist)
    vel_body = world_to_body_velocity(theta, vel_global)
    twist_body = jnp.array([vel_body[0], vel_body[1], omega])
    twist_err = twist_des_body - twist_body

    # P-on-velocity plus viscous feedforward estimate. Unknown damping should be
    # identified or randomized, not treated as exact truth.
    wrench_des = jnp.array(
        [
            params.mass * params.k_twist[0] * twist_err[0]
            + params.damping[0] * twist_des_body[0],
            params.mass * params.k_twist[1] * twist_err[1]
            + params.damping[1] * twist_des_body[1],
            params.inertia_z * params.k_twist[2] * twist_err[2]
            + params.damping[2] * twist_des_body[2],
        ]
    )
    motor_commands, alloc_debug = allocate_wrench_with_debug(params, wrench_des)
    debug = jnp.concatenate(
        [twist_des_body, twist_body, twist_err, wrench_des, alloc_debug]
    )
    return motor_commands, debug


def twist_body_controller(
    params: MecanumParams,
    theta: float,
    vel_global: jnp.ndarray,
    omega: float,
    twist_des_body: jnp.ndarray,
) -> jnp.ndarray:
    motor_commands, _ = twist_body_controller_with_debug(
        params, theta, vel_global, omega, twist_des_body
    )
    return motor_commands


def twist_body_action(
    params: MecanumParams,
    theta: float,
    vel_global: jnp.ndarray,
    omega: float,
    action: jnp.ndarray,
    normalized: bool = True,
) -> Tuple[jnp.ndarray, jnp.ndarray]:
    _check_action_shape(action, (3,), "twist_body action")
    if normalized:
        twist_des = jnp.clip(action, -1.0, 1.0) * params.max_twist
    else:
        twist_des = action
    return twist_body_controller_with_debug(
        params, theta, vel_global, omega, twist_des
    )


def control_from_action(
    params: MecanumParams,
    action: jnp.ndarray,
    mode: str,
    theta: float = 0.0,
    vel_global: jnp.ndarray = jnp.zeros(2),
    omega: float = 0.0,
    normalized: bool = True,
) -> Tuple[jnp.ndarray, jnp.ndarray]:
    """String-dispatch helper for RL environments.

    This wrapper is intentionally not meant for `jax.jit`; jit the specific
    mode functions directly in high-throughput rollouts.
    """

    if mode == "motor_torque":
        ctrl = motor_torque_action(params, action, normalized=normalized)
        debug = jnp.concatenate(
            [
                jnp.array([0.0]),  # mode id placeholder for logs
                ctrl,
                motor_torques_to_wrench(params, ctrl),
            ]
        )
        return ctrl, debug
    if mode == "twist_body":
        return twist_body_action(
            params, theta, vel_global, omega, action, normalized=normalized
        )
    if mode == "wrench_body":
        return wrench_body_action(params, action, normalized=normalized)
    raise ValueError(f"unknown action mode {mode!r}; expected one of {ACTION_MODES}")


def write_motor_ctrl(data, motor_ctrl, actuator_ids=None) -> None:
    """Write motor torques to MuJoCo data in controller order."""

    ctrl_np = np.asarray(motor_ctrl, dtype=np.float64)
    if ctrl_np.shape != (4,):
        raise ValueError(f"motor ctrl expected shape (4,), got {ctrl_np.shape}")
    if actuator_ids is None:
        data.ctrl[:] = ctrl_np
    else:
        data.ctrl[np.asarray(actuator_ids, dtype=np.int32)] = ctrl_np


def se2_pose_to_twist(
    params: MecanumParams,
    pos: jnp.ndarray,
    theta: float,
    vel_global: jnp.ndarray,
    omega: float,
    pos_des: jnp.ndarray,
    theta_des: float,
    vel_des: jnp.ndarray = jnp.zeros(2),
    omega_des: float = 0.0,
) -> jnp.ndarray:
    """SE(2) outer loop: pose target -> desired body twist."""

    err_pos_body = pose_error_to_target(theta, pos, pos_des)
    vel_body = world_to_body_velocity(theta, vel_global)
    vel_des_body = world_to_body_velocity(theta, vel_des)
    theta_err = wrap_angle(theta_des - theta)

    v_cmd_body = vel_des_body + params.k_p * err_pos_body - params.k_v * vel_body
    omega_cmd = omega_des + params.k_R * theta_err - params.k_omega * omega
    twist_des = jnp.array([v_cmd_body[0], v_cmd_body[1], omega_cmd])
    return jnp.clip(twist_des, -params.max_twist, params.max_twist)


def se2_mecanum_controller_with_debug(
    params: MecanumParams,
    pos: jnp.ndarray,
    theta: float,
    vel_global: jnp.ndarray,
    omega: float,
    pos_des: jnp.ndarray,
    theta_des: float,
    vel_des: jnp.ndarray = jnp.zeros(2),
    omega_des: float = 0.0,
    acc_des: jnp.ndarray = jnp.zeros(2),
    alpha_des: float = 0.0,
) -> Tuple[jnp.ndarray, jnp.ndarray]:
    """Pose controller compatibility wrapper.

    `acc_des` and `alpha_des` are accepted for older call sites; the stable path
    is pose outer-loop -> twist inner-loop.
    """

    del acc_des, alpha_des
    twist_des = se2_pose_to_twist(
        params, pos, theta, vel_global, omega, pos_des, theta_des, vel_des, omega_des
    )
    motor_commands, twist_debug = twist_body_controller_with_debug(
        params, theta, vel_global, omega, twist_des
    )
    e_p_body = pose_error_to_target(theta, pos, pos_des)
    e_theta = wrap_angle(theta_des - theta)
    pose_debug = jnp.array(
        [jnp.linalg.norm(e_p_body), e_theta, jnp.linalg.norm(twist_debug[6:9])]
    )
    return motor_commands, jnp.concatenate([pose_debug, twist_debug])


def se2_mecanum_controller(
    params: MecanumParams,
    pos: jnp.ndarray,
    theta: float,
    vel_global: jnp.ndarray,
    omega: float,
    pos_des: jnp.ndarray,
    theta_des: float,
    vel_des: jnp.ndarray = jnp.zeros(2),
    omega_des: float = 0.0,
    acc_des: jnp.ndarray = jnp.zeros(2),
    alpha_des: float = 0.0,
) -> jnp.ndarray:
    motor_commands, _ = se2_mecanum_controller_with_debug(
        params,
        pos,
        theta,
        vel_global,
        omega,
        pos_des,
        theta_des,
        vel_des,
        omega_des,
        acc_des,
        alpha_des,
    )
    return motor_commands


def test_saturation_crash_defense():
    params = create_default_params()
    wrench_des = jnp.array([800.0, -600.0, 5.0])

    u_smart, debug = allocate_wrench_with_debug(params, wrench_des)
    actual_wrench = motor_torques_to_wrench(params, u_smart)
    print("motor order:", MOTOR_LABELS)
    print("desired wrench:", wrench_des.tolist())
    print("allocated motor torque:", u_smart.tolist())
    print("actual wrench after saturation:", actual_wrench.tolist())
    print("allocation debug:", debug.tolist())


if __name__ == "__main__":
    test_saturation_crash_defense()
