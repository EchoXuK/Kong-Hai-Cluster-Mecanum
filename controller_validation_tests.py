import argparse
import os

os.environ["JAX_PLATFORM_NAME"] = "cpu"
os.environ["JAX_PLATFORMS"] = "cpu"
os.environ.setdefault("CUDA_VISIBLE_DEVICES", "")
os.environ.setdefault("MUJOCO_GL", "egl")

import jax.numpy as jnp
import mujoco
import numpy as np

from lee_controller_SE2 import (
    ACTUATOR_NAMES,
    assert_model_actuator_order,
    control_from_action,
    create_default_params,
    create_params_from_mujoco_model,
    get_actuator_ids,
    motor_torque_action,
    motor_torques_to_wrench,
    twist_body_controller,
    allocate_wrench,
    write_motor_ctrl,
)


def assert_close(name, actual, expected, atol=1e-5):
    actual = np.asarray(actual, dtype=np.float64)
    expected = np.asarray(expected, dtype=np.float64)
    if not np.allclose(actual, expected, atol=atol, rtol=0.0):
        raise AssertionError(f"{name}: actual={actual}, expected={expected}, atol={atol}")


def assert_positive(name, value, threshold):
    if not float(value) > threshold:
        raise AssertionError(f"{name}: value={value} <= threshold={threshold}")


def yaw_from_quat(q):
    w, x, y, z = q
    return float(np.arctan2(2.0 * (w * z + x * y), 1.0 - 2.0 * (y * y + z * z)))


def body_velocity(data):
    theta = yaw_from_quat(data.qpos[3:7])
    c, s = np.cos(theta), np.sin(theta)
    rot = np.array([[c, -s], [s, c]], dtype=np.float64)
    return rot.T @ np.asarray(data.qvel[:2], dtype=np.float64), float(data.qvel[5])


def run_constant_ctrl(model, ctrl, steps):
    data = mujoco.MjData(model)
    mujoco.mj_forward(model, data)
    for _ in range(steps):
        write_motor_ctrl(data, ctrl)
        mujoco.mj_step(model, data)
    vel_body, omega = body_velocity(data)
    return data, vel_body, omega


def test_algebra():
    params = create_default_params()
    forward = motor_torques_to_wrench(params, jnp.array([1.0, 1.0, 1.0, 1.0]))
    left = motor_torques_to_wrench(params, jnp.array([-1.0, 1.0, 1.0, -1.0]))
    ccw = motor_torques_to_wrench(params, jnp.array([-1.0, 1.0, -1.0, 1.0]))

    assert_positive("forward Fx", forward[0], 100.0)
    assert_close("forward lateral/yaw", forward[1:], [0.0, 0.0], atol=1e-5)
    assert_positive("left Fy", left[1], 100.0)
    assert_close("left forward/yaw", [left[0], left[2]], [0.0, 0.0], atol=1e-5)
    assert_positive("ccw yaw", ccw[2], 20.0)
    assert_close("ccw translation", ccw[:2], [0.0, 0.0], atol=1e-5)

    for desired in (
        jnp.array([1.0, 0.0, 0.0]),
        jnp.array([0.0, 1.0, 0.0]),
        jnp.array([0.0, 0.0, 1.0]),
    ):
        ctrl = allocate_wrench(params, desired)
        actual = motor_torques_to_wrench(params, ctrl)
        assert_close(f"allocate {desired.tolist()}", actual, desired, atol=2e-5)


def test_action_contracts():
    params = create_default_params()
    ctrl = motor_torque_action(params, jnp.array([2.0, -2.0, 0.5, 0.0]))
    assert_close("motor action clip", ctrl, [0.5, -0.5, 0.25, 0.0])

    ctrl2, debug2 = control_from_action(
        params, jnp.array([1.0, 0.0, -1.0]), "twist_body", normalized=True
    )
    if np.asarray(ctrl2).shape != (4,) or np.asarray(debug2).shape[0] != 17:
        raise AssertionError("twist_body action returned unexpected shapes")

    for bad_action, mode in (
        (jnp.zeros(3), "motor_torque"),
        (jnp.zeros(4), "twist_body"),
    ):
        try:
            control_from_action(params, bad_action, mode)
        except ValueError:
            pass
        else:
            raise AssertionError(f"{mode} accepted bad shape {bad_action.shape}")


def test_model_contract(xml_path):
    model = mujoco.MjModel.from_xml_path(xml_path)
    data = mujoco.MjData(model)
    mujoco.mj_forward(model, data)
    assert_model_actuator_order(model)
    ids = get_actuator_ids(model)
    assert_close("actuator ids", ids, np.arange(4), atol=0.0)

    actual_names = tuple(
        mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_ACTUATOR, i)
        for i in range(model.nu)
    )
    if actual_names != ACTUATOR_NAMES:
        raise AssertionError(f"actuator names drifted: {actual_names}")

    params = create_params_from_mujoco_model(model, data)
    assert_close("model mass", [params.mass], [3.68], atol=1e-8)
    assert_close("model max torque", [params.max_torque], [0.5], atol=1e-8)
    assert_positive("model yaw inertia estimate", params.inertia_z, 0.22)
    return model, params


def test_mujoco_basis(model, steps):
    cases = (
        ("forward", np.array([0.2, 0.2, 0.2, 0.2]), 0, 0.4),
        ("left", np.array([-0.2, 0.2, 0.2, -0.2]), 1, 0.15),
        ("ccw", np.array([-0.2, 0.2, -0.2, 0.2]), 2, 1.0),
    )
    for name, ctrl, axis, threshold in cases:
        _, vel_body, omega = run_constant_ctrl(model, ctrl, steps)
        value = omega if axis == 2 else vel_body[axis]
        assert_positive(f"mujoco basis {name}", value, threshold)


def test_twist_rollout(model, params, steps):
    cases = (
        ("vx", jnp.array([0.6, 0.0, 0.0]), 0, 0.35),
        ("vy", jnp.array([0.0, 0.35, 0.0]), 1, 0.16),
        ("yaw", jnp.array([0.0, 0.0, 1.0]), 2, 0.45),
    )
    for name, twist_des, axis, threshold in cases:
        data = mujoco.MjData(model)
        mujoco.mj_forward(model, data)
        for _ in range(steps):
            theta = yaw_from_quat(data.qpos[3:7])
            ctrl = twist_body_controller(
                params,
                theta,
                jnp.asarray(data.qvel[:2]),
                float(data.qvel[5]),
                twist_des,
            )
            write_motor_ctrl(data, ctrl)
            mujoco.mj_step(model, data)
        vel_body, omega = body_velocity(data)
        if not np.all(np.isfinite(data.qpos)) or not np.all(np.isfinite(data.qvel)):
            raise AssertionError(f"{name} rollout produced non-finite state")
        value = omega if axis == 2 else vel_body[axis]
        assert_positive(f"twist rollout {name}", value, threshold)
        if np.max(np.abs(data.ctrl)) > params.max_torque + 1e-9:
            raise AssertionError(f"{name} rollout exceeded torque range: {data.ctrl}")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--xml", default="Car.xml")
    parser.add_argument("--basis-steps", type=int, default=500)
    parser.add_argument("--twist-steps", type=int, default=800)
    args = parser.parse_args()

    print("[TEST] algebra")
    test_algebra()
    print("[TEST] action contracts")
    test_action_contracts()
    print("[TEST] model contract")
    model, params = test_model_contract(args.xml)
    print("[TEST] mujoco basis")
    test_mujoco_basis(model, args.basis_steps)
    print("[TEST] twist rollout")
    test_twist_rollout(model, params, args.twist_steps)
    print("[OK] controller validation passed")


if __name__ == "__main__":
    main()
