import argparse
import json
import os
from datetime import datetime

os.environ.setdefault("MUJOCO_GL", "egl")
os.environ.setdefault("JAX_PLATFORM_NAME", "cpu")
os.environ.setdefault("JAX_PLATFORMS", "cpu")

import jax.numpy as jnp
import mujoco
import numpy as np

from lee_controller_SE2 import (
    create_params_from_mujoco_model,
    motor_torques_to_wrench,
    write_motor_ctrl,
)


def yaw_from_quat(q):
    w, x, y, z = q
    return float(np.arctan2(2.0 * (w * z + x * y), 1.0 - 2.0 * (y * y + z * z)))


def body_velocity(data):
    theta = yaw_from_quat(data.qpos[3:7])
    c, s = np.cos(theta), np.sin(theta)
    rot = np.array([[c, -s], [s, c]], dtype=np.float64)
    return rot.T @ np.asarray(data.qvel[:2], dtype=np.float64), float(data.qvel[5])


def fit_slope(t, y):
    t = np.asarray(t, dtype=np.float64)
    y = np.asarray(y, dtype=np.float64)
    if len(t) < 3 or np.allclose(y, y[0]):
        return 0.0
    return float(np.polyfit(t, y, 1)[0])


def fit_decay_rate(t, y):
    t = np.asarray(t, dtype=np.float64)
    y = np.abs(np.asarray(y, dtype=np.float64))
    mask = y > max(1e-4, 0.05 * float(np.max(y)))
    if int(np.sum(mask)) < 5:
        return 0.0
    slope = fit_slope(t[mask], np.log(y[mask]))
    return max(0.0, -slope)


def run_probe(model, ctrl, settle_steps, push_steps, coast_steps):
    data = mujoco.MjData(model)
    mujoco.mj_forward(model, data)
    dt = float(model.opt.timestep)
    push = []
    coast = []

    for _ in range(settle_steps):
        write_motor_ctrl(data, np.zeros(4))
        mujoco.mj_step(model, data)

    for step in range(push_steps):
        write_motor_ctrl(data, ctrl)
        mujoco.mj_step(model, data)
        vel_body, omega = body_velocity(data)
        push.append((step * dt, vel_body[0], vel_body[1], omega))

    for step in range(coast_steps):
        write_motor_ctrl(data, np.zeros(4))
        mujoco.mj_step(model, data)
        vel_body, omega = body_velocity(data)
        coast.append((step * dt, vel_body[0], vel_body[1], omega))

    return np.asarray(push, dtype=np.float64), np.asarray(coast, dtype=np.float64)


def estimate_axis(model, params, name, ctrl, axis, settle_steps, push_steps, coast_steps):
    push, coast = run_probe(model, ctrl, settle_steps, push_steps, coast_steps)
    wrench = np.asarray(motor_torques_to_wrench(params, jnp.asarray(ctrl)), dtype=np.float64)
    accel = fit_slope(push[:, 0], push[:, axis + 1])
    decay_rate = fit_decay_rate(coast[:, 0], coast[:, axis + 1])

    if axis == 0:
        effort = wrench[0]
        nominal = params.mass
        unit = "kg"
    elif axis == 1:
        effort = wrench[1]
        nominal = params.mass
        unit = "kg"
    else:
        effort = wrench[2]
        nominal = params.inertia_z
        unit = "kg*m^2"

    effective = float(effort / accel) if abs(accel) > 1e-8 else None
    damping = float(effective * decay_rate) if effective is not None else None
    return {
        "name": name,
        "ctrl_FL_FR_BL_BR": [float(x) for x in ctrl],
        "wrench_Fx_Fy_tau": [float(x) for x in wrench],
        "axis": ["vx", "vy", "omega"][axis],
        "initial_accel": float(accel),
        "effective_inertia_or_mass": effective,
        "nominal_from_xml": float(nominal),
        "unit": unit,
        "coast_decay_rate": float(decay_rate),
        "rough_viscous_damping": damping,
        "final_push_velocity": float(push[-1, axis + 1]),
        "final_coast_velocity": float(coast[-1, axis + 1]),
    }


def main():
    parser = argparse.ArgumentParser(description="Rough physical parameter probes for Car.xml")
    parser.add_argument("--xml", default="Car.xml")
    parser.add_argument("--torque", type=float, default=0.12)
    parser.add_argument("--settle-steps", type=int, default=250)
    parser.add_argument("--push-steps", type=int, default=80)
    parser.add_argument("--coast-steps", type=int, default=240)
    parser.add_argument("--out", default="")
    args = parser.parse_args()

    model = mujoco.MjModel.from_xml_path(args.xml)
    data = mujoco.MjData(model)
    mujoco.mj_forward(model, data)
    params = create_params_from_mujoco_model(model, data)
    u = float(args.torque)

    result = {
        "timestamp": datetime.now().isoformat(timespec="seconds"),
        "xml": args.xml,
        "note": (
            "These are local effective parameters from short MuJoCo probes, "
            "not ground-truth measured hardware values. Use them as controller "
            "initialization and domain-randomization centers."
        ),
        "model_nominal": {
            "mass": float(params.mass),
            "inertia_z": float(params.inertia_z),
            "max_torque": float(params.max_torque),
            "wheel_radius": float(params.wheel_radius),
            "lx": float(params.lx),
            "ly": float(params.ly),
        },
        "probes": [
            estimate_axis(
                model,
                params,
                "forward",
                np.array([u, u, u, u], dtype=np.float64),
                0,
                args.settle_steps,
                args.push_steps,
                args.coast_steps,
            ),
            estimate_axis(
                model,
                params,
                "left",
                np.array([-u, u, u, -u], dtype=np.float64),
                1,
                args.settle_steps,
                args.push_steps,
                args.coast_steps,
            ),
            estimate_axis(
                model,
                params,
                "ccw",
                np.array([-u, u, -u, u], dtype=np.float64),
                2,
                args.settle_steps,
                args.push_steps,
                args.coast_steps,
            ),
        ],
    }

    text = json.dumps(result, indent=2, ensure_ascii=True)
    print(text)
    if args.out:
        with open(args.out, "w", encoding="utf-8") as f:
            f.write(text + "\n")


if __name__ == "__main__":
    main()
