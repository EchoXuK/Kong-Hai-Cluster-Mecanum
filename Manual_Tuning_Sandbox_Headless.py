import argparse
import json
import os
import time
from datetime import datetime

os.environ.setdefault("MUJOCO_GL", "egl")
os.environ.setdefault("MPLCONFIGDIR", "/tmp/matplotlib")

import jax.numpy as jnp
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import mujoco
import numpy as np

from lee_controller_SE2 import (
    assert_model_actuator_order,
    create_default_params,
    create_params_from_mujoco_model,
    se2_mecanum_controller,
    write_motor_ctrl,
)

try:
    import imageio.v2 as imageio
except ImportError:
    imageio = None


def get_yaw_from_quat(q):
    w, x, y, z = q[0], q[1], q[2], q[3]
    return float(np.arctan2(2.0 * (w * z + x * y), 1.0 - 2.0 * (y * y + z * z)))


def get_se2_state(mj_data):
    pos = np.array(mj_data.qpos[:2], dtype=np.float64)
    theta = get_yaw_from_quat(mj_data.qpos[3:7])
    vel = np.array(mj_data.qvel[:2], dtype=np.float64)
    omega = float(mj_data.qvel[5])
    return pos, theta, vel, omega


def make_output_dir(base_dir="tuning_outputs"):
    stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    out_dir = os.path.join(base_dir, stamp)
    os.makedirs(out_dir, exist_ok=True)
    return out_dir


def run_headless_simulation(
    xml_path,
    mode,
    steps,
    target_pos,
    target_theta,
    kp,
    kv,
    kR,
    komega,
    log_hz,
    video_fps,
    video_width,
    video_height,
    output_dir,
):
    model = mujoco.MjModel.from_xml_path(xml_path)
    data = mujoco.MjData(model)
    mujoco.mj_forward(model, data)
    assert_model_actuator_order(model)
    dt = float(model.opt.timestep)
    sim_hz = int(round(1.0 / dt))

    params = create_params_from_mujoco_model(model, data)._replace(
        k_p=jnp.array(kp, dtype=jnp.float32),
        k_v=jnp.array(kv, dtype=jnp.float32),
        k_R=float(kR),
        k_omega=float(komega),
    )

    log_every = max(1, int(round(sim_hz / log_hz)))
    render_every = max(1, int(round(sim_hz / video_fps)))

    pose_log_path = os.path.join(output_dir, "pose_log.jsonl")
    csv_path = os.path.join(output_dir, "trajectory.csv")
    video_path = os.path.join(output_dir, "simulation.mp4")

    writer = None
    renderer = None
    if imageio is not None:
        try:
            renderer = mujoco.Renderer(model, height=video_height, width=video_width)
            try:
                writer = imageio.get_writer(
                    video_path,
                    fps=video_fps,
                    codec="libx264",
                    pixelformat="yuv420p",
                )
            except Exception:
                writer = imageio.get_writer(video_path, fps=video_fps)
        except Exception as e:
            print(f"[WARN] 无法创建无头渲染上下文，已降级为无视频模式: {e}")
            writer = None
            renderer = None

    records = []
    start = time.time()

    with open(pose_log_path, "w", encoding="utf-8") as log_file:
        for step in range(steps):
            pos, theta, vel, omega = get_se2_state(data)

            motor_cmds = se2_mecanum_controller(
                params=params,
                pos=jnp.array(pos),
                theta=float(theta),
                vel_global=jnp.array(vel),
                omega=float(omega),
                pos_des=jnp.array(target_pos),
                theta_des=float(target_theta),
                vel_des=jnp.zeros(2),
                omega_des=0.0,
                acc_des=jnp.zeros(2),
                alpha_des=0.0,
            )
            motor_cmds_np = np.asarray(motor_cmds, dtype=np.float64)

            write_motor_ctrl(data, motor_cmds_np)
            mujoco.mj_step(model, data)

            pos_next, theta_next, vel_next, omega_next = get_se2_state(data)
            t = (step + 1) * dt

            rec = {
                "t": t,
                "x": float(pos_next[0]),
                "y": float(pos_next[1]),
                "yaw": float(theta_next),
                "vx": float(vel_next[0]),
                "vy": float(vel_next[1]),
                "omega": float(omega_next),
                "target_x": float(target_pos[0]),
                "target_y": float(target_pos[1]),
                "target_yaw": float(target_theta),
                "u0": float(motor_cmds_np[0]),
                "u1": float(motor_cmds_np[1]),
                "u2": float(motor_cmds_np[2]),
                "u3": float(motor_cmds_np[3]),
            }
            records.append(rec)

            if step % log_every == 0:
                line = json.dumps(rec, ensure_ascii=True)
                log_file.write(line + "\n")
                print(
                    "[POSE] "
                    f"t={t:6.3f}s x={rec['x']:+7.4f} y={rec['y']:+7.4f} "
                    f"yaw={rec['yaw']:+7.4f} vx={rec['vx']:+7.4f} vy={rec['vy']:+7.4f} "
                    f"w={rec['omega']:+7.4f}"
                )

            if writer is not None and renderer is not None and step % render_every == 0:
                renderer.update_scene(data)
                frame = renderer.render()
                writer.append_data(frame)

    if writer is not None:
        writer.close()

    elapsed = time.time() - start

    with open(csv_path, "w", encoding="utf-8") as f:
        f.write("t,x,y,yaw,vx,vy,omega,target_x,target_y,target_yaw,u0,u1,u2,u3\n")
        for r in records:
            f.write(
                f"{r['t']},{r['x']},{r['y']},{r['yaw']},{r['vx']},{r['vy']},{r['omega']},"
                f"{r['target_x']},{r['target_y']},{r['target_yaw']},{r['u0']},{r['u1']},{r['u2']},{r['u3']}\n"
            )

    return {
        "records": records,
        "dt": dt,
        "video_path": video_path if writer is not None else "",
        "pose_log_path": pose_log_path,
        "csv_path": csv_path,
        "elapsed": elapsed,
        "final_x": records[-1]["x"],
        "final_y": records[-1]["y"],
        "final_yaw": records[-1]["yaw"],
    }


def save_plots(records, mode, output_dir, target_pos, target_theta, params_used):
    t = np.array([r["t"] for r in records], dtype=np.float64)
    x = np.array([r["x"] for r in records], dtype=np.float64)
    y = np.array([r["y"] for r in records], dtype=np.float64)
    yaw = np.array([r["yaw"] for r in records], dtype=np.float64)

    yaw_target = np.full_like(yaw, target_theta)
    yaw_err = np.arctan2(np.sin(yaw - yaw_target), np.cos(yaw - yaw_target))

    fig, axes = plt.subplots(1, 3, figsize=(15, 4.5))

    axes[0].plot(t, yaw, label="Actual Yaw", linewidth=2)
    axes[0].plot(t, yaw_target, "--", label="Target Yaw", linewidth=1.5)
    axes[0].set_title("Yaw Response")
    axes[0].set_xlabel("Time (s)")
    axes[0].set_ylabel("Yaw (rad)")
    axes[0].grid(True)
    axes[0].legend()

    axes[1].plot(x, y, label="XY Trajectory", linewidth=2)
    axes[1].scatter([x[0]], [y[0]], marker="o", label="Start")
    axes[1].scatter([target_pos[0]], [target_pos[1]], marker="x", label="Target")
    axes[1].set_title("XY Trajectory")
    axes[1].set_xlabel("X (m)")
    axes[1].set_ylabel("Y (m)")
    axes[1].axis("equal")
    axes[1].grid(True)
    axes[1].legend()

    axes[2].plot(t, yaw_err, label="Yaw Error", linewidth=2)
    axes[2].set_title("Yaw Error")
    axes[2].set_xlabel("Time (s)")
    axes[2].set_ylabel("Error (rad)")
    axes[2].grid(True)
    axes[2].legend()

    fig.suptitle(f"Headless Tuning Result ({mode})")
    fig.tight_layout()

    png_path = os.path.join(output_dir, "tuning_plot.png")
    fig.savefig(png_path, dpi=150)
    plt.close(fig)

    cfg_path = os.path.join(output_dir, "params_snapshot.json")
    with open(cfg_path, "w", encoding="utf-8") as f:
        json.dump(params_used, f, indent=2, ensure_ascii=True)

    return png_path, cfg_path


def prompt_float(prompt_text, default_value):
    raw = input(f"{prompt_text} (default={default_value}): ").strip()
    if raw == "":
        return float(default_value)
    return float(raw)


def interactive_collect(mode):
    defaults = create_default_params()

    if mode == "yaw":
        kr = prompt_float("请输入 k_R", defaults.k_R)
        komega = prompt_float("请输入 k_omega", defaults.k_omega)
        target_theta = prompt_float("请输入目标 yaw(rad)", 1.5708)
        return {
            "kp": [0.0, 0.0],
            "kv": [0.0, 0.0],
            "kR": kr,
            "komega": komega,
            "target_pos": [0.0, 0.0],
            "target_theta": target_theta,
            "mode": mode,
            "yaw_default_locked": False,
        }

    # xy 模式: yaw 参数固定默认值
    kpx = prompt_float("请输入 k_p_x", defaults.k_p[0])
    kpy = prompt_float("请输入 k_p_y", defaults.k_p[1])
    kvx = prompt_float("请输入 k_v_x", defaults.k_v[0])
    kvy = prompt_float("请输入 k_v_y", defaults.k_v[1])
    tx = prompt_float("请输入目标 x(m)", 1.0)
    ty = prompt_float("请输入目标 y(m)", 1.0)
    return {
        "kp": [kpx, kpy],
        "kv": [kvx, kvy],
        "kR": float(defaults.k_R),
        "komega": float(defaults.k_omega),
        "target_pos": [tx, ty],
        "target_theta": 0.0,
        "mode": mode,
        "yaw_default_locked": True,
    }


def main():
    parser = argparse.ArgumentParser(description="Headless tuning sandbox for mecanum SE(2) controller")
    parser.add_argument("--xml", default="Car.xml")
    parser.add_argument("--mode", choices=["yaw", "xy"], default="yaw")
    parser.add_argument("--steps", type=int, default=2500)
    parser.add_argument("--log-hz", type=int, default=50)
    parser.add_argument("--fps", type=int, default=20)
    parser.add_argument("--width", type=int, default=640)
    parser.add_argument("--height", type=int, default=480)
    parser.add_argument("--once", action="store_true", help="run one experiment and exit")
    args = parser.parse_args()

    if not os.path.exists(args.xml):
        raise FileNotFoundError(f"XML 模型不存在: {args.xml}")

    print("=" * 60)
    print("Headless Mecanum Tuning Sandbox")
    print(f"mode={args.mode} | steps={args.steps} | log_hz={args.log_hz} | fps={args.fps}")
    print("备注: xy 模式会强制使用默认 yaw 参数；控制器输出顺序为 [FL, FR, BL, BR]")
    print("输入 q 可退出。")
    print("=" * 60)

    while True:
        user = input("\n按回车开始调参，输入 q 退出: ").strip().lower()
        if user == "q":
            break

        try:
            cfg = interactive_collect(args.mode)
        except ValueError:
            print("输入无效，请输入数字。")
            continue

        out_dir = make_output_dir("tuning_outputs")
        print(f"输出目录: {out_dir}")

        result = run_headless_simulation(
            xml_path=args.xml,
            mode=cfg["mode"],
            steps=args.steps,
            target_pos=np.array(cfg["target_pos"], dtype=np.float64),
            target_theta=float(cfg["target_theta"]),
            kp=cfg["kp"],
            kv=cfg["kv"],
            kR=cfg["kR"],
            komega=cfg["komega"],
            log_hz=args.log_hz,
            video_fps=args.fps,
            video_width=args.width,
            video_height=args.height,
            output_dir=out_dir,
        )

        params_used = {
            "mode": cfg["mode"],
            "kp": cfg["kp"],
            "kv": cfg["kv"],
            "kR": cfg["kR"],
            "komega": cfg["komega"],
            "target_pos": cfg["target_pos"],
            "target_theta": cfg["target_theta"],
            "yaw_default_locked": cfg["yaw_default_locked"],
        }

        plot_path, cfg_path = save_plots(
            result["records"],
            cfg["mode"],
            out_dir,
            np.array(cfg["target_pos"], dtype=np.float64),
            float(cfg["target_theta"]),
            params_used,
        )

        print("\n✅ 仿真完成")
        print(f"耗时: {result['elapsed']:.3f}s")
        print(f"最终位姿: x={result['final_x']:+.4f}, y={result['final_y']:+.4f}, yaw={result['final_yaw']:+.4f}")
        print(f"曲线图: {plot_path}")
        print(f"姿态日志(JSONL): {result['pose_log_path']}")
        print(f"轨迹日志(CSV): {result['csv_path']}")
        if result["video_path"]:
            print(f"视频: {result['video_path']}")
        else:
            print("视频: 未生成 (缺少 imageio，建议安装 imageio[ffmpeg])")
        print(f"参数快照: {cfg_path}")

        if args.once:
            break


if __name__ == "__main__":
    main()
