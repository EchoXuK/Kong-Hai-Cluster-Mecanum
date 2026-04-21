import time
import os
import jax
import jax.numpy as jnp
import mujoco
import mujoco.mjx as mjx
import numpy as np

os.environ.setdefault("MPLCONFIGDIR", "/tmp/matplotlib")
import matplotlib.pyplot as plt

from lee_controller_SE2 import (
    assert_model_actuator_order,
    create_default_params,
    create_params_from_mujoco_model,
    se2_mecanum_controller,
)

# 开启 JAX 缓存
cache_dir = os.path.expanduser("./jax_cache")
os.makedirs(cache_dir, exist_ok=True)
jax.config.update("jax_compilation_cache_dir", cache_dir)

def get_yaw_from_quat(q):
    w, x, y, z = q[0], q[1], q[2], q[3]
    return jnp.arctan2(2.0 * (w * z + x * y), 1.0 - 2.0 * (y * y + z * z))

def get_se2_state(mjx_data):
    pos = mjx_data.qpos[:2]
    theta = get_yaw_from_quat(mjx_data.qpos[3:7])
    vel = mjx_data.qvel[:2]
    omega = mjx_data.qvel[5]
    return pos, theta, vel, omega

def build_tuning_sandbox(xml_path="Car.xml"):
    mj_model = mujoco.MjModel.from_xml_path(xml_path)
    mj_data = mujoco.MjData(mj_model)
    mujoco.mj_forward(mj_model, mj_data)
    assert_model_actuator_order(mj_model)
    mjx_model = mjx.put_model(mj_model)
    dt = mj_model.opt.timestep 

    def run_simulation(target_pos, target_theta, simulation_steps, kp_in, kv_in, kr_in, komega_in):
        params = create_params_from_mujoco_model(mj_model, mj_data)._replace(
            k_p=kp_in, k_v=kv_in, k_R=kr_in, k_omega=komega_in
        )
        init_data = mjx.put_data(mj_model, mj_data)
        
        def step_fn(data, _):
            pos, theta, vel, omega = get_se2_state(data)
            motor_cmds = se2_mecanum_controller(
                params, pos, theta, vel, omega, target_pos, target_theta
            )
            data = data.replace(ctrl=motor_cmds)
            next_data = mjx.step(mjx_model, data)
            return next_data, (pos, theta)

        final_data, (pos_traj, theta_traj) = jax.lax.scan(
            step_fn, init_data, None, length=simulation_steps
        )
        return final_data, pos_traj, theta_traj, dt

    return jax.jit(run_simulation, static_argnames=['simulation_steps'])

# --- 新增的绘图函数 ---
def plot_trajectory(p_traj, t_traj, dt, target_p, target_t, kr, komega):
    steps = len(t_traj)
    time_axis = np.arange(steps) * dt
    
    # 转换为 numpy 数组以便画图
    t_traj_np = np.array(t_traj)
    p_traj_np = np.array(p_traj)
    
    plt.figure(figsize=(12, 5))
    
    # 1. 绘制角度响应曲线
    plt.subplot(1, 2, 1)
    plt.plot(time_axis, t_traj_np, label='Actual Yaw', color='b', linewidth=2)
    plt.axhline(y=target_t, color='r', linestyle='--', label='Target Yaw')
    plt.title(f'Yaw Angle Response\n(k_R={kr}, k_omega={komega})')
    plt.xlabel('Time (s)')
    plt.ylabel('Angle (rad)')
    plt.grid(True)
    plt.legend()
    
    # 2. 绘制 XY 平面轨迹 (目前是纯旋转，所以只是在原点附近的微小抖动)
    plt.subplot(1, 2, 2)
    plt.plot(p_traj_np[:, 0], p_traj_np[:, 1], label='XY Trajectory', color='g')
    plt.scatter([0], [0], color='k', label='Start', marker='o')
    plt.scatter([target_p[0]], [target_p[1]], color='r', label='Target', marker='x')
    plt.title('XY Position Trajectory')
    plt.xlabel('X (m)')
    plt.ylabel('Y (m)')
    plt.axis('equal') # 保证 X 和 Y 比例一致
    plt.grid(True)
    plt.legend()
    
    plt.tight_layout()
    # 覆盖保存为同一张图，方便你在侧边栏或文件管理器中直接预览
    filename = "tuning_trajectory"+str((kr))+str(komega)+".png"
    plt.savefig(filename, dpi=150)
    plt.close()
    print(f"📈 轨迹图已生成，请查看文件: {filename}")

if __name__ == "__main__":
    print("正在加载模型并准备 JAX 计算图...")
    run_sim_jit = build_tuning_sandbox("Car.xml")
    
    target_p = jnp.array([0.0, 0.0])
    target_t = 1.5708
    steps = 2500 

    print("\n" + "="*50)
    print("🚀 交互式调参沙盒已启动 (附带自动绘图)！")
    print("随时输入 'q' 退出程序。")
    print("="*50)

    while True:
        kr_input = input("\n👉 请输入 k_R (推荐试 400): ")
        if kr_input.lower() == 'q': break
        komega_input = input("👉 请输入 k_omega (推荐试 12): ")
        if komega_input.lower() == 'q': break

        try:
            kr_val = float(kr_input)
            komega_val = float(komega_input)
        except ValueError:
            print("❌ 无效输入，请输入数字！")
            continue
        
        print(f"⏳ 正在计算...")
        start_time = time.time()
        final_data, p_traj, t_traj, dt = run_sim_jit(
            target_p, target_t, steps, 
            jnp.array([0.0, 0.0]), jnp.array([0.0, 0.0]), 
            kr_val, komega_val
        )
        final_pos, final_theta, _, _ = get_se2_state(final_data)
        
        # 阻塞等待 JAX 计算完成
        final_pos.block_until_ready() 
        p_traj.block_until_ready()
        t_traj.block_until_ready()
        
        run_time = time.time() - start_time

        print(f"✅ 仿真完成! (耗时 {run_time:.4f} 秒)")
        print(f"🎯 目标角度: {target_t:.4f} | 🏁 最终角度: {final_theta:.4f}")
        
        # 调用绘图函数
        plot_trajectory(p_traj, t_traj, float(dt), target_p, target_t, kr_val, komega_val)
