"""
keyboard_se2_viewer.py (带全面性能与状态追踪日志)
基于 SE(2) 流形几何控制器的麦克纳姆轮平台键盘遥控可视化测试
"""

import os
import sys
import time
import threading
import logging
from dataclasses import dataclass

import jax
import jax.numpy as jnp
import mujoco
import mujoco.viewer
import numpy as np

# 导入我们刚刚编写的 SE(2) 控制器
from lee_controller_SE2 import (
    MecanumParams,
    assert_model_actuator_order,
    create_params_from_mujoco_model,
    get_actuator_ids,
    twist_body_controller_with_debug,
    write_motor_ctrl,
)

MODEL_PATH = "Car.xml"
LOG_FILE_PATH = "se2_controller_debug.log"

# =====================================================================
# 日志系统配置 (写入文件，同时在控制台输出关键信息)
# =====================================================================
def setup_logger():
    # 创建 Logger
    logger = logging.getLogger("SE2_Controller")
    logger.setLevel(logging.DEBUG)
    
    # 格式化器: 包含毫秒级时间戳
    formatter = logging.Formatter(
        fmt='%(asctime)s.%(msecs)03d | %(levelname)-7s | %(message)s',
        datefmt='%Y-%m-%d %H:%M:%S'
    )
    
    # 文件处理器: 记录所有 DEBUG 及以上级别信息，覆写模式(w)或追加模式(a)
    file_handler = logging.FileHandler(LOG_FILE_PATH, mode='w', encoding='utf-8')
    file_handler.setLevel(logging.DEBUG)
    file_handler.setFormatter(formatter)
    
    # 控制台处理器: 仅记录 INFO 及以上级别信息，避免刷屏
    console_handler = logging.StreamHandler(sys.stdout)
    console_handler.setLevel(logging.INFO)
    console_handler.setFormatter(formatter)
    
    logger.addHandler(file_handler)
    logger.addHandler(console_handler)
    return logger

logger = setup_logger()

# =====================================================================
# 状态与输入管理
# =====================================================================
@dataclass
class KeyState:
    forward: bool = False
    backward: bool = False
    left: bool = False
    right: bool = False
    ccw: bool = False  
    cw: bool = False   

@dataclass
class RuntimeState:
    running: bool = True
    paused: bool = False

def quaternion_to_yaw(q: np.ndarray) -> float:
    w, x, y, z = q[0], q[1], q[2], q[3]
    return float(np.arctan2(2.0 * (w * z + x * y), 1.0 - 2.0 * (y * y + z * z)))

# =====================================================================
# JAX 控制解算包裹器
# =====================================================================
@jax.jit
def compute_control_step(
    params: MecanumParams,
    theta: float, 
    vel_global: jnp.ndarray, 
    omega: float,
    twist_des_body: jnp.ndarray,
) -> jnp.ndarray:
    cmd, ctrl_debug = twist_body_controller_with_debug(
        params=params, theta=theta, vel_global=vel_global, omega=omega,
        twist_des_body=twist_des_body
    )
    return cmd, ctrl_debug

# =====================================================================
# 主循环
# =====================================================================
def main() -> int:
    logger.info("初始化系统，检测环境依赖...")
    try:
        from pynput import keyboard
    except ImportError:
        logger.error("缺少依赖 `pynput`，请执行：pip install pynput")
        return 1

    if not os.path.exists(MODEL_PATH):
        logger.error(f"找不到模型文件: {MODEL_PATH}")
        return 1
        
    model = mujoco.MjModel.from_xml_path(MODEL_PATH)
    data = mujoco.MjData(model)
    mujoco.mj_forward(model, data)
    assert_model_actuator_order(model)
    sim_dt = float(model.opt.timestep)
    logger.info(f"模型加载成功. 仿真步长: {sim_dt}s")

    actuator_ids = get_actuator_ids(model)

    params = create_params_from_mujoco_model(model, data)
    logger.info(
        "控制器参数初始化完成: "
        f"mass={params.mass}, inertia_z={params.inertia_z}, max_torque={params.max_torque}, "
        f"Ktwist={params.k_twist.tolist()}, max_twist={params.max_twist.tolist()}"
    )

    SPEED_XY = 1.0     
    SPEED_YAW = 2.0    

    keys = KeyState()
    runtime = RuntimeState()
    key_lock = threading.Lock()

    def on_press(key):
        with key_lock:
            if key == keyboard.Key.esc:
                runtime.running = False
                logger.info("用户按下 ESC，请求退出。")
            elif key == keyboard.Key.space:
                runtime.paused = not runtime.paused
                logger.info(f"物理仿真 {'暂停' if runtime.paused else '继续'}")
            elif hasattr(key, 'char') and key.char is not None:
                c = key.char.lower()
                if c in ['w', 'i']: keys.forward = True
                if c in ['s', 'm']: keys.backward = True
                if c in ['a', 'j']: keys.left = True
                if c in['d', 'l']: keys.right = True
                if c in ['q', 'u']: keys.ccw = True
                if c in ['e', 'o']: keys.cw = True

    def on_release(key):
        with key_lock:
            if hasattr(key, 'char') and key.char is not None:
                c = key.char.lower()
                if c in['w', 'i']: keys.forward = False
                if c in ['s', 'm']: keys.backward = False
                if c in ['a', 'j']: keys.left = False
                if c in['d', 'l']: keys.right = False
                if c in ['q', 'u']: keys.ccw = False
                if c in ['e', 'o']: keys.cw = False

    listener = keyboard.Listener(on_press=on_press, on_release=on_release)
    listener.start()

    # JIT 预热与编译耗时测量
    logger.info("正在将控制图 JIT 编译至 XLA...")
    t_compile_start = time.perf_counter()
    _ = compute_control_step(
        params, 0.0, jnp.zeros(2), 0.0, jnp.zeros(3)
    )
    t_compile_end = time.perf_counter()
    logger.info(f"JIT 编译完成！耗时: {(t_compile_end - t_compile_start)*1000:.2f} ms")

    mujoco.mj_step(model, data) 

    LOG_INTERVAL = 0.1  # 日志记录频率：每 0.1 秒记录一次 (10Hz)
    last_log_time = time.time()

    logger.info("==== 启动 Viewer 进入控制循环 ====")
    
    with mujoco.viewer.launch_passive(model, data, show_left_ui=False, show_right_ui=False) as viewer:
        cam = viewer.cam
        cam.type = mujoco.mjtCamera.mjCAMERA_TRACKING
        cam.fixedcamid = -1
        cam.trackbodyid = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, "base")
        cam.distance = 2.5
        cam.azimuth = 90.0
        cam.elevation = -45.0

        while viewer.is_running() and runtime.running:
            t_loop_start = time.time()

            if not runtime.paused:
                with key_lock:
                    cmd_vx_body = (1.0 if keys.forward else 0.0) - (1.0 if keys.backward else 0.0)
                    cmd_vy_body = (1.0 if keys.left else 0.0) - (1.0 if keys.right else 0.0)
                    cmd_omega = (1.0 if keys.ccw else 0.0) - (1.0 if keys.cw else 0.0)
                
                v_body_cmd = np.array([cmd_vx_body * SPEED_XY, cmd_vy_body * SPEED_XY])
                omega_cmd = cmd_omega * SPEED_YAW

                curr_pos = np.array(data.qpos[:2])
                curr_theta = quaternion_to_yaw(data.qpos[3:7])
                curr_vel_global = np.array(data.qvel[:2])
                curr_omega = float(data.qvel[5])

                twist_des_body = np.array([v_body_cmd[0], v_body_cmd[1], omega_cmd], dtype=np.float64)

                # ---- 开始测量 JAX 计算耗时 ----
                t_calc_start = time.perf_counter()
                
                motor_torques_jax = compute_control_step(
                    params=params,
                    theta=curr_theta,
                    vel_global=jnp.array(curr_vel_global),
                    omega=curr_omega,
                    twist_des_body=jnp.array(twist_des_body),
                )
                # JAX 数组转为 numpy 数组 (阻塞等待计算完成)
                motor_torques = np.asarray(motor_torques_jax[0])
                ctrl_debug = np.asarray(motor_torques_jax[1])
                
                t_calc_end = time.perf_counter()
                latency_ms = (t_calc_end - t_calc_start) * 1000
                # ---- 耗时测量结束 ----

                write_motor_ctrl(data, motor_torques, actuator_ids)
                mujoco.mj_step(model, data)

                # 按特定频率将内部状态刷入日志文件
                if t_loop_start - last_log_time >= LOG_INTERVAL:
                    # 获取格式化的字符串数据
                    str_v_body = f"[{v_body_cmd[0]:+5.2f}, {v_body_cmd[1]:+5.2f}]"
                    str_pos_curr = f"[{curr_pos[0]:+5.2f}, {curr_pos[1]:+5.2f}]"
                    str_torques = f"[{motor_torques[0]:+5.2f}, {motor_torques[1]:+5.2f}, {motor_torques[2]:+5.2f}, {motor_torques[3]:+5.2f}]"
                    twist_meas = ctrl_debug[3:6]
                    twist_err = ctrl_debug[6:9]
                    wrench_des = ctrl_debug[9:12]
                    safe_scale, yaw_clipped, motor_clipped = ctrl_debug[12], int(ctrl_debug[13]), int(ctrl_debug[14])
                    max_abs_u, max_abs_u_xy = ctrl_debug[15], ctrl_debug[16]
                    
                    logger.debug(
                        f"CMD| v_body:{str_v_body} w:{omega_cmd:+5.2f} "
                        f"|| STATE| pos:{str_pos_curr} th:{curr_theta:+5.2f} "
                        f"|| TWIST| meas:[{twist_meas[0]:+5.2f},{twist_meas[1]:+5.2f},{twist_meas[2]:+5.2f}] "
                        f"err:[{twist_err[0]:+5.2f},{twist_err[1]:+5.2f},{twist_err[2]:+5.2f}] "
                        f"wrench:[{wrench_des[0]:+6.2f},{wrench_des[1]:+6.2f},{wrench_des[2]:+6.2f}] "
                        f"|| SAT| scale:{safe_scale:4.2f} yaw_clip:{yaw_clipped:d} motor_clip:{motor_clipped:d} umax:{max_abs_u:5.3f} uxy:{max_abs_u_xy:5.3f} "
                        f"|| OUT| u:{str_torques} "
                        f"|| LATENCY| {latency_ms:5.3f} ms"
                    )
                    last_log_time = t_loop_start

            viewer.sync()
            # 保证物理引擎按真实时间步长运行
            time_until_next_step = sim_dt - (time.time() - t_loop_start)
            if time_until_next_step > 0:
                time.sleep(time_until_next_step)

    logger.info("控制循环结束，退出系统。")
    runtime.running = False
    listener.stop()
    return 0

if __name__ == "__main__":
    sys.exit(main())
