# 麦轮 SE(2) 模型与控制器审查报告 v1

## 1. 评审范围

本次评审覆盖当前目录中的模型与控制相关文件：

- `Car.xml`: MuJoCo 麦克纳姆底盘模型。
- `lee_controller_SE2.py`: SE(2) 控制器、RL 观测接口、wrench 到电机分配。
- `Manual_Tuning_Sandbox.py`: MJX/JAX 调参入口。
- `Manual_Tuning_Sandbox_Headless.py`: MuJoCo headless 调参入口。
- `test.py`: 键盘速度命令 viewer 与调试日志入口。
- `se2_controller_debug.log`: 历史控制日志样本。

当前目录不是 Git 仓库，且本地 Python 环境缺少 `jax`、`mujoco`、`matplotlib`、`imageio`、`pynput`，所以本报告以静态审查和纯代数检查为主；实际 MuJoCo 基向量响应仍需在你的仿真环境中复验。

## 2. 总体结论

当前项目还不适合作为强化学习中的稳定统一 action 控制层直接使用。模型本身已经具备四个可控 wheel rolling joint 与被动 roller 结构，但控制器和执行入口之间存在多个高风险接口不一致：电机顺序不统一、wrench 分配符号在代码内部自相矛盾、headless/MJX 入口绕过了按名称映射、所谓速度控制实际是“积分目标位姿 + 位置 PD”。

如果你的目标是同时支持：

- `act_dim=3`: 机体系或世界系 `[vx, vy, yaw_rate]` 速度控制；
- `act_dim=4`: 直接四电机控制；
- 统一 SE(2) 状态/观测接口；
- RL 训练中可复现、可限幅、可调试；

则建议先重构出一个明确的 `ActionAdapter / Controller` 层，再在它下面接 torque allocator。不要继续让不同脚本各自决定四电机顺序。

## 3. 系统重建

### 3.1 MuJoCo 模型

`Car.xml` 中 `base_footprint` 使用 `freejoint`，底盘主惯量在 `base` 上，四个轮子通过 `*_wheel_rolling_joint` 可控 hinge joint 连接，四个轮子各有 12 个被动 roller joint。

关键物理量：

- 仿真步长 `0.002s`，RK4 积分：`Car.xml:4`。
- 主底盘质量 `2.0kg`，`Izz=0.22`：`Car.xml:32`。
- 四个轮体各 `0.3kg`：`Car.xml:39`, `Car.xml:107`, `Car.xml:175`, `Car.xml:243`。
- 48 个 roller 各 `0.01kg`。
- XML 字面质量合计约 `3.68kg`，不是控制器中的 `2.0kg`。
- 四个 motor 的 `ctrlrange="-0.5 0.5"`，顺序为 `[FL, FR, BL, BR]`：`Car.xml:313-324`。

### 3.2 控制器

`lee_controller_SE2.py` 定义：

- `MecanumParams`: 几何、质量、阻尼、增益、最大 torque：`lee_controller_SE2.py:8-28`。
- `get_rl_observations`: 返回 7 维观测：机体系位置误差、机体系速度、角度误差/余弦/角速度：`lee_controller_SE2.py:67-93`。
- `prioritized_allocation`: 将 body wrench `[Fx, Fy, tau_z]` 分配到四电机：`lee_controller_SE2.py:98-148`。
- `se2_mecanum_controller`: 输入目标位姿/速度/加速度，输出四个电机 torque：`lee_controller_SE2.py:153-192`。

控制器隐含的电机顺序是 `[FR, FL, BR, BL]`，见分配注释：`lee_controller_SE2.py:110-127`。

### 3.3 运行入口

- `Manual_Tuning_Sandbox.py` 通过 MJX `data.replace(ctrl=motor_cmds)` 直接写 ctrl：`Manual_Tuning_Sandbox.py:40-46`。
- `Manual_Tuning_Sandbox_Headless.py` 通过 `data.ctrl[:] = motor_cmds_np` 直接写 ctrl：`Manual_Tuning_Sandbox_Headless.py:105-121`。
- `test.py` 定义 actuator 名称顺序 `[FR, FL, BR, BL]` 并通过 id 重排写入：`test.py:125-132`, `test.py:271`，但它的 `MODEL_PATH` 是不存在于当前目录的 `main.xml`：`test.py:27`。

## 4. 主要问题

### 高严重度 1: 四电机顺序在模型、控制器、脚本之间不一致

`Car.xml` 的 actuator 顺序是 `[front_left, front_right, back_left, back_right]`，即 `[FL, FR, BL, BR]`：`Car.xml:313-324`。但 `prioritized_allocation` 明确按 `[FR, FL, BR, BL]` 解释输出：`lee_controller_SE2.py:110-127`。

后果：

- `Manual_Tuning_Sandbox.py` 和 `Manual_Tuning_Sandbox_Headless.py` 直接写 `ctrl`，会把控制器的 `u0=FR` 施加到 XML 的 `FL` 上，把 `u2=BR` 施加到 XML 的 `BL` 上。
- `test.py` 反而做了按名称重排，所以它与 headless/MJX 入口的运动方向可能不同。
- RL 如果直接用这套环境训练，同一个 action 在不同入口中语义不同，策略学到的控制会不可迁移。

这是当前最优先要修的接口问题。建议定义唯一权威顺序，最好直接采用 XML actuator 顺序 `[FL, FR, BL, BR]`，然后所有分配矩阵、日志、action adapter 都按这个顺序输出。

### 高严重度 2: wrench 分配符号在代码内部自相矛盾

`prioritized_allocation` 注释声明：

- 正横移基向量 `[FR, FL, BR, BL] = [1, -1, -1, 1]`：`lee_controller_SE2.py:117-127`。
- 正偏航基向量 `[FR, FL, BR, BL] = [1, -1, 1, -1]`：`lee_controller_SE2.py:110-111`。

但 `test_saturation_crash_defense` 的反推矩阵是：

```text
A = 1/r * [
  [ 1,  1,  1,  1],
  [-1,  1,  1, -1],
  [-L,  L, -L,  L],
]
```

见 `lee_controller_SE2.py:250-254`。在这个矩阵下：

- `A @ [1, -1, -1, 1]` 得到负横向力；
- `A @ [1, -1, 1, -1]` 得到负偏航力矩；
- `tau_z=+5` 经当前 `u_yaw_base` 生成的电机命令，被该测试矩阵反推为 `tau_z=-5`。

这说明至少有一处符号定义是错的。由于本地缺少 MuJoCo，尚未能实测模型真实方向；但“控制器分配”和“控制器自带验证矩阵”已经代数不一致。这会直接导致 yaw/横移闭环反向或依赖脚本重排后偶然看起来正确。

### 高严重度 3: 当前不是稳定的速度控制器，而是目标位姿积分器

用户需要稳定 `[x, y, yaw]` 速度控制，但当前键盘速度入口做的是：

1. 将键盘命令转成 body velocity：`test.py:222-229`。
2. 转成 global velocity：`test.py:236-238`。
3. 积分成 `target_pos` / `target_theta`：`test.py:240-241`。
4. 用位置/姿态 PD 去追这个移动目标：`test.py:252-262`。
5. 如果误差超过 `1m`，人工截断目标点：`test.py:243-247`。

这不是速度内环。它的稳定性依赖“位置目标不要跑太远”和 torque 饱和后的偶然响应。RL 中如果 action 是速度命令，这种积分目标会把短时速度误差累积成位置误差，容易造成饱和、振荡和 action 语义漂移。

此外，`se2_mecanum_controller` 中的阻尼项是 `-damping * vel_body`：`lee_controller_SE2.py:177-180`。如果你希望跟踪非零恒定速度，仅靠 `vel_des`，当 `vel_body == vel_des` 时该项仍然会输出反向制动力；因此它更像额外阻尼注入，不是维持速度的摩擦前馈补偿。

### 高严重度 4: RL action 接口缺失

当前有 `get_rl_observations`，但没有对应的 action adapter。也就是说没有统一定义：

- `act_dim=3` 时 action 是 body twist、world twist，还是期望 SE(2) 增量；
- `act_dim=4` 时 action 是 motor torque、motor velocity，还是归一化 motor command；
- action 如何 scale、clip、slew-rate limit、low-pass；
- 速度模式和直接电机模式的 observation 是否相同；
- torque 饱和、分配比例、实际 wrench 是否进入 info/debug。

对于强化学习，这是结构性缺口。策略输出的 act 如果没有稳定、单一、可测试的语义，很容易学到入口特定的补偿行为，而不是真正的运动控制。

### 中高严重度 5: 控制器质量/惯量与 XML 不一致

控制器默认 `mass=2.0`, `inertia_z=0.22`：`lee_controller_SE2.py:31-33`。但 XML 字面质量包括：

- base `2.0kg`；
- wheels `4 * 0.3kg`；
- rollers `48 * 0.01kg`；
- 合计约 `3.68kg`。

`inertia_z=0.22` 也只对应 base inertial，未计入轮子和 roller 相对底盘中心的平行轴贡献。若该控制器用于动力学前馈或速度内环，质量/惯量不一致会导致加速度响应、yaw 响应和饱和边界估计失真。

### 中严重度 6: SO(2) 观测命名与实现不一致

`so2_error` 的 docstring 说返回 `sin(theta - theta_des)`：`lee_controller_SE2.py:50-55`，但实际返回的是 wrap 到 `[-pi, pi]` 的角度误差：`lee_controller_SE2.py:57`。随后 `get_rl_observations` 将这个值命名为 `err_theta_sin`：`lee_controller_SE2.py:84-86`。

如果 RL observation 设计目标是连续流形表征，应该返回 `[sin(e_theta), cos(e_theta)]`。当前返回 `[wrapped_angle, cos(e_theta)]`，在 `±pi` 处仍有跳变，并且变量名会误导后续网络/归一化代码。

### 中严重度 7: 默认 yaw 增益与 torque 上限不匹配

默认 `k_R=400`, `k_omega=36`：`lee_controller_SE2.py:41-44`，而单电机 torque 上限只有 `0.5Nm`：`Car.xml:315-324`。按当前几何，最大可实现 yaw wrench 大约为：

```text
tau_max ~= 4 * (lx + ly) * U / r
        ~= 4 * 0.18775 * 0.5 / 0.0315
        ~= 11.9 Nm
```

仅 `0.03rad` 左右的角度误差就足以把 `k_R * e_R` 推到饱和边界。大角度目标，例如 `1.5708rad`，会长期处于饱和分配状态。饱和本身不一定错误，但当前没有系统化的抗饱和验证，也没有把 `safe_scale/yaw_clip/motor_clip` 作为环境 info 暴露给 RL。

### 中严重度 8: 入口文件和依赖不可复现

当前没有 `requirements.txt`、`environment.yml`、`pyproject.toml` 等依赖文件。本地 conda Python 3.13 环境中无法 import `jax` 或 `mujoco`，所以 `lee_controller_SE2.py` 自带测试无法运行。`test.py` 还默认寻找 `main.xml`，当前目录只有 `Car.xml`。

这会让调参结果、日志和训练环境很难复现。

## 5. 推荐控制架构

建议把控制栈拆成三层，而不是让 RL 直接调用 `se2_mecanum_controller`：

### 5.1 统一模型常量层

定义唯一的权威电机顺序，例如：

```text
MOTOR_ORDER = [FL, FR, BL, BR]
```

然后所有代码都使用同一套：

- actuator name list；
- action vector 顺序；
- log 顺序；
- allocation matrix；
- direct motor interface；
- 单元测试基向量。

如果你更喜欢 `[FR, FL, BR, BL]`，也可以，但必须让 XML 写入时统一重排，不能有的入口重排、有的入口直写。

### 5.2 Action adapter 层

建议提供至少两种 mode：

```text
mode="twist_body"
  action shape: (3,)
  action raw: [-1, 1]^3
  scale to: [vx_cmd, vy_cmd, omega_cmd]
  output: four motor torques

mode="motor_torque"
  action shape: (4,)
  action raw: [-1, 1]^4
  scale to: four motor torques
  output: four motor torques
```

可选增加：

```text
mode="wrench_body"
  action shape: (3,)
  action raw: desired [Fx, Fy, tau_z] normalized
  output: allocator result
```

所有 mode 都应返回：

```text
ctrl, info
```

其中 `info` 至少包含：

- `cmd_twist_body`
- `measured_twist_body`
- `wrench_des`
- `motor_torque`
- `motor_clipped`
- `allocator_scale`
- `mode`

### 5.3 速度内环

速度控制建议直接在 body twist 上闭环：

```text
v_body = R^T v_world
xi_body = [vx_body, vy_body, omega]
xi_cmd = [vx_cmd, vy_cmd, omega_cmd]
e = xi_cmd - xi_body
```

初始版本可以使用解耦近似：

```text
Fx    = m_eff * kp_vx  * (vx_cmd - vx_body) + d_x * vx_body
Fy    = m_eff * kp_vy  * (vy_cmd - vy_body) + d_y * vy_body
tau_z = Iz_eff * kp_w  * (w_cmd  - w_body)  + d_w * w_body
```

注意这里如果 `D v` 表示真实阻力，补偿项应是 `+D v`；如果你只是想主动刹车，则才使用 `-D v`。二者语义要分清。

更完整版本可以加入：

- command low-pass；
- acceleration limit；
- torque slew-rate limit；
- integral term与 anti-windup；
- measured acceleration 或 finite-difference acceleration debug；
- 根据 `safe_scale` 降低外层目标，而不是继续积累误差。

### 5.4 Pose/SE(2) 外环

如果仍需要 SE(2) 位置控制，建议改成两级：

```text
SE(2) pose error -> desired body twist -> velocity inner loop -> wrench -> motor torque
```

不要让外层 pose PD 直接生成大 wrench。这样能让同一个底层速度控制器同时服务：

- 手动遥控；
- waypoint 跟踪；
- RL velocity action；
- curriculum 中的轨迹跟踪任务。

### 5.5 Motor direct 模式

端到端 RL 直接控电机时，应完全绕过 SE(2) 分配器：

```text
u = max_torque * clip(action, -1, 1)
u = slew_limit(u, u_prev, max_delta_per_step)
data.ctrl[...] = u
```

推荐仍保留：

- torque limit；
- optional action smoothing；
- motor order assertion；
- 每步记录 `u_raw`, `u_scaled`, `u_applied`。

不要在 direct motor 模式里悄悄套 yaw 优先级分配，否则 action 不再是“直接四电机”。

## 6. 必须补的测试

### 6.1 纯代数单元测试

在不依赖 MuJoCo 的情况下测试：

- motor order permutation 是否唯一；
- `allocation(wrench)` 再经 `wrench_from_motor(u)` 是否方向一致；
- 正 `Fx` 只产生正 `Fx`；
- 正 `Fy` 只产生正 `Fy`；
- 正 `tau_z` 只产生正 `tau_z`；
- 饱和后是否保持期望优先级。

当前 `test_saturation_crash_defense` 不能作为可信测试，因为其矩阵与分配符号相反。

### 6.2 MuJoCo 基向量测试

在装有 MuJoCo 的环境里，对四个 actuator 分别施加小正 torque，记录短时平均 body acceleration 或 velocity，自动构造实测 `B` 矩阵：

```text
B[:, i] = measured_wrench_or_accel_from(+torque_on_motor_i)
```

然后验证：

- forward basis 是否前进；
- lateral basis 是否向左；
- yaw basis 是否逆时针；
- `data.ctrl[:]` 和按名称写入是否等价。

### 6.3 速度阶跃测试

分别测试：

- `vx_cmd = +v`
- `vy_cmd = +v`
- `omega_cmd = +w`
- 三轴组合命令
- command 从正到负的切换
- 高摩擦/低摩擦参数扰动

指标建议：

- 上升时间；
- 超调；
- 稳态速度误差；
- yaw 漂移；
- motor saturation 占比；
- 横纵耦合误差。

### 6.4 RL action 语义测试

对 `twist_body` 和 `motor_torque` 两种 mode 固定随机 action 序列，要求：

- 同一 action 在 headless、MJX、viewer 中施加到同一电机；
- action shape 错误时立即报错；
- action clip 和 scale 可复现；
- `info` 中暴露实际施加 torque。

## 7. 建议修改优先级

1. 统一 `MOTOR_ORDER`，让所有入口按同一顺序写 `ctrl`。
2. 用实测或严格推导重写 `B` 矩阵，删除当前互相矛盾的符号注释和测试矩阵。
3. 新增 `motor_torque` direct action adapter，先满足端到端四电机控制。
4. 新增 `twist_body` 速度控制器，不再用积分目标位姿伪装速度控制。
5. 将 pose/SE(2) 控制改成外环，输出期望 twist，而不是直接输出 wrench。
6. 从 MuJoCo model 自动读取或离线计算 `mass_eff`, `Iz_eff`, `ctrlrange`，避免手写参数漂移。
7. 修正 RL 观测中的角度表示：使用真正的 `[sin(e_theta), cos(e_theta)]`。
8. 补依赖文件和最小测试脚本，保证别人能复现你的调参环境。

## 8. 最终判断

模型结构有可继续工作的基础，尤其四轮 + 被动 rollers 的 MuJoCo 建模已经比简单各向异性摩擦模型更接近真实麦轮接触。但控制层目前最大的问题不是增益没调好，而是“接口语义没有锁死”：同一四维向量在不同入口可能对应不同车轮，分配符号在控制器内部也没有自洽。

在修复电机顺序与符号之前，不建议继续投入 RL 训练。否则策略会把这些不一致当作环境动力学的一部分去学习，后面再修接口会导致策略全部失效。

最小可落地目标应是：一个统一 `step_action(action, mode)`，支持 `twist_body` 和 `motor_torque`，输出同一 actuator 顺序的 torque，并用基向量测试证明 `+x/+y/+yaw` 的方向正确。这个完成后，再调 SE(2) 外环和奖励设计会稳得多。
