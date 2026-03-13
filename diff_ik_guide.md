# Diff-IK 详细说明文档

本文对应两个可运行脚本：

- `diff_ik.py`：2D 平面两连杆机械臂的 differential IK（带动画）
- `diff_ik_6d.py`：6D 位姿 differential IK（位置 + 姿态）

目标是把“末端误差 -> 末端速度 -> 关节速度 -> 关节更新”这条链条讲清楚，并解释代码中的核心数学公式、参数含义和数值稳定性问题。

---

## 1. 什么是 Differential IK

Inverse Kinematics（逆运动学）通常是：

> 已知目标末端位姿，求一组关节角 `q`。

而 Differential IK（微分逆运动学）的思路不是一次性直接解出 `q`，而是：

1. 先计算当前末端误差；
2. 把误差变成一个期望末端速度；
3. 用 Jacobian 把末端速度映射成关节速度；
4. 用一个很小的时间步 `dt` 更新关节；
5. 重复迭代直到收敛。

最核心的离散迭代公式是：

$$
q_{k+1} = q_k + dt \cdot \dot{q}_k
$$

其中 `q_k` 是第 `k` 次迭代的关节角，`\dot{q}_k` 是本次求出来的关节速度。

如果末端任务空间变量写成 `x = f(q)`，那么一阶线性化有：

$$
\dot{x} = J(q) \dot{q}
$$

这里的 `J(q)` 就是 Jacobian。

如果我们定义末端误差：

$$
e = x^* - x
$$

再用比例控制把误差变成期望末端速度：

$$
v = K_p e
$$

那么 differential IK 的关键就在于求解：

$$
J(q) \dot{q} \approx v
$$

---

## 2. 2D 版本：`diff_ik.py`

`diff_ik.py` 实现了一个二维平面两连杆机械臂：

- 连杆长度：`l1`, `l2`
- 关节角：`q = [theta1, theta2]`
- 末端位置：`p = [x, y]`

这部分最适合先建立直觉，因为所有量都能直接画出来。

---

### 2.1 机械臂模型

关节定义：

- `theta1`：第一根连杆相对世界坐标系 x 轴的角度
- `theta2`：第二根连杆相对第一根连杆的相对转角

末端位置由前向运动学给出：

$$
x = l_1 \cos\theta_1 + l_2 \cos(\theta_1 + \theta_2)
$$

$$
y = l_1 \sin\theta_1 + l_2 \sin(\theta_1 + \theta_2)
$$

代码对应：

```python
def fk(self, q: np.ndarray) -> np.ndarray:
    t1, t2 = q
    x = self.l1 * np.cos(t1) + self.l2 * np.cos(t1 + t2)
    y = self.l1 * np.sin(t1) + self.l2 * np.sin(t1 + t2)
    return np.array([x, y], dtype=np.float64)
```

几何上，它的可达工作空间是一个圆环：

$$
r_{\max} = l_1 + l_2
$$

$$
r_{\min} = |l_1 - l_2|
$$

也就是说目标点 `p*` 的半径如果不在 `[r_min, r_max]` 之间，就不可达。脚本里会给出 warning。

---

### 2.2 Jacobian 的推导

对于二维位置任务：

$$
p(q) =
\begin{bmatrix}
x(q) \\
y(q)
\end{bmatrix}
$$

Jacobian 是对关节角求偏导：

$$
J(q) =
\begin{bmatrix}
\frac{\partial x}{\partial \theta_1} & \frac{\partial x}{\partial \theta_2} \\
\frac{\partial y}{\partial \theta_1} & \frac{\partial y}{\partial \theta_2}
\end{bmatrix}
$$

代入前向运动学后可得：

$$
J(q) =
\begin{bmatrix}
-l_1 \sin\theta_1 - l_2 \sin(\theta_1 + \theta_2) & -l_2 \sin(\theta_1 + \theta_2) \\
l_1 \cos\theta_1 + l_2 \cos(\theta_1 + \theta_2) & l_2 \cos(\theta_1 + \theta_2)
\end{bmatrix}
$$

代码对应：

```python
def jacobian(self, q: np.ndarray) -> np.ndarray:
    t1, t2 = q
    return np.array(
        [
            [
                -self.l1 * np.sin(t1) - self.l2 * np.sin(t1 + t2),
                -self.l2 * np.sin(t1 + t2),
            ],
            [
                self.l1 * np.cos(t1) + self.l2 * np.cos(t1 + t2),
                self.l2 * np.cos(t1 + t2),
            ],
        ],
        dtype=np.float64,
    )
```

这个 2x2 Jacobian 的行列式是：

$$
\det(J) = l_1 l_2 \sin\theta_2
$$

因此当：

$$
\sin\theta_2 = 0
\Rightarrow
\theta_2 = 0, \pi
$$

机械臂会接近奇异位姿。直观上就是两根连杆几乎完全拉直或完全折叠，这时 Jacobian 会变得病态，伪逆容易产生很大的关节速度。

---

### 2.3 误差、期望末端速度和控制律

脚本中定义末端位置误差：

$$
e = p^* - p(q)
$$

然后用最简单的比例律：

$$
v = k_p e
$$

其中：

- `e` 的单位是米
- `k_p` 的单位可以理解成 `1/s`
- `v` 的单位是 `m/s`

也就是说：

- `k_p` 越大，系统越激进，收敛越快，但可能更抖；
- `k_p` 越小，系统越稳，但收敛更慢。

---

### 2.4 伪逆解法：`pinv`

如果 Jacobian 可逆，理论上有：

$$
\dot{q} = J^{-1} v
$$

但实际中经常：

- Jacobian 不是方阵；
- 或者接近奇异；
- 或者数值不稳定。

于是常用 Moore-Penrose 伪逆：

$$
\dot{q} = J^{+} v
$$

代码对应：

```python
qdot = np.linalg.pinv(arm.jacobian(q)) @ v
q_next = q + dt * qdot
```

优点：

- 写法简单；
- 在远离奇异位姿时效果很好；
- 直观地逼近期望末端速度。

问题：

- 靠近奇异位姿时可能出现很大的 `qdot`；
- 不可达目标附近也可能出现速度放大。

---

### 2.5 阻尼最小二乘：`dls`

为了增强数值稳定性，脚本也实现了 Damped Least Squares（阻尼最小二乘）：

$$
\dot{q} = J^T (J J^T + \lambda^2 I)^{-1} v
$$

其中：

- `\lambda` 是阻尼系数，对应脚本里的 `damping`
- `I` 是单位矩阵

代码对应：

```python
j = arm.jacobian(q)
jj_t = j @ j.T
qdot = j.T @ np.linalg.inv(jj_t + (damping**2) * np.eye(2, dtype=np.float64)) @ v
q_next = q + dt * qdot
```

这个公式的直觉是：

- 当 `J` 状态很好时，它的行为接近伪逆；
- 当 `J` 接近奇异时，`\lambda^2 I` 会抑制矩阵求逆时的爆炸；
- 代价是速度不再“完全精准”，而是更稳的近似。

通常在真实机器人控制中，保留阻尼是一个好习惯。

---

### 2.6 离散时间更新

无论用 `pinv` 还是 `dls`，最终都做显式欧拉积分：

$$
q_{k+1} = q_k + dt \cdot \dot{q}_k
$$

代码里对应：

```python
q_next = q + dt * qdot
```

这里 `dt` 很重要：

- `dt` 太大：一步走得太猛，容易震荡甚至发散；
- `dt` 太小：收敛更平滑，但迭代次数会变多。

---

### 2.7 2D 仿真主循环

脚本的主循环逻辑可以概括成：

```python
q = q0
for _ in range(steps):
    p = fk(q)
    e = p_star - p
    v = kp * e

    if method == "pinv":
        qdot = pinv(J(q)) @ v
    else:
        qdot = J(q).T @ inv(J(q) @ J(q).T + damping^2 I) @ v

    q = q + dt * qdot

    if norm(e) < tol:
        break
```

脚本实际还额外记录了：

- `q_hist`：关节轨迹
- `ee_hist`：末端轨迹
- `qdot_hist`：关节速度轨迹
- `err_hist`：误差范数
- `cond_hist`：Jacobian 条件数

其中条件数越大，说明 Jacobian 越接近病态。

---

### 2.8 2D 动画的实现逻辑

动画部分不是重新求解 IK，而是：

1. 先用 `simulate()` 计算完整轨迹；
2. 再用 `matplotlib.animation.FuncAnimation` 把每一步轨迹画出来；
3. 左图显示机械臂运动和末端路径；
4. 右图实时显示误差衰减；
5. 文本区域显示当前迭代、误差和 `cond(J)`。

更新函数核心逻辑：

```python
def update(frame_idx: int):
    idx = frames[frame_idx]
    points = arm.arm_points(q_hist[idx])
    arm_line.set_data(points[:, 0], points[:, 1])
    traj_line.set_data(ee_hist[: idx + 1, 0], ee_hist[: idx + 1, 1])
    ee_dot.set_data([ee_hist[idx, 0]], [ee_hist[idx, 1]])
    err_line.set_data(np.arange(idx + 1), err_hist[: idx + 1])
```

它支持：

- 输出 `gif`：使用 `PillowWriter`
- 输出 `mp4`：使用 `FFMpegWriter`

---

### 2.9 2D 脚本参数说明

| 参数 | 含义 | 默认值 | 影响 |
| --- | --- | --- | --- |
| `--method` | 解算方法，`pinv` 或 `dls` | `dls` | `dls` 更稳，`pinv` 更直接 |
| `--target X Y` | 目标末端位置 | `[0.35, 0.25]` | 改变任务目标 |
| `--q0 T1 T2` | 初始关节角（弧度） | `[0.2, 0.4]` | 影响初始姿态和收敛路径 |
| `--l1` | 第一连杆长度 | `0.35` | 改变工作空间 |
| `--l2` | 第二连杆长度 | `0.25` | 改变工作空间 |
| `--dt` | 离散积分步长 | `0.02` | 越大越激进 |
| `--kp` | 位置误差比例增益 | `4.0` | 越大收敛越快但更容易抖 |
| `--steps` | 最大迭代次数 | `250` | 防止死循环 |
| `--damping` | DLS 阻尼系数 | `0.05` | 越大越稳，但收敛可能更慢 |
| `--tol` | 停止阈值 | `1e-4` | 误差足够小时终止 |
| `--output` | 静态图输出路径 | `diff_ik.png` | 保存静态结果图 |
| `--animate` | 是否额外生成动画 | `False` | 开启后会导出动画 |
| `--animate-output` | 动画文件名 | `diff_ik.gif` | 后缀必须是 `.gif` 或 `.mp4` |
| `--fps` | 动画帧率 | `25` | 数值越大播放越快 |
| `--skip-frames` | 动画抽帧 | `1` | 越大动画越短 |
| `--no-show` | 不弹窗只保存 | `False` | 适合服务器环境 |

---

### 2.10 2D 推荐实验

#### 实验 1：观察正常收敛

```bash
python diff_ik.py --animate
```

你应该观察：

- 末端轨迹是否平滑接近目标；
- 误差曲线是否单调下降；
- 条件数是否保持在合理范围。

#### 实验 2：减小比例增益

```bash
python diff_ik.py --kp 1.0 --animate
```

现象：

- 收敛更慢；
- 每一步更新更保守；
- 一般更平滑。

#### 实验 3：把目标放到不可达区域

```bash
python diff_ik.py --target 0.90 0.00 --animate
```

现象：

- 脚本会 warning；
- 末端会尽量朝目标方向靠近；
- 但误差不会收敛到 0。

#### 实验 4：观察奇异附近 `pinv` 和 `dls` 的差异

```bash
python diff_ik.py --method pinv --q0 0.0 0.0 --target 0.50 0.02 --animate
python diff_ik.py --method dls  --q0 0.0 0.0 --target 0.50 0.02 --animate
```

现象：

- `pinv` 往往会出现更大的关节速度放大；
- `dls` 一般更稳，路径可能略慢但更可靠。

---

## 3. 6D 版本：`diff_ik_6d.py`

2D 版本只控制位置 `p = [x, y]`。6D 版本控制的是完整位姿：

$$
T =
\begin{bmatrix}
R & p \\
0 & 1
\end{bmatrix}
\in SE(3)
$$

其中：

- `R \in SO(3)`：旋转矩阵，表示姿态
- `p \in \mathbb{R}^3`：位置向量

脚本里用的是一个简化的 6 自由度串联机械臂模型，不依赖外部机器人库，适合演示 6D diff-IK 的数学结构。

---

### 3.1 6D 机械臂的关节结构

代码中定义了 6 个转动关节轴：

1. 基座绕 z 轴旋转（base yaw）
2. 肩关节绕 y 轴旋转（shoulder pitch）
3. 肘关节绕 y 轴旋转（elbow pitch）
4. 腕关节绕 x 轴旋转（wrist roll）
5. 腕关节绕 y 轴旋转（wrist pitch）
6. 腕关节绕 z 轴旋转（wrist yaw）

这些关节轴和关节点位置在 `SpatialArm6D.__post_init__()` 里定义。

对于经过点 `q_point`、方向为 `\omega` 的转轴，其 screw axis 写成：

$$
S =
\begin{bmatrix}
\omega \\
v
\end{bmatrix}
=
\begin{bmatrix}
\omega \\
-\omega \times q_{point}
\end{bmatrix}
$$

代码对应：

```python
def screw_axis(omega: np.ndarray, point: np.ndarray) -> np.ndarray:
    return np.concatenate([omega, -np.cross(omega, point)]).astype(np.float64)
```

---

### 3.2 为什么 6D 版本要用 SE(3) 和 twist

在 2D 里，误差只是位置差：

$$
e = p^* - p
$$

但在 6D 里，目标不仅有位置，还有姿态。简单地把旋转矩阵直接相减并不好用，因此常用李群/李代数表示：

- 位姿属于 `SE(3)`
- 速度误差写成 twist，属于 `se(3)`

这样可以统一表示：

- 角速度误差 `\omega`
- 线速度误差 `v`

合并成 6 维向量：

$$
\mathcal{V} =
\begin{bmatrix}
\omega \\
v
\end{bmatrix}
\in \mathbb{R}^6
$$

---

### 3.3 POE 形式的前向运动学

脚本没有写 DH 参数，而是使用 Product of Exponentials（POE）形式：

$$
T(q) = e^{[S_1] q_1} e^{[S_2] q_2} \cdots e^{[S_n] q_n} M
$$

其中：

- `S_i`：第 `i` 个关节在空间坐标系下的 screw axis
- `M`：机械臂零位姿时的末端位姿（home pose）
- `[S_i]`：twist 的矩阵形式

代码对应：

```python
def fk_space(home: np.ndarray, screw_axes: np.ndarray, q: np.ndarray) -> np.ndarray:
    transform = np.eye(4, dtype=np.float64)
    for i in range(q.shape[0]):
        transform = transform @ matrix_exp6(vec_to_se3(screw_axes[:, i] * q[i]))
    return transform @ home
```

这是 6D 脚本最核心的前向运动学公式。

---

### 3.4 空间 Jacobian 与 body Jacobian

在 6D 中，速度关系写成：

$$
\mathcal{V} = J(q) \dot{q}
$$

这里的 `\mathcal{V}` 是 6 维 twist。

脚本先计算 space Jacobian：

$$
J_s(q) =
\begin{bmatrix}
S_1 & Ad_{e^{[S_1]q_1}} S_2 & Ad_{e^{[S_1]q_1}e^{[S_2]q_2}} S_3 & \cdots
\end{bmatrix}
$$

代码对应：

```python
def jacobian_space(screw_axes: np.ndarray, q: np.ndarray) -> np.ndarray:
    joint_count = q.shape[0]
    jacobian = np.zeros((6, joint_count), dtype=np.float64)
    jacobian[:, 0] = screw_axes[:, 0]
    transform = np.eye(4, dtype=np.float64)
    for i in range(1, joint_count):
        transform = transform @ matrix_exp6(vec_to_se3(screw_axes[:, i - 1] * q[i - 1]))
        jacobian[:, i] = adjoint(transform) @ screw_axes[:, i]
    return jacobian
```

然后转换成 body Jacobian：

$$
J_b(q) = Ad_{T(q)^{-1}} J_s(q)
$$

代码对应：

```python
transform = self.fk(q)
jacobian_s = jacobian_space(self.screw_axes, q)
jacobian_b = adjoint(trans_inv(transform)) @ jacobian_s
```

这里使用 body Jacobian 的好处是：误差 twist 也是在当前末端坐标系下定义的，两者坐标系一致。

---

### 3.5 位姿误差的计算：`log(SE(3))`

当前位姿为 `T`，目标位姿为 `T^*`。脚本先计算相对误差变换：

$$
T_{err} = T^{-1} T^*
$$

再通过矩阵对数把它变成 `se(3)` 里的误差：

$$
[\mathcal{V}_b] = \log(T^{-1} T^*)
$$

最终把 `se(3)` 矩阵转成 6 维向量：

$$
\mathcal{V}_b = \text{se3ToVec}(\log(T^{-1} T^*))
$$

代码对应：

```python
transform_error = trans_inv(current) @ target
body_twist_error = se3_to_vec(matrix_log6(transform_error))
```

这 6 个分量的前 3 维是旋转误差，后 3 维是平移误差（都在 body frame 下）。

另外，脚本还单独计算了两个更直观的误差量：

位置误差：

$$
e_p = \|p^* - p\|_2
$$

旋转误差：

$$
e_R = \left\|\text{so3ToVec}(\log(R^T R^*))\right\|_2
$$

它们主要用于：

- 日志打印
- 收敛判断
- 误差曲线绘图

---

### 3.6 6D 的控制律

脚本把旋转误差和平移误差分别乘不同增益：

$$
\mathcal{V}_{cmd} =
\begin{bmatrix}
k_{rot} \cdot \omega_{err} \\
k_{pos} \cdot v_{err}
\end{bmatrix}
$$

代码对应：

```python
commanded_twist = np.concatenate(
    [kp_rot * twist_error[:3], kp_pos * twist_error[3:]]
)
```

这样做的原因是：

- 位置误差和姿态误差的量纲不同；
- 实际中常常需要让姿态收敛稍慢一点或稍快一点；
- 分开调增益更容易调试。

---

### 3.7 6D 的伪逆与阻尼最小二乘

和 2D 完全同理，只是现在 Jacobian 是 `6 x n`。

伪逆版：

$$
\dot{q} = J_b^+ \mathcal{V}_{cmd}
$$

阻尼最小二乘版：

$$
\dot{q} = J_b^T (J_b J_b^T + \lambda^2 I)^{-1} \mathcal{V}_{cmd}
$$

代码对应：

```python
if method == "pinv":
    qdot = np.linalg.pinv(jacobian_b) @ commanded_twist
else:
    qdot = (
        jacobian_b.T
        @ np.linalg.inv(jacobian_b @ jacobian_b.T + (damping**2) * np.eye(6, dtype=np.float64))
        @ commanded_twist
    )
```

这部分是整个 6D diff-IK 的求解核心。

---

### 3.8 为什么 6D 版本还要限制 `max_qdot`

在 6D 场景下，即便用了 DLS，也可能在下列情况下出现较大的关节速度：

- 姿态误差过大；
- Jacobian 接近奇异；
- `kp_pos` / `kp_rot` 设置过大；
- 初始位姿离目标太远。

所以脚本增加了速度范数裁剪：

$$
\text{if } \|\dot{q}\| > \dot{q}_{max},
\quad
\dot{q} \leftarrow \dot{q} \cdot \frac{\dot{q}_{max}}{\|\dot{q}\|}
$$

代码对应：

```python
qdot_norm = np.linalg.norm(qdot)
if max_qdot > 0.0 and qdot_norm > max_qdot:
    qdot = qdot * (max_qdot / qdot_norm)
```

这相当于在数值层面给系统加了一个“速度保险丝”。

---

### 3.9 6D 离散更新与停止条件

关节更新仍然是显式欧拉：

$$
q_{k+1} = q_k + dt \cdot \dot{q}_k
$$

停止条件是同时满足：

$$
e_p < tol_{pos}
\quad \text{and} \quad
e_R < tol_{rot}
$$

也就是：

- 位置足够接近；
- 姿态也足够接近。

---

### 3.10 6D 脚本参数说明

| 参数 | 含义 | 默认值 | 影响 |
| --- | --- | --- | --- |
| `--method` | `pinv` 或 `dls` | `dls` | `dls` 更稳 |
| `--target-pos X Y Z` | 目标位置 | `[0.45, 0.16, 0.24]` | 决定末端目标点 |
| `--target-rpy R P Y` | 目标姿态，按 `Rz(yaw) @ Ry(pitch) @ Rx(roll)` 生成 | `[0.35, -0.45, 0.55]` | 决定目标朝向 |
| `--q0 q1 ... q6` | 初始 6 维关节角 | `[0.25, -0.75, 1.0, 0.3, -0.4, 0.2]` | 决定起始位姿 |
| `--dt` | 离散积分步长 | `0.05` | 越大越激进 |
| `--kp-pos` | 平移误差比例增益 | `3.0` | 影响位置收敛速度 |
| `--kp-rot` | 旋转误差比例增益 | `2.0` | 影响姿态收敛速度 |
| `--steps` | 最大迭代次数 | `220` | 防止长时间不收敛 |
| `--damping` | DLS 阻尼系数 | `0.12` | 越大越稳但更保守 |
| `--max-qdot` | 关节速度范数上限 | `2.5` | 避免关节速度爆炸 |
| `--tol-pos` | 位置误差阈值 | `2e-3` | 决定位置收敛标准 |
| `--tol-rot` | 姿态误差阈值 | `3e-3` | 决定姿态收敛标准 |
| `--base-height` | 肩部高度 | `0.15` | 改变机械臂几何 |
| `--upper-arm` | 上臂长度 | `0.32` | 改变几何和可达空间 |
| `--forearm` | 前臂长度 | `0.28` | 改变几何和可达空间 |
| `--tool` | 末端工具长度 | `0.12` | 改变零位末端位置 |
| `--output` | 输出图像路径 | `diff_ik_6d.png` | 保存结果图 |
| `--no-show` | 不弹窗 | `False` | 适合服务器环境 |

---

### 3.11 6D 推荐实验

#### 实验 1：标准 6D 跟踪

```bash
python diff_ik_6d.py
```

观察：

- 末端位置轨迹是否收敛到目标点；
- 姿态坐标轴是否对齐；
- 位置误差和旋转误差是否同时下降。

#### 实验 2：提高姿态收敛权重

```bash
python diff_ik_6d.py --kp-rot 4.0 --kp-pos 2.0
```

现象：

- 姿态可能更快贴近目标；
- 位置和姿态之间会有更明显的耦合。

#### 实验 3：尝试更激进的参数

```bash
python diff_ik_6d.py --kp-pos 6.0 --kp-rot 4.0 --dt 0.08 --method pinv
```

现象：

- 更容易出现震荡或较大的关节更新；
- `cond(J)` 大时更敏感。

#### 实验 4：增加阻尼观察稳定性

```bash
python diff_ik_6d.py --method dls --damping 0.25
```

现象：

- 收敛速度可能降低；
- 数值行为通常更平稳。

---

## 4. 两个脚本共通的算法结构

无论 2D 还是 6D，核心流程都一样：

1. 用前向运动学得到当前末端状态；
2. 计算目标和当前之间的误差；
3. 把误差乘以比例增益，得到期望任务空间速度；
4. 用 Jacobian 反解出关节速度；
5. 用 `dt` 更新关节；
6. 记录轨迹、误差和 Jacobian 条件数；
7. 达到阈值就提前停止。

抽象成统一公式就是：

$$
e_k = x^* - x(q_k)
$$

$$
v_k = K e_k
$$

$$
\dot{q}_k = J(q_k)^{+} v_k
\quad \text{or} \quad
\dot{q}_k = J(q_k)^T (J(q_k)J(q_k)^T + \lambda^2 I)^{-1} v_k
$$

$$
q_{k+1} = q_k + dt \cdot \dot{q}_k
$$

---

## 5. 参数调节经验

### 5.1 `kp`

- 太小：收敛慢；
- 太大：容易超调、抖动、震荡；
- 一般先从中等值开始，再逐步增大。

### 5.2 `dt`

- 太大：一步跨太远，可能错过线性化成立的范围；
- 太小：更稳定，但需要更多迭代。

### 5.3 `damping`

- 太小：更接近伪逆，可能更快，但接近奇异时不稳；
- 太大：更稳，但动作更保守，误差下降更慢。

### 5.4 `max_qdot`（6D）

- 太小：动作太保守，收敛慢；
- 太大：可能放大数值问题；
- 真机控制时通常必须保留。

### 5.5 `tol`

- 太严格：需要更多步数才能停止；
- 太宽松：更快结束，但精度下降。

---

## 6. 如何理解输出结果

两个脚本都会打印一些关键量。

### 2D 脚本打印项

- `method`：使用的是 `pinv` 还是 `dls`
- `initial q`：初始关节角
- `target`：目标位置
- `final ee`：最终末端位置
- `steps run`：实际迭代次数
- `final error`：最终位置误差范数
- `max Jacobian condition number`：仿真过程中最大的条件数

### 6D 脚本打印项

- `target position`：目标位置
- `target rpy`：目标姿态的 RPY 角
- `final position`：最终末端位置
- `final position error`：最终位置误差
- `final rotation error`：最终姿态误差
- `max Jacobian condition number`：Jacobian 最差病态程度的指示

通常来说：

- `final error` 越小越好；
- `steps run` 越小不一定越好，要看是不是震荡；
- `cond(J)` 越大，越要警惕数值不稳定和奇异问题。

---

## 7. 你可以重点观察的现象

### 2D 中重点观察

- 末端轨迹是否单调收敛到目标；
- `kp` 变小时是否明显变慢；
- 目标不可达时误差是否停在某个非零值；
- 奇异附近 `pinv` 是否比 `dls` 更敏感；
- `cond(J)` 高时是否对应轨迹不稳定。

### 6D 中重点观察

- 位置误差和姿态误差是否同时下降；
- `kp_pos` 和 `kp_rot` 的相对大小如何改变收敛节奏；
- DLS 在奇异附近是否更稳；
- `max_qdot` 是否有效抑制过大的关节更新。

---

## 8. 一句话总结

这两个脚本本质上都在做同一件事：

> 在每一个小时间步里，把“末端误差”变成“末端速度命令”，再通过 Jacobian 把它翻译成“关节速度命令”，最后积分成新的关节角。

2D 版本帮助你建立直觉；6D 版本则把同样的思路扩展到了 `SE(3)` 位姿空间，是理解真实机器人末端控制的一个非常直接的起点。
