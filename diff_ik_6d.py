import argparse
import os
from dataclasses import dataclass

import numpy as np

if not os.environ.get("DISPLAY"):
    import matplotlib

    matplotlib.use("Agg")

import matplotlib.pyplot as plt


EPS = 1e-9


def near_zero(value: float) -> bool:
    return abs(value) < EPS


def skew(vec: np.ndarray) -> np.ndarray:
    return np.array(
        [
            [0.0, -vec[2], vec[1]],
            [vec[2], 0.0, -vec[0]],
            [-vec[1], vec[0], 0.0],
        ],
        dtype=np.float64,
    )


def vec_to_so3(omega: np.ndarray) -> np.ndarray:
    return skew(omega)


def so3_to_vec(so3mat: np.ndarray) -> np.ndarray:
    return np.array([so3mat[2, 1], so3mat[0, 2], so3mat[1, 0]], dtype=np.float64)


def vec_to_se3(twist: np.ndarray) -> np.ndarray:
    se3mat = np.zeros((4, 4), dtype=np.float64)
    se3mat[:3, :3] = vec_to_so3(twist[:3])
    se3mat[:3, 3] = twist[3:]
    return se3mat


def se3_to_vec(se3mat: np.ndarray) -> np.ndarray:
    return np.concatenate([so3_to_vec(se3mat[:3, :3]), se3mat[:3, 3]]).astype(
        np.float64
    )


def rp_to_trans(rotation: np.ndarray, position: np.ndarray) -> np.ndarray:
    transform = np.eye(4, dtype=np.float64)
    transform[:3, :3] = rotation
    transform[:3, 3] = position
    return transform


def trans_inv(transform: np.ndarray) -> np.ndarray:
    rotation = transform[:3, :3]
    position = transform[:3, 3]
    inverse = np.eye(4, dtype=np.float64)
    inverse[:3, :3] = rotation.T
    inverse[:3, 3] = -rotation.T @ position
    return inverse


def adjoint(transform: np.ndarray) -> np.ndarray:
    rotation = transform[:3, :3]
    position = transform[:3, 3]
    adj = np.zeros((6, 6), dtype=np.float64)
    adj[:3, :3] = rotation
    adj[3:, :3] = skew(position) @ rotation
    adj[3:, 3:] = rotation
    return adj


def matrix_exp3(so3mat: np.ndarray) -> np.ndarray:
    omega_theta = so3_to_vec(so3mat)
    theta = np.linalg.norm(omega_theta)
    if near_zero(theta):
        return np.eye(3, dtype=np.float64) + so3mat
    omega_hat = so3mat / theta
    return (
        np.eye(3, dtype=np.float64)
        + np.sin(theta) * omega_hat
        + (1.0 - np.cos(theta)) * (omega_hat @ omega_hat)
    )


def matrix_log3(rotation: np.ndarray) -> np.ndarray:
    acos_input = np.clip((np.trace(rotation) - 1.0) / 2.0, -1.0, 1.0)
    if np.isclose(acos_input, 1.0):
        return np.zeros((3, 3), dtype=np.float64)
    if np.isclose(acos_input, -1.0):
        theta = np.pi
        if not near_zero(1.0 + rotation[2, 2]):
            omega = np.array(
                [rotation[0, 2], rotation[1, 2], 1.0 + rotation[2, 2]],
                dtype=np.float64,
            )
            omega /= np.sqrt(2.0 * (1.0 + rotation[2, 2]))
        elif not near_zero(1.0 + rotation[1, 1]):
            omega = np.array(
                [rotation[0, 1], 1.0 + rotation[1, 1], rotation[2, 1]],
                dtype=np.float64,
            )
            omega /= np.sqrt(2.0 * (1.0 + rotation[1, 1]))
        else:
            omega = np.array(
                [1.0 + rotation[0, 0], rotation[1, 0], rotation[2, 0]],
                dtype=np.float64,
            )
            omega /= np.sqrt(2.0 * (1.0 + rotation[0, 0]))
        return vec_to_so3(theta * omega)
    theta = np.arccos(acos_input)
    return theta / (2.0 * np.sin(theta)) * (rotation - rotation.T)


def matrix_exp6(se3mat: np.ndarray) -> np.ndarray:
    omega_theta = so3_to_vec(se3mat[:3, :3])
    theta = np.linalg.norm(omega_theta)
    transform = np.eye(4, dtype=np.float64)
    if near_zero(theta):
        transform[:3, 3] = se3mat[:3, 3]
        return transform
    omega_hat = se3mat[:3, :3] / theta
    rotation = matrix_exp3(se3mat[:3, :3])
    g_theta = (
        np.eye(3, dtype=np.float64) * theta
        + (1.0 - np.cos(theta)) * omega_hat
        + (theta - np.sin(theta)) * (omega_hat @ omega_hat)
    )
    transform[:3, :3] = rotation
    transform[:3, 3] = g_theta @ (se3mat[:3, 3] / theta)
    return transform


def matrix_log6(transform: np.ndarray) -> np.ndarray:
    rotation = transform[:3, :3]
    position = transform[:3, 3]
    log_transform = np.zeros((4, 4), dtype=np.float64)
    omega_mat = matrix_log3(rotation)
    if np.allclose(omega_mat, 0.0):
        log_transform[:3, 3] = position
        return log_transform
    theta = np.arccos(np.clip((np.trace(rotation) - 1.0) / 2.0, -1.0, 1.0))
    omega_sq = omega_mat @ omega_mat
    g_inv = (
        np.eye(3, dtype=np.float64)
        - 0.5 * omega_mat
        + ((1.0 / theta) - 0.5 / np.tan(theta / 2.0)) * omega_sq / theta
    )
    log_transform[:3, :3] = omega_mat
    log_transform[:3, 3] = g_inv @ position
    return log_transform


def rot_x(angle: float) -> np.ndarray:
    c = np.cos(angle)
    s = np.sin(angle)
    return np.array([[1.0, 0.0, 0.0], [0.0, c, -s], [0.0, s, c]], dtype=np.float64)


def rot_y(angle: float) -> np.ndarray:
    c = np.cos(angle)
    s = np.sin(angle)
    return np.array([[c, 0.0, s], [0.0, 1.0, 0.0], [-s, 0.0, c]], dtype=np.float64)


def rot_z(angle: float) -> np.ndarray:
    c = np.cos(angle)
    s = np.sin(angle)
    return np.array([[c, -s, 0.0], [s, c, 0.0], [0.0, 0.0, 1.0]], dtype=np.float64)


def rpy_to_rot(roll: float, pitch: float, yaw: float) -> np.ndarray:
    return rot_z(yaw) @ rot_y(pitch) @ rot_x(roll)


def screw_axis(omega: np.ndarray, point: np.ndarray) -> np.ndarray:
    return np.concatenate([omega, -np.cross(omega, point)]).astype(np.float64)


def transform_point(transform: np.ndarray, point: np.ndarray) -> np.ndarray:
    point_h = np.concatenate([point, np.array([1.0], dtype=np.float64)])
    return (transform @ point_h)[:3]


def fk_space(home: np.ndarray, screw_axes: np.ndarray, q: np.ndarray) -> np.ndarray:
    transform = np.eye(4, dtype=np.float64)
    for i in range(q.shape[0]):
        transform = transform @ matrix_exp6(vec_to_se3(screw_axes[:, i] * q[i]))
    return transform @ home


def jacobian_space(screw_axes: np.ndarray, q: np.ndarray) -> np.ndarray:
    joint_count = q.shape[0]
    jacobian = np.zeros((6, joint_count), dtype=np.float64)
    jacobian[:, 0] = screw_axes[:, 0]
    transform = np.eye(4, dtype=np.float64)
    for i in range(1, joint_count):
        transform = transform @ matrix_exp6(vec_to_se3(screw_axes[:, i - 1] * q[i - 1]))
        jacobian[:, i] = adjoint(transform) @ screw_axes[:, i]
    return jacobian


@dataclass
class SpatialArm6D:
    base_height: float = 0.15
    upper_arm: float = 0.32
    forearm: float = 0.28
    tool: float = 0.12

    def __post_init__(self) -> None:
        shoulder = np.array([0.0, 0.0, self.base_height], dtype=np.float64)
        elbow = np.array([self.upper_arm, 0.0, self.base_height], dtype=np.float64)
        wrist = np.array(
            [self.upper_arm + self.forearm, 0.0, self.base_height], dtype=np.float64
        )

        axes = [
            np.array([0.0, 0.0, 1.0], dtype=np.float64),
            np.array([0.0, 1.0, 0.0], dtype=np.float64),
            np.array([0.0, 1.0, 0.0], dtype=np.float64),
            np.array([1.0, 0.0, 0.0], dtype=np.float64),
            np.array([0.0, 1.0, 0.0], dtype=np.float64),
            np.array([0.0, 0.0, 1.0], dtype=np.float64),
        ]
        axis_points = [
            np.zeros(3, dtype=np.float64),
            shoulder,
            elbow,
            wrist,
            wrist,
            wrist,
        ]

        self.screw_axes = np.column_stack(
            [screw_axis(axis, point) for axis, point in zip(axes, axis_points)]
        )
        self.home = np.eye(4, dtype=np.float64)
        self.home[:3, 3] = np.array(
            [self.upper_arm + self.forearm + self.tool, 0.0, self.base_height],
            dtype=np.float64,
        )
        self.home_points = [
            np.zeros(3, dtype=np.float64),
            shoulder,
            elbow,
            wrist,
            self.home[:3, 3].copy(),
        ]
        self.affected_joints = [0, 1, 2, 3, 6]

    def fk(self, q: np.ndarray) -> np.ndarray:
        return fk_space(self.home, self.screw_axes, q)

    def body_jacobian(self, q: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        transform = self.fk(q)
        jacobian_s = jacobian_space(self.screw_axes, q)
        jacobian_b = adjoint(trans_inv(transform)) @ jacobian_s
        return transform, jacobian_b

    def arm_points(self, q: np.ndarray) -> np.ndarray:
        points = []
        for joint_count, home_point in zip(self.affected_joints, self.home_points):
            transform = np.eye(4, dtype=np.float64)
            for i in range(joint_count):
                transform = transform @ matrix_exp6(
                    vec_to_se3(self.screw_axes[:, i] * q[i])
                )
            points.append(transform_point(transform, home_point))
        return np.vstack(points)


@dataclass
class SpatialResult:
    q_hist: np.ndarray
    ee_hist: np.ndarray
    pos_err_hist: np.ndarray
    rot_err_hist: np.ndarray
    cond_hist: np.ndarray
    final_transform: np.ndarray
    steps_run: int
    final_pos_error: float
    final_rot_error: float


def pose_errors(
    current: np.ndarray, target: np.ndarray
) -> tuple[np.ndarray, float, float]:
    transform_error = trans_inv(current) @ target
    body_twist_error = se3_to_vec(matrix_log6(transform_error))
    pos_error = float(np.linalg.norm(target[:3, 3] - current[:3, 3]))
    rot_error = float(
        np.linalg.norm(so3_to_vec(matrix_log3(current[:3, :3].T @ target[:3, :3])))
    )
    return body_twist_error, pos_error, rot_error


def diff_ik_step(
    arm: SpatialArm6D,
    q: np.ndarray,
    target: np.ndarray,
    dt: float,
    kp_pos: float,
    kp_rot: float,
    method: str,
    damping: float,
    max_qdot: float,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, float, float, float]:
    current, jacobian_b = arm.body_jacobian(q)
    twist_error, _, _ = pose_errors(current, target)
    commanded_twist = np.concatenate(
        [kp_rot * twist_error[:3], kp_pos * twist_error[3:]]
    )

    if method == "pinv":
        qdot = np.linalg.pinv(jacobian_b) @ commanded_twist
    else:
        qdot = (
            jacobian_b.T
            @ np.linalg.inv(
                jacobian_b @ jacobian_b.T + (damping**2) * np.eye(6, dtype=np.float64)
            )
            @ commanded_twist
        )

    qdot_norm = np.linalg.norm(qdot)
    if max_qdot > 0.0 and qdot_norm > max_qdot:
        qdot = qdot * (max_qdot / qdot_norm)

    q_next = q + dt * qdot
    next_transform = arm.fk(q_next)
    _, pos_error, rot_error = pose_errors(next_transform, target)
    cond_value = float(np.linalg.cond(jacobian_b))
    return q_next, qdot, next_transform, pos_error, rot_error, cond_value


def simulate(
    arm: SpatialArm6D,
    q0: np.ndarray,
    target: np.ndarray,
    steps: int,
    dt: float,
    kp_pos: float,
    kp_rot: float,
    method: str,
    damping: float,
    max_qdot: float,
    tol_pos: float,
    tol_rot: float,
) -> SpatialResult:
    q = q0.astype(np.float64).copy()
    current = arm.fk(q)
    _, pos_error, rot_error = pose_errors(current, target)

    q_hist = [q.copy()]
    ee_hist = [current[:3, 3].copy()]
    pos_err_hist = [pos_error]
    rot_err_hist = [rot_error]
    cond_hist = [float(np.linalg.cond(arm.body_jacobian(q)[1]))]

    for _ in range(steps):
        q, _, current, pos_error, rot_error, cond_value = diff_ik_step(
            arm=arm,
            q=q,
            target=target,
            dt=dt,
            kp_pos=kp_pos,
            kp_rot=kp_rot,
            method=method,
            damping=damping,
            max_qdot=max_qdot,
        )
        q_hist.append(q.copy())
        ee_hist.append(current[:3, 3].copy())
        pos_err_hist.append(pos_error)
        rot_err_hist.append(rot_error)
        cond_hist.append(cond_value)
        if pos_error < tol_pos and rot_error < tol_rot:
            break

    return SpatialResult(
        q_hist=np.array(q_hist),
        ee_hist=np.array(ee_hist),
        pos_err_hist=np.array(pos_err_hist),
        rot_err_hist=np.array(rot_err_hist),
        cond_hist=np.array(cond_hist),
        final_transform=current,
        steps_run=len(q_hist) - 1,
        final_pos_error=float(pos_err_hist[-1]),
        final_rot_error=float(rot_err_hist[-1]),
    )


def draw_frame(
    ax, transform: np.ndarray, label: str, length: float = 0.08, alpha: float = 1.0
) -> None:
    origin = transform[:3, 3]
    rotation = transform[:3, :3]
    colors = ["r", "g", "b"]
    for axis_idx, color in enumerate(colors):
        direction = rotation[:, axis_idx] * length
        ax.quiver(
            origin[0],
            origin[1],
            origin[2],
            direction[0],
            direction[1],
            direction[2],
            color=color,
            alpha=alpha,
            arrow_length_ratio=0.2,
        )
    ax.text(origin[0], origin[1], origin[2], label)


def set_axes_equal(ax) -> None:
    x_limits = ax.get_xlim3d()
    y_limits = ax.get_ylim3d()
    z_limits = ax.get_zlim3d()
    x_range = abs(x_limits[1] - x_limits[0])
    y_range = abs(y_limits[1] - y_limits[0])
    z_range = abs(z_limits[1] - z_limits[0])
    max_range = max(x_range, y_range, z_range) / 2.0
    x_middle = np.mean(x_limits)
    y_middle = np.mean(y_limits)
    z_middle = np.mean(z_limits)
    ax.set_xlim3d([x_middle - max_range, x_middle + max_range])
    ax.set_ylim3d([y_middle - max_range, y_middle + max_range])
    ax.set_zlim3d([z_middle - max_range, z_middle + max_range])


def plot_result(
    arm: SpatialArm6D,
    result: SpatialResult,
    target: np.ndarray,
    output: str,
    show: bool,
) -> None:
    fig = plt.figure(figsize=(12, 5))
    ax3d = fig.add_subplot(1, 2, 1, projection="3d")
    ax_err = fig.add_subplot(1, 2, 2)

    start_arm = arm.arm_points(result.q_hist[0])
    final_arm = arm.arm_points(result.q_hist[-1])
    ee_hist = result.ee_hist

    ax3d.plot(
        start_arm[:, 0],
        start_arm[:, 1],
        start_arm[:, 2],
        "-o",
        color="tab:green",
        label="start arm",
    )
    ax3d.plot(
        final_arm[:, 0],
        final_arm[:, 1],
        final_arm[:, 2],
        "-o",
        color="tab:orange",
        label="final arm",
    )
    ax3d.plot(
        ee_hist[:, 0],
        ee_hist[:, 1],
        ee_hist[:, 2],
        color="tab:blue",
        linewidth=2,
        label="EE path",
    )
    ax3d.scatter(
        [target[0, 3]],
        [target[1, 3]],
        [target[2, 3]],
        color="tab:red",
        s=70,
        label="target",
    )
    draw_frame(ax3d, target, label="target", length=0.08, alpha=0.9)
    draw_frame(ax3d, result.final_transform, label="final", length=0.08, alpha=0.7)
    ax3d.set_xlabel("x [m]")
    ax3d.set_ylabel("y [m]")
    ax3d.set_zlabel("z [m]")
    ax3d.set_title("6D Diff-IK pose tracking")
    ax3d.legend(loc="best")
    set_axes_equal(ax3d)

    (pos_line,) = ax_err.plot(
        result.pos_err_hist, color="tab:blue", linewidth=2, label="position error [m]"
    )
    (rot_line,) = ax_err.plot(
        result.rot_err_hist,
        color="tab:orange",
        linewidth=2,
        label="rotation error [rad]",
    )
    ax_err.set_xlabel("iteration")
    ax_err.set_title("Convergence")
    ax_err.grid(True, alpha=0.3)

    ax_cond = ax_err.twinx()
    (cond_line,) = ax_cond.plot(
        result.cond_hist, color="tab:gray", alpha=0.6, label="cond(J)"
    )
    ax_cond.set_ylabel("Jacobian condition number")

    lines = [pos_line, rot_line, cond_line]
    ax_err.legend(lines, [line.get_label() for line in lines], loc="upper right")

    fig.tight_layout()
    fig.savefig(output, dpi=160, bbox_inches="tight")
    print(f"Saved plot to {output}")

    if show:
        plt.show()
    else:
        plt.close(fig)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Runnable 6D differential IK demo.")
    parser.add_argument("--method", choices=["pinv", "dls"], default="dls")
    parser.add_argument("--target-pos", nargs=3, type=float, default=[0.45, 0.16, 0.24])
    parser.add_argument(
        "--target-rpy", nargs=3, type=float, default=[0.35, -0.45, 0.55]
    )
    parser.add_argument(
        "--q0", nargs=6, type=float, default=[0.25, -0.75, 1.0, 0.3, -0.4, 0.2]
    )
    parser.add_argument("--dt", type=float, default=0.05)
    parser.add_argument("--kp-pos", type=float, default=3.0)
    parser.add_argument("--kp-rot", type=float, default=2.0)
    parser.add_argument("--steps", type=int, default=220)
    parser.add_argument("--damping", type=float, default=0.12)
    parser.add_argument("--max-qdot", type=float, default=2.5)
    parser.add_argument("--tol-pos", type=float, default=2e-3)
    parser.add_argument("--tol-rot", type=float, default=3e-3)
    parser.add_argument("--base-height", type=float, default=0.15)
    parser.add_argument("--upper-arm", type=float, default=0.32)
    parser.add_argument("--forearm", type=float, default=0.28)
    parser.add_argument("--tool", type=float, default=0.12)
    parser.add_argument("--output", type=str, default="diff_ik_6d.png")
    parser.add_argument("--no-show", action="store_true")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    arm = SpatialArm6D(
        base_height=args.base_height,
        upper_arm=args.upper_arm,
        forearm=args.forearm,
        tool=args.tool,
    )
    q0 = np.array(args.q0, dtype=np.float64)
    target_position = np.array(args.target_pos, dtype=np.float64)
    target_rotation = rpy_to_rot(*args.target_rpy)
    target = rp_to_trans(target_rotation, target_position)

    result = simulate(
        arm=arm,
        q0=q0,
        target=target,
        steps=args.steps,
        dt=args.dt,
        kp_pos=args.kp_pos,
        kp_rot=args.kp_rot,
        method=args.method,
        damping=args.damping,
        max_qdot=args.max_qdot,
        tol_pos=args.tol_pos,
        tol_rot=args.tol_rot,
    )

    print(f"method: {args.method}")
    print(f"initial q: {q0}")
    print(f"target position: {target_position}")
    print(f"target rpy: {np.array(args.target_rpy, dtype=np.float64)}")
    print(f"final position: {result.final_transform[:3, 3]}")
    print(f"steps run: {result.steps_run}")
    print(f"final position error: {result.final_pos_error:.6f}")
    print(f"final rotation error: {result.final_rot_error:.6f}")
    print(f"max Jacobian condition number: {np.max(result.cond_hist):.3f}")

    show_plot = not args.no_show and bool(os.environ.get("DISPLAY"))
    if not show_plot and not args.no_show:
        print("DISPLAY is not available; saving the figure without opening a window.")

    plot_result(arm, result, target=target, output=args.output, show=show_plot)


if __name__ == "__main__":
    main()
