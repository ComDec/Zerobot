import argparse
import os
from dataclasses import dataclass

import numpy as np

if not os.environ.get("DISPLAY"):
    import matplotlib

    matplotlib.use("Agg")

import matplotlib.animation as animation
import matplotlib.pyplot as plt


@dataclass
class PlanarArm2D:
    l1: float = 0.35
    l2: float = 0.25

    @property
    def reach_max(self) -> float:
        return self.l1 + self.l2

    @property
    def reach_min(self) -> float:
        return abs(self.l1 - self.l2)

    def fk(self, q: np.ndarray) -> np.ndarray:
        t1, t2 = q
        x = self.l1 * np.cos(t1) + self.l2 * np.cos(t1 + t2)
        y = self.l1 * np.sin(t1) + self.l2 * np.sin(t1 + t2)
        return np.array([x, y], dtype=np.float64)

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

    def arm_points(self, q: np.ndarray) -> np.ndarray:
        t1, t2 = q
        joint = np.array([self.l1 * np.cos(t1), self.l1 * np.sin(t1)], dtype=np.float64)
        ee = self.fk(q)
        return np.vstack([np.zeros(2, dtype=np.float64), joint, ee])


@dataclass
class PlanarResult:
    q_hist: np.ndarray
    ee_hist: np.ndarray
    qdot_hist: np.ndarray
    err_hist: np.ndarray
    cond_hist: np.ndarray
    steps_run: int
    final_error: float


def ik_step_pinv(
    arm: PlanarArm2D,
    q: np.ndarray,
    p_star: np.ndarray,
    dt: float,
    kp: float,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    p = arm.fk(q)
    e = p_star - p
    v = kp * e
    qdot = np.linalg.pinv(arm.jacobian(q)) @ v
    q_next = q + dt * qdot
    e_next = p_star - arm.fk(q_next)
    return q_next, qdot, e_next


def ik_step_dls(
    arm: PlanarArm2D,
    q: np.ndarray,
    p_star: np.ndarray,
    dt: float,
    kp: float,
    damping: float,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    p = arm.fk(q)
    e = p_star - p
    v = kp * e
    j = arm.jacobian(q)
    jj_t = j @ j.T
    qdot = j.T @ np.linalg.inv(jj_t + (damping**2) * np.eye(2, dtype=np.float64)) @ v
    q_next = q + dt * qdot
    e_next = p_star - arm.fk(q_next)
    return q_next, qdot, e_next


def simulate(
    arm: PlanarArm2D,
    q0: np.ndarray,
    p_star: np.ndarray,
    steps: int,
    dt: float,
    kp: float,
    method: str,
    damping: float,
    tol: float,
) -> PlanarResult:
    q = q0.astype(np.float64).copy()
    q_hist = [q.copy()]
    ee_hist = [arm.fk(q).copy()]
    qdot_hist = [np.zeros_like(q)]
    err_hist = [np.linalg.norm(p_star - ee_hist[-1])]
    cond_hist = [np.linalg.cond(arm.jacobian(q))]

    for step in range(steps):
        if method == "pinv":
            q, qdot, e = ik_step_pinv(arm, q, p_star, dt=dt, kp=kp)
        else:
            q, qdot, e = ik_step_dls(arm, q, p_star, dt=dt, kp=kp, damping=damping)

        ee = arm.fk(q)
        q_hist.append(q.copy())
        ee_hist.append(ee.copy())
        qdot_hist.append(qdot.copy())
        err_hist.append(np.linalg.norm(e))
        cond_hist.append(np.linalg.cond(arm.jacobian(q)))

        if np.linalg.norm(e) < tol:
            break

    return PlanarResult(
        q_hist=np.array(q_hist),
        ee_hist=np.array(ee_hist),
        qdot_hist=np.array(qdot_hist),
        err_hist=np.array(err_hist),
        cond_hist=np.array(cond_hist),
        steps_run=len(q_hist) - 1,
        final_error=float(err_hist[-1]),
    )


def plot_result(
    arm: PlanarArm2D,
    result: PlanarResult,
    p_star: np.ndarray,
    output: str,
    show: bool,
) -> None:
    ee_hist = result.ee_hist
    q_hist = result.q_hist
    err_hist = result.err_hist
    cond_hist = result.cond_hist

    start_arm = arm.arm_points(q_hist[0])
    final_arm = arm.arm_points(q_hist[-1])

    theta = np.linspace(0.0, 2.0 * np.pi, 400)

    fig, axes = plt.subplots(1, 2, figsize=(11, 5))

    ax = axes[0]
    ax.plot(
        arm.reach_max * np.cos(theta),
        arm.reach_max * np.sin(theta),
        "--",
        color="0.75",
        label="reach max",
    )
    ax.plot(
        arm.reach_min * np.cos(theta),
        arm.reach_min * np.sin(theta),
        ":",
        color="0.75",
        label="reach min",
    )
    ax.plot(
        ee_hist[:, 0],
        ee_hist[:, 1],
        color="tab:blue",
        linewidth=2,
        label="EE trajectory",
    )
    ax.scatter([ee_hist[0, 0]], [ee_hist[0, 1]], color="tab:green", label="start")
    ax.scatter([p_star[0]], [p_star[1]], color="tab:red", label="target")
    ax.plot(
        start_arm[:, 0],
        start_arm[:, 1],
        "-o",
        color="tab:green",
        alpha=0.7,
        label="start arm",
    )
    ax.plot(
        final_arm[:, 0],
        final_arm[:, 1],
        "-o",
        color="tab:orange",
        alpha=0.9,
        label="final arm",
    )
    ax.set_aspect("equal", adjustable="box")
    ax.set_xlabel("x [m]")
    ax.set_ylabel("y [m]")
    ax.set_title("2D Diff-IK trajectory")
    ax.legend(loc="best")
    ax.grid(True, alpha=0.3)

    ax = axes[1]
    ax.plot(err_hist, color="tab:purple", linewidth=2, label="position error")
    ax.plot(cond_hist, color="tab:gray", linewidth=1.5, alpha=0.8, label="cond(J)")
    ax.set_xlabel("iteration")
    ax.set_title("Convergence and conditioning")
    ax.grid(True, alpha=0.3)
    ax.legend(loc="best")

    fig.tight_layout()
    fig.savefig(output, dpi=160, bbox_inches="tight")
    print(f"Saved static plot to {output}")

    if show:
        plt.show()
    else:
        plt.close(fig)


def animate_result(
    arm: PlanarArm2D,
    result: PlanarResult,
    p_star: np.ndarray,
    output: str,
    fps: int,
    skip_frames: int,
    show: bool,
) -> None:
    q_hist = result.q_hist
    ee_hist = result.ee_hist
    err_hist = result.err_hist
    cond_hist = result.cond_hist

    frame_stride = max(1, skip_frames)
    frames = list(range(0, len(q_hist), frame_stride))
    if frames[-1] != len(q_hist) - 1:
        frames.append(len(q_hist) - 1)

    theta = np.linspace(0.0, 2.0 * np.pi, 400)
    fig, axes = plt.subplots(1, 2, figsize=(11, 5))

    ax = axes[0]
    ax.plot(
        arm.reach_max * np.cos(theta), arm.reach_max * np.sin(theta), "--", color="0.75"
    )
    ax.plot(
        arm.reach_min * np.cos(theta), arm.reach_min * np.sin(theta), ":", color="0.75"
    )
    ax.scatter([p_star[0]], [p_star[1]], color="tab:red", s=60, label="target")
    (arm_line,) = ax.plot(
        [], [], "-o", color="tab:orange", linewidth=3, markersize=6, label="arm"
    )
    (traj_line,) = ax.plot([], [], color="tab:blue", linewidth=2, label="EE trajectory")
    (ee_dot,) = ax.plot([], [], "o", color="tab:blue", markersize=8)
    status_text = ax.text(0.02, 0.98, "", transform=ax.transAxes, va="top")
    ax.set_aspect("equal", adjustable="box")
    ax.set_xlabel("x [m]")
    ax.set_ylabel("y [m]")
    ax.set_title("2D Diff-IK animation")
    ax.grid(True, alpha=0.3)
    ax.legend(loc="lower left")

    err_ax = axes[1]
    err_ax.set_xlim(0, len(err_hist) - 1)
    y_max = max(float(np.max(err_hist)), 1e-6) * 1.1
    err_ax.set_ylim(0, y_max)
    err_ax.set_xlabel("iteration")
    err_ax.set_ylabel("position error")
    err_ax.set_title("Live convergence")
    err_ax.grid(True, alpha=0.3)
    (err_line,) = err_ax.plot([], [], color="tab:purple", linewidth=2, label="error")
    cond_text = err_ax.text(0.02, 0.98, "", transform=err_ax.transAxes, va="top")
    err_ax.legend(loc="upper right")

    margin = 0.05 + arm.reach_max
    ax.set_xlim(-margin, margin)
    ax.set_ylim(-margin, margin)

    def update(frame_idx: int):
        idx = frames[frame_idx]
        points = arm.arm_points(q_hist[idx])
        arm_line.set_data(points[:, 0], points[:, 1])
        traj_line.set_data(ee_hist[: idx + 1, 0], ee_hist[: idx + 1, 1])
        ee_dot.set_data([ee_hist[idx, 0]], [ee_hist[idx, 1]])
        err_line.set_data(np.arange(idx + 1), err_hist[: idx + 1])
        status_text.set_text(
            f"iter={idx}\nerror={err_hist[idx]:.5f}\nq=[{q_hist[idx, 0]:.2f}, {q_hist[idx, 1]:.2f}]"
        )
        cond_text.set_text(f"cond(J)={cond_hist[idx]:.2f}")
        return arm_line, traj_line, ee_dot, err_line, status_text, cond_text

    anim = animation.FuncAnimation(
        fig,
        update,
        frames=len(frames),
        interval=max(1, int(1000 / max(1, fps))),
        blit=False,
        repeat=False,
    )

    save_path = output.lower()
    if save_path.endswith(".gif"):
        writer = animation.PillowWriter(fps=fps)
    elif save_path.endswith(".mp4"):
        if animation.writers.is_available("ffmpeg"):
            writer = animation.FFMpegWriter(fps=fps)
        else:
            raise RuntimeError(
                "ffmpeg is not available. Save as .gif or install ffmpeg."
            )
    else:
        raise ValueError("Animation output must end with .gif or .mp4")

    anim.save(output, writer=writer, dpi=120)
    print(f"Saved animation to {output}")

    if show:
        plt.show()
    else:
        plt.close(fig)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Runnable 2D differential IK demo with animation."
    )
    parser.add_argument("--method", choices=["pinv", "dls"], default="dls")
    parser.add_argument(
        "--target", nargs=2, type=float, default=[0.35, 0.25], metavar=("X", "Y")
    )
    parser.add_argument(
        "--q0", nargs=2, type=float, default=[0.2, 0.4], metavar=("T1", "T2")
    )
    parser.add_argument("--l1", type=float, default=0.35)
    parser.add_argument("--l2", type=float, default=0.25)
    parser.add_argument("--dt", type=float, default=0.02)
    parser.add_argument("--kp", type=float, default=4.0)
    parser.add_argument("--steps", type=int, default=250)
    parser.add_argument("--damping", type=float, default=0.05)
    parser.add_argument("--tol", type=float, default=1e-4)
    parser.add_argument("--output", type=str, default="diff_ik.png")
    parser.add_argument("--animate", action="store_true")
    parser.add_argument("--animate-output", type=str, default="diff_ik.gif")
    parser.add_argument("--fps", type=int, default=25)
    parser.add_argument("--skip-frames", type=int, default=1)
    parser.add_argument("--no-show", action="store_true")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    arm = PlanarArm2D(l1=args.l1, l2=args.l2)
    q0 = np.array(args.q0, dtype=np.float64)
    p_star = np.array(args.target, dtype=np.float64)

    target_radius = np.linalg.norm(p_star)
    if target_radius > arm.reach_max or target_radius < arm.reach_min:
        print(
            "Warning: target is outside the reachable annulus; the controller will approach the closest pose."
        )

    result = simulate(
        arm=arm,
        q0=q0,
        p_star=p_star,
        steps=args.steps,
        dt=args.dt,
        kp=args.kp,
        method=args.method,
        damping=args.damping,
        tol=args.tol,
    )

    print(f"method: {args.method}")
    print(f"link lengths: [{arm.l1}, {arm.l2}]")
    print(f"initial q: {q0}")
    print(f"target: {p_star}")
    print(f"final ee: {result.ee_hist[-1]}")
    print(f"steps run: {result.steps_run}")
    print(f"final error: {result.final_error:.6f}")
    print(f"max Jacobian condition number: {np.max(result.cond_hist):.3f}")

    show_plot = not args.no_show and bool(os.environ.get("DISPLAY"))
    if not show_plot and not args.no_show:
        print("DISPLAY is not available; saving figures without opening windows.")

    plot_result(
        arm,
        result,
        p_star=p_star,
        output=args.output,
        show=show_plot and not args.animate,
    )

    if args.animate:
        animate_result(
            arm,
            result,
            p_star=p_star,
            output=args.animate_output,
            fps=args.fps,
            skip_frames=args.skip_frames,
            show=show_plot,
        )


if __name__ == "__main__":
    main()
