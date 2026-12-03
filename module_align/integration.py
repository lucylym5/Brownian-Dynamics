import numpy as np
from . import necklace_chain as nc
from scipy.linalg import solve_banded     # 求解带状矩阵的线性方程组

def rod_tensions(
        r: np.ndarray,
        r_predicted: np.ndarray,
        b: float,
        gamma: float,
        dt: float,
        *,
        tol: float = 1e-10,
        max_iterations: int = 50,
) -> np.ndarray:
    """用 Newton 法求固定杆长约束的张力，返回形状为 (M, N-1) 的力。

    r 是上一步满足杆长约束的构象，r_predicted 是加入流场、接触排斥和
    布朗位移后的无约束预测位置，两者的形状均为 (M, N, dimension)。
    用 r 的杆方向计算校正位置 r_predicted + dt/gamma * tension(r, T, b)。
    tol 是无量纲的半平方杆长残差容限。
    """
    if not np.all(np.isfinite([b, gamma, dt, tol])) or min(b, gamma, dt, tol) <= 0:
        raise ValueError("b、gamma、dt 和 tol 必须为有限正数。")
    if max_iterations < 1:
        raise ValueError("max_iterations 必须至少为 1。")

    r = np.asarray(r, dtype=float)
    r_predicted = np.asarray(r_predicted, dtype=float)
    if r.ndim != 3 or r.shape != r_predicted.shape or min(r.shape[1:]) < 1:
        raise ValueError("r 和 r_predicted 必须具有相同的形状 (M, N, dimension)。")
    if not np.all(np.isfinite(r)) or not np.all(np.isfinite(r_predicted)):
        raise ValueError("r 和 r_predicted 必须为有限坐标。")

    directions = nc.connection_vector(r) / b
    predicted_bonds = nc.connection_vector(r_predicted) / b
    # 求无量纲张力 λ = dt*T/(gamma*b)，杆向量也以 b 为单位。
    scaled_tensions = np.zeros(directions.shape[:2])
    if r.shape[1] == 1:
        return scaled_tensions

    for chain, (unit_bonds, bonds) in enumerate(zip(directions, predicted_bonds)):
        residual = 0.5 * (np.sum(bonds**2, axis=-1) - 1.0)
        error = np.max(np.abs(residual))
        jacobian = np.zeros((3, len(bonds)))
        for _ in range(max_iterations):
            if error <= tol:
                break

            # Somasi et al. (2002), 式 (25)–(30)：每个约束只耦合相邻两根杆。
            jacobian[0, 1:] = np.sum(bonds[:-1] * unit_bonds[1:], axis=-1)
            jacobian[1] = -2.0 * np.sum(bonds * unit_bonds, axis=-1)
            jacobian[2, :-1] = np.sum(bonds[1:] * unit_bonds[:-1], axis=-1)
            try:
                delta = solve_banded((1, 1), jacobian, -residual)
            except np.linalg.LinAlgError as exc:
                raise RuntimeError(f"第 {chain + 1} 条链的张力雅可比奇异。") from exc

            bead_correction = nc.tension(r[chain:chain + 1], delta[None, :], b)
            bond_correction = nc.connection_vector(bead_correction)[0]
            step = 1.0
            for _ in range(20):
                trial_bonds = bonds + step * bond_correction
                trial_residual = 0.5 * (np.sum(trial_bonds**2, axis=-1) - 1.0)
                trial_error = np.max(np.abs(trial_residual))
                if trial_error < error:
                    scaled_tensions[chain] += step * delta
                    bonds, residual, error = trial_bonds, trial_residual, trial_error
                    break
                step *= 0.5
            else:
                break

        if error > tol:
            raise RuntimeError(
                f"第 {chain + 1} 条链的杆张力未收敛，杆长残差为 {error:.3g}。"
                "请检查预测位移和时间步长。"
            )

    return (gamma * b / dt) * scaled_tensions


""" Newton法更新r """
def fene_newton_step(
        r: np.ndarray,
        velocity_gradient: np.ndarray,
        kBT: float,
        gamma: float,
        H: float,
        Q0_square: float,
        dt: float,
        epsilon_ev,
        sigma_ev,
        rng,
        max_iterations=500,
        tol=1e-9,
):
    M, N, dimension = r.shape
    
    Q0 = np.sqrt(Q0_square)
    D = kBT / gamma

    flow_term = r @ velocity_gradient.T * dt
    noise = np.sqrt(2 * D * dt) * rng.standard_normal(size = r.shape)
    ev_force = nc.WCA_force(r, epsilon_ev, sigma_ev)
    r_mid = r + flow_term + ev_force * dt / gamma + noise  # 不考虑弹簧力时的位置

    # 正确新位置与 r_mid 残差
    def equation_residual(r_new):
        force = nc.spring_force(
            "FENE", r_new, H, Q0_square
        )

        return (
            r_new
            - r_mid
            - force * dt / gamma
        )

    # 求position处切线方向
    def fene_jacobian(position, H, Q0_square, dt, gamma):
        M, N, dimension = position.shape

        q = nc.connection_vector(position)
        s = 1 - np.sum(q**2, axis=-1) / Q0_square   # 1 - |q|^2/Q0^2

        identity = np.eye(dimension)                # 单位矩阵
        stiffness = H * (                           # 每根弹簧的张力导数，∂T/∂q，shape = (M, N-1, 3, 3)
            identity / s [..., None, None]
            + 2 * q[..., :, None] * q[..., None, :]
            / (Q0_square * s[..., None, None]**2)
        )

        size = N * dimension

        J = np.broadcast_to(
            np.eye(size), (M, size, size)
        ).copy()

        for i in range(N-1):
            left = slice(i * dimension, (i+1) * dimension)
            right = slice((i+1) * dimension, (i+2)*dimension)

            block = (dt / gamma) * stiffness[:, i]

            J[:, left, left] += block
            J[:, right, right] += block
            J[:, left, right] -= block
            J[:, right, left] -= block
        
        return J


    # Newton法（沿切线方向修正）迭代更新位置
    candidate_position = r.copy()

    for _ in range(max_iterations):
        residual = equation_residual(candidate_position)
        residual_norm = np.linalg.norm(residual)    # 残差的模长
        
        # 残差符合要求时，输出
        if np.max(np.abs(residual)) < tol:
            candidate_position -= candidate_position.mean(axis=1, keepdims=True)    # 去除质心漂移
            return candidate_position

        rhs = -residual.reshape(M, N * dimension, 1)                    # N*dimension 个未知数和方程
        J = fene_jacobian(candidate_position, H, Q0_square, dt, gamma)
        direction = np.linalg.solve(J,rhs).reshape(M, N, dimension)
        correction=1

        for _ in range(50):
            trial_position = candidate_position + correction * direction
            trial_q = nc.connection_vector(trial_position)
            trial_q_square = np.sum(trial_q**2, axis=-1)

            if np.all(trial_q_square < Q0_square):    # 判断弹簧伸长是否越界
                trial_residual = equation_residual(trial_position)
                if np.linalg.norm(trial_residual) < residual_norm:    # 修正后残差减小，接受这次修正
                    candidate_position = trial_position
                    break
            correction *= 0.5    # 越界或残差未减小，减小修正幅度   
        else:
            raise RuntimeError("位置修正失败，建议减小时间步 dt。")  
    else:   
        residual = equation_residual(candidate_position)
        if np.max(np.abs(residual)) < tol:
            candidate_position -= candidate_position.mean(axis=1, keepdims=True)    # 去除质心漂移
            return candidate_position
        else: 
            raise RuntimeError(
            "FENE 隐式求解未收敛，建议减小 dt 或增加最大循环次数。"
            )