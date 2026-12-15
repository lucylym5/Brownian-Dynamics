from collections.abc import Callable, Sequence

import numpy as np
from . import beadrod_chain as bc
from scipy.linalg import solve_banded     # 求解带状矩阵的线性方程组

def rod_tensions(
        r: np.ndarray,                # 上一步满足杆长约束的构象
        r_predicted: np.ndarray,      # 不考虑杆约束时的预测位置
        b: float,
        gamma: float,
        dt: float,
        *,
        tol: float = 1e-10,
        max_iterations: int = 50,
) -> np.ndarray:
    """ Newton 法求固定杆长约束的张力，返回形状为 (M, N-1) 的力 """
    r = np.asarray(r, dtype=float)
    r_predicted = np.asarray(r_predicted, dtype=float)
    
    directions = np.diff(r, axis=1) / b
    predicted_bonds = np.diff(r_predicted, axis=1) / b

    # 求杆张力为多少，才能把预测位置校正到杆长为 b。
    scaled_tensions = np.zeros(directions.shape[:2])    # 无量纲张力，shape=(M, N-1)

    for chain, (unit_bonds, bonds) in enumerate(zip(directions, predicted_bonds)):
        residual = 0.5 * (np.sum(bonds**2, axis=-1) - 1.0)    # shape=(M, N-1)
        error = np.max(np.abs(residual))
        jacobian = np.zeros((3, len(bonds)))                  # residual对无量纲张力的J
        for _ in range(max_iterations):
            if error <= tol:
                break

            jacobian[0, 1:] = np.sum(bonds[:-1] * unit_bonds[1:], axis=-1)
            jacobian[1] = -2.0 * np.sum(bonds * unit_bonds, axis=-1)
            jacobian[2, :-1] = np.sum(bonds[1:] * unit_bonds[:-1], axis=-1)
            try:
                delta = solve_banded((1, 1), jacobian, -residual)
            except np.linalg.LinAlgError as exc:
                raise RuntimeError(f"第 {chain + 1} 条链的张力雅可比奇异。") from exc

            bead_correction = bond_force(r[chain:chain + 1], delta[None, :], b)
            bond_correction = np.diff(bead_correction, axis=1)[0]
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
            )

    return (gamma * b / dt) * scaled_tensions


def bond_force(
        r: np.ndarray,
        rod_tensions: np.ndarray,     # 每根杆张力大小 shape=(M, N-1)
        b: float,
) -> np.ndarray:
    """ 刚性杆给珠子的张力 """
    r = np.asarray(r, dtype=float)
    rod_tensions = np.asarray(rod_tensions, dtype=float)
    q = r[:, 1:, :] - r[:, :-1, :]

    bond_force = rod_tensions[..., None] * (q / b)
    force = np.zeros_like(r)
    force[:, :-1, :] += bond_force
    force[:, 1:, :] -= bond_force
    return force


def beadrod_step(
    r: np.ndarray,
    velocity_field: Callable[[np.ndarray, np.ndarray], np.ndarray],
    voltage: np.ndarray,
    kBT: float,
    gamma: float,
    b: float,
    dt: float,
    mu: float,
    rng: np.random.Generator,
) -> np.ndarray:
    """用当前电压下的逐珠流速推进一步珠杆链 BD
    """
    r = np.asarray(r, dtype=float)
    flow_velocity = np.asarray(velocity_field(r, voltage), dtype=float)

    drift = flow_velocity + bc.contact_force(r, mu, b) / gamma
    brownian_displacement = np.sqrt(2.0 * kBT * dt / gamma) * rng.standard_normal(size=r.shape)
    predicted = r + dt * drift + brownian_displacement
    tensions = rod_tensions(r, predicted, b, gamma, dt)
    return predicted + (dt / gamma) * bond_force(r, tensions, b)
