""" bead position: r.shape = (M, N, 3)
    M: chain number, N: bead number, the position vector of this bead
    connection vector:  q = r[:, 1:, :] - [:, :-1, :]
""" 
import numpy as np


def connection_vector(
        r: np.ndarray,
):
    
    """ 珠间连接向量计算 """
    q = r[:, 1:, :] - r[:, :-1, :]
    
    return q


def tension(
        r: np.ndarray,
        rod_tensions: np.ndarray,
        b: float,     # rod length
) -> np.ndarray:
    
    """ 刚性杆给珠子的张力 """
    r = np.asarray(r, dtype=float)
    rod_tensions = np.asarray(rod_tensions, dtype=float)
    q = connection_vector(r)

    bond_force = rod_tensions[..., None] * (q / b)
    force = np.zeros_like(r)
    force[:, :-1, :] += bond_force
    force[:, 1:, :] -= bond_force
    return force


def initialize_chain(
        name: str,
        M: int, 
        N:int,
        kBT: float,
        H: float, 
        epsilon: float,
        sigma: float,
        rng,
        dimension=3,
        Q0_square=None,
        max_trials=1000,
        max_restarts=100,
):
    
    """ 初始化链构象 """
    if epsilon == 0 :
        if name == "Hookean":
            q = np.sqrt(kBT / H) * rng.standard_normal(size=(M, N - 1, dimension))
            r = np.zeros((M, N, dimension))                                          
            r[:, 1:, :] = np.cumsum(q, axis=1)
            r -= r.mean(axis=1, keepdims=True)
            return r
        else:
            direction = rng.standard_normal(size=(M, N - 1, dimension))
            norm = np.linalg.norm(direction, axis=-1, keepdims=True)
            direction /= norm
            x = rng.beta(
                dimension / 2,
                1 + H * Q0_square / (2 * kBT),
                size = (M, N - 1,1)
            )
            q = np.sqrt(Q0_square * x) * direction
            r = np.zeros((M, N, dimension))                                          
            r[:, 1:, :] = np.cumsum(q, axis=1)
            r -= r.mean(axis=1, keepdims=True)
            return r

    
    min_distance = 2**(1/6) * sigma
    min_distance2 = min_distance**2

    r = np.zeros((M, N, dimension))
    for m in range(M):
        for restart in range(max_restarts):
            r[m] = 0
            
            for n in range(1, N):
                for trial in range(max_trials):
                    if name == "Hookean":
                        q = np.sqrt(kBT / H) * rng.standard_normal(dimension)
                    else:
                        direction = rng.standard_normal(dimension)
                        norm = np.linalg.norm(direction)
                        if norm == 0:
                            continue
                        direction /= norm

                        x = rng.beta(
                            dimension / 2,
                            1 + H * Q0_square / (2 * kBT),
                        )
                        q = np.sqrt(Q0_square * x) * direction
                    
                    # 新位置与全部已放置珠子比较
                    candidate = r[m, n-1] + q
                    dr = candidate - r[m, :n]
                    distance2 = np.sum(dr**2, axis=-1)
                    if np.all(distance2 >= min_distance2):
                        r[m, n] = candidate
                        break
                else:
                    # 当前珠子放置失败，重新生成整条链
                    break
            else:
                # 全部珠子放置成功，结束本条链的重试
                break
        else:
            raise RuntimeError(
                f"第 {m} 条链生成失败，请检查参数或增加尝试次数。"
            ) 
        
    r -= r.mean(axis=1, keepdims=True)
    return r


def contact_force(
        r: np.ndarray,
        mu: float,
        b: float,
) -> np.ndarray:
    """按式 (S4) 计算链内接触排斥，mu 为单对珠子的力值，b 为截止距离。"""
    r = np.asarray(r, dtype=float)
    force = np.zeros_like(r)
    if mu == 0:
        return force

    # 按珠序间隔遍历，每条链内的每对珠子恰好计算一次。
    for gap in range(1, r.shape[1]):
        displacement = r[:, gap:, :] - r[:, :-gap, :]
        distance = np.linalg.norm(displacement, axis=-1)
        if np.any(distance == 0):
            raise ValueError("链内两个珠子完全重合，接触排斥方向未定义。")

        pair_force = np.zeros_like(displacement)
        np.divide(
            displacement,
            distance[..., None],
            out=pair_force,
            where=(distance < b)[..., None],
        )
        pair_force *= mu
        force[:, gap:, :] += pair_force
        force[:, :-gap, :] -= pair_force
    return force

