""" bead position: r.shape = (M, N, 3)
    connection vector:  q = r[:, 1:, :] - [:, :-1, :]
""" 
from itertools import islice
from pathlib import Path
import re

import numpy as np
from scipy.spatial import cKDTree

from . import parameters as param

def read_frame(path: Path, id: int) -> np.ndarray:
    """ 读入初始链坐标 """
    with np.load(path, allow_pickle=False) as initial_state:
        chain_id = initial_state["chain_id"]
        matches = np.flatnonzero(chain_id == id)
        return initial_state["positions_A"][matches[0]].copy()


def coincident_check(r: np.ndarray) -> bool:
    return any(len(np.unique(chain, axis=0)) < len(chain) for chain in r)


def initialize_chain(
        M: int,
        N: int,
        b: float,
        *,
        path: Path | str | None = None,
        switch_read: int,    # 0 off, 1 on
        rng: np.random.Generator | None = None,
        equilibration_steps: int | None = None,
        kBT: float = param.KBT,
        gamma: float = param.ZETA,
        dt: float = param.DT_PRE,
        mu: float = param.MU,
) -> np.ndarray:
    """生成 M 条链，或从预平衡文件随机读入 M 条链 """
    shape = (M, N, 3)
    if switch_read == 1:
        with np.load(path, allow_pickle=False) as initial_state:
            chain_count = len(initial_state["chain_id"])
            positions = initial_state["positions_A"]
            indices = rng.choice(chain_count, size=M, replace=False)
            r = positions[indices]
        if coincident_check(r):
            raise ValueError(f"{path}: 抽取的构象中有珠子完全重合。")
        return r

    # 随机生成初始构象，还要进行无流预平衡
    for _ in range(100):
        directions = rng.standard_normal((M, N - 1, 3))
        norms = np.linalg.norm(directions, axis=-1, keepdims=True)
        if np.any(norms == 0):
            continue
        bonds = b * directions / norms
        r = np.zeros(shape)
        r[:, 1:, :] = np.cumsum(bonds, axis=1)
        r -= r.mean(axis=1, keepdims=True)
        if not coincident_check(r):
            return r
    else:
        raise RuntimeError("未生成无重合的初始构象。")


def contact_force(
        r: np.ndarray,
        mu: float,
        b: float,
) -> np.ndarray:
    """ 计算链内接触排斥 """
    r = np.asarray(r, dtype=float)
    force = np.zeros_like(r)

    search_radius = np.nextafter(max(0.0, b), np.inf)
    for chain, chain_force in zip(r, force):
        pairs = cKDTree(chain).query_pairs(search_radius, output_type="ndarray")
        left, right = pairs.T
        displacement = chain[right] - chain[left]
        distance = np.linalg.norm(displacement, axis=-1)
        if np.any(distance == 0):
            raise ValueError("链内两个珠子完全重合，排斥力方向未定义。")

        touching = distance < b
        pair_force = mu * (displacement[touching] / distance[touching, None])
        np.add.at(chain_force, left[touching], -pair_force)
        np.add.at(chain_force, right[touching], pair_force)
    return force

