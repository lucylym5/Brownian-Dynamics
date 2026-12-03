import numpy as np

""" in metal unit: Å, ps, eV """
""" 链参数 """
N = 300                       # 每条链珠子数
M = 100                       # 链数
B = 100                       # 刚性杆长，Å
INITIAL_POSITION = (0, 0, 0)
LC = (N - 1) * B

""" 物理常数 """
KBT = 2.57e-2                 # 298.24 K
ETA = 1.0e-3                  # Pa·s，暂取水的黏度
ZETA = (
    3.0 * np.pi * ETA * B 
    / 1.602176634e-1
)
MU = 85 * KBT / B             # 接触排斥力

""" 模拟参数 """
TAU_d = B**2 * ZETA / KBT     # ps，单珠扩散参考时间
TAU = 4321 * TAU_d            # ps
WI = 5
STRAIN_RATE = WI / TAU        # ps^-1

TOTAL_TIME = 1e4 * TAU_d
DT = 5e-4 * TAU_d             # 积分时间步
DT_PRE = DT

LOG_DT = 10 * TAU_d
LOG_STEP = int(round(LOG_DT / DT))

RANDOM_SEED = 2026


def velocity_gradient(strain_rate):
    return np.array([
        [strain_rate, 0.0, 0.0],
        [0.0, -strain_rate, 0.0],
        [0.0, 0.0, 0.0]
    ])
