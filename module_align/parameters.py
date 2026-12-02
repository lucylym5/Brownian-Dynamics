import numpy as np

""" in metal unit: Å, ps, eV """
""" 链参数 """
N = 300                     # 每条链珠子数
M = 100                     # 链数
B = 100                     # 刚性杆长，Å
INITIAL_POSITION = (0, 0, 0)

""" 物理常数 """
KBT = 2.55e-2              # 296 K
ETA = 1.0e-3               # Pa·s，暂取水的近似黏度
GAMMA = 3.0 * np.pi * ETA * (B * 1e-10) / 1.602176634e-11
MU = 35 * 6.2415e-4        # 排斥力：35 pN

""" 模拟参数 """
TAU_d = B**2 * GAMMA / KBT  # ps，单珠扩散参考时间
TAU = 4321 * TAU_d          # ps，论文对 300 珠刚性杆链的松弛时间拟合
WI = 2

STRAIN_RATE = WI / TAU      # ps^-1
TOTAL_STRAIN = 5
TOTAL_TIME = TOTAL_STRAIN / STRAIN_RATE
DT = 5e-4 * TAU_d           # ps，论文定义
DT_PRE = DT

LOG_STRAIN = 0.01
LOG_STEP = max(
    1,
    int(round(LOG_STRAIN / (STRAIN_RATE * DT)))
)


RANDOM_SEED = 2026


def velocity_gradient(strain_rate):
    return np.array([
        [strain_rate, 0.0, 0.0],
        [0.0, -strain_rate, 0.0],
        [0.0, 0.0, 0.0]
    ])
