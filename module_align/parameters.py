import csv
from decimal import Decimal, InvalidOperation
from math import isfinite
from pathlib import Path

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
WI = 5

TOTAL_TIME = 1e4 * TAU_d
DT = 5e-4 * TAU_d             # 积分时间步
DT_PRE = DT

LOG_DT = 10 * TAU_d
LOG_STEP = int(round(LOG_DT / DT))

RANDOM_SEED = 2026

TAU_DIR = Path(__file__).resolve().parents[0] / "relaxation_time"

def _load_relaxation_time():
    expected = {
        "N": Decimal(str(N)),
        "M": Decimal(str(M)),
        "B": Decimal(str(B)),
        "KBT": Decimal(str(KBT)),
        "ETA": Decimal(str(ETA)),
    }
    latest = None
    for path in RELAXATION_TIME_DIR.glob("*"):
        if not path.is_file():
            continue
        try:
            with path.open(encoding="utf-8-sig", newline="") as stream:
                reader = csv.reader(stream, delimiter="\t", strict=True)
                if next(reader, None) != ["quantity", "value"]:
                    continue
                rows = list(reader)
            if len(rows) != len(expected) + 1:
                continue
            values = dict(rows)
            if any(Decimal(values[name]) != value for name, value in expected.items()):
                continue
            tau = float(values["tau"])
            if not isfinite(tau) or tau <= 0:
                continue
            order = (path.stat().st_mtime_ns, path.name)
        except (OSError, ValueError, KeyError, InvalidOperation, csv.Error):
            continue
        if latest is None or order > latest[0]:
            latest = (order, tau)

    if latest is None:
        raise RuntimeError("未进行松弛时间拟合")
    return latest[1]


def __getattr__(name):
    # 拟合脚本只需基础参数，读取 TAU 或 STRAIN_RATE 时才查拟合记录。
    if name == "TAU":
        return _load_relaxation_time()  # ps
    if name == "STRAIN_RATE":
        return WI / _load_relaxation_time()  # ps^-1
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")


def velocity_gradient(strain_rate):
    return np.array([
        [strain_rate, 0.0, 0.0],
        [0.0, -strain_rate, 0.0],
        [0.0, 0.0, 0.0]
    ])
