""" 从关流轨迹拟合松弛时间并保存拟合记录 """

import argparse
from datetime import datetime
from tempfile import TemporaryDirectory
from pathlib import Path
from uuid import uuid4

import numpy as np
from scipy.optimize import curve_fit

from . import parameters as param


def fit_relaxation_time(time, frames):
    """ 用关流轨迹中的所有链拟合一个松弛时间并保存记录。
    frames 按 (帧, 链, 珠子, xyz) 排列，单链输入可以省略链轴。
    """
    frames = np.asarray(frames)
    if frames.ndim == 3:
        frames = frames[:, None, :, :]
    if frames.ndim != 4 or frames.shape[-1] != 3:
        raise ValueError("frames 的形状错误。")

    chains, beads = frames.shape[1:3]
    if chains == 0 or beads < 2:
        raise ValueError("每帧至少需要一条链，每条链至少需要两颗珠子。")

    time = np.asarray(time, dtype=float)

    x = np.asarray(frames[..., 0], dtype=float)
    span_x = np.ptp(x, axis=-1)  # span_x.shape = (帧数, 链数)
    contour_length = (beads - 1) * param.B
    fractional_span = span_x / contour_length
    below_threshold = np.flatnonzero(fractional_span.mean(axis=1) <= 0.30)
    if below_threshold.size == 0:
        raise ValueError("平均轴向跨度尚未降到轮廓长的 30%。")

    start = below_threshold[0]
    if time.size - start < 3:
        raise ValueError("降到轮廓长的 30% 后至少需要三个时间点。")

    mean_squared_span = np.mean(fractional_span[start:] ** 2, axis=1)
    if mean_squared_span[0] <= np.min(mean_squared_span[1:]):
        raise ValueError("拟合区间内的均方轴向跨度未从起点下降。")

    # 缩放拟合窗口，避免时间单位和跨度量级影响优化。
    fit_time = time[start:] - time[start]
    scaled_time = fit_time / fit_time[-1]
    scaled_mean_squared_span = mean_squared_span / mean_squared_span[0]

    def decay(t, equilibrium, tau):
        return equilibrium + (1.0 - equilibrium) * np.exp(-t / tau)

    (_equilibrium, scaled_tau), _ = curve_fit(
        decay,
        scaled_time,
        scaled_mean_squared_span,
        p0=(min(scaled_mean_squared_span[-1], 0.9), 1.0 / 3.0),
        bounds=((0.0, np.finfo(float).eps), (1.0, np.inf)),
        gtol=1e-12,
    )
    tau = float(scaled_tau * fit_time[-1])

    # 储存拟合出的tau
    rows = (
        ("quantity", "value"),
        ("N", beads),
        ("M", chains),
        ("B", param.B),
        ("KBT", param.KBT),
        ("ETA", param.ETA),
        ("tau", tau),
    )
    output_dir = param.TAU_DIR
    output_dir.mkdir(exist_ok=True)
    filename = f"fit_{datetime.now():%Y%m%d_%H%M%S}_{uuid4().hex}.tsv"
    with TemporaryDirectory(dir=output_dir) as staging_dir:
        staged_file = Path(staging_dir) / filename
        staged_file.write_text(
            "".join(f"{quantity}\t{value}\n" for quantity, value in rows),
            encoding="utf-8",
        )
        staged_file.replace(output_dir / filename)
    return tau


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "trajectory",
        type=Path,
        help="含 time 和 positions 的关流轨迹.npz",
    )
    args = parser.parse_args()
    with np.load(args.trajectory, allow_pickle=False) as trajectory:
        time_ps = trajectory["time_ps"]
        position_key = "positions_A" if "positions_A" in trajectory else "positions"
        frames = trajectory[position_key]
        tau = fit_relaxation_time(time_ps, frames)
    
    print(f"松弛时间：tau = {tau:.17g} ps")

if __name__ == "__main__":
    main()
