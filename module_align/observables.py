import numpy as np
from scipy.optimize import curve_fit


def obervables(r):

    relative = r - r.mean(axis=1, keepdims=True)           # 珠子相对质心的位置向量

    rg2 = np.mean(np.sum(relative**2, axis=-1), axis=1)

    end_to_end = r[:, -1, :] - r[:, 0, :]
    end2 = np.sum(end_to_end**2, axis=-1)

    span_x = np.ptp(r[:, :, 0], axis=1)                    # x方向伸展量

    return rg2, end2, span_x


def fit_extension_relaxation_time(time, span_x, contour_length):
    """按 Soh 等 (2018) 式 (3) 拟合关流后的均方轴向跨度。

    time 为各采样帧的时间，span_x 的形状为 (帧数, 链数)，也可传入
    单条链的一维数据。contour_length 与 span_x 使用相同的长度单位。
    从平均跨度首次降至轮廓长的 30% 开始拟合，同时估计平衡平台和
    松弛时间，拟合窗口延续到最后一帧。返回值与 time 使用相同的单位。
    """
    time = np.asarray(time, dtype=float)
    span_x = np.asarray(span_x, dtype=float)
    if span_x.ndim == 1:
        span_x = span_x[:, None]

    if time.ndim != 1 or span_x.ndim != 2 or span_x.shape[0] != time.size:
        raise ValueError("time 必须是一维数组，span_x 的第一维必须与 time 等长。")
    if time.size < 3 or not np.all(np.isfinite(time)) or np.any(np.diff(time) <= 0):
        raise ValueError("至少需要三个有限且严格递增的时间点。")
    if span_x.shape[1] == 0 or not np.all(np.isfinite(span_x)) or np.any(span_x < 0):
        raise ValueError("每帧至少需要一条链，且轴向跨度必须有限且非负。")
    if not np.isfinite(contour_length) or contour_length <= 0:
        raise ValueError("轮廓长必须有限且大于零。")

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
    elapsed_time = time[start:] - time[start]
    duration = elapsed_time[-1]
    scaled_time = elapsed_time / duration
    scaled_mean_squared_span = mean_squared_span / mean_squared_span[0]

    def decay(t, equilibrium, tau):
        return equilibrium + (1.0 - equilibrium) * np.exp(-t / tau)

    (equilibrium, scaled_tau), _ = curve_fit(
        decay,
        scaled_time,
        scaled_mean_squared_span,
        p0=(min(scaled_mean_squared_span[-1], 0.9), 1.0 / 3.0),
        bounds=((0.0, np.finfo(float).eps), (1.0, np.inf)),
        gtol=1e-12,
    )
    if np.isclose(decay(1.0, equilibrium, scaled_tau), 1.0, rtol=0.0, atol=1e-8):
        raise ValueError("拟合曲线近似水平，无法确定松弛时间。")
    return float(scaled_tau * duration)

