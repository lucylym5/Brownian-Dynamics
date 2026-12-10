import numpy as np
from scipy.optimize import curve_fit


def obervables(r):

    relative = r - r.mean(axis=1, keepdims=True)           # 珠子相对质心的位置向量

    rg2 = np.mean(np.sum(relative**2, axis=-1), axis=1)

    end_to_end = r[:, -1, :] - r[:, 0, :]
    end2 = np.sum(end_to_end**2, axis=-1)

    span_x = np.ptp(r[:, :, 0], axis=1)                    # x方向伸展量

    return rg2, end2, span_x


def fit_relaxation_time(time, r, contour_length):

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

