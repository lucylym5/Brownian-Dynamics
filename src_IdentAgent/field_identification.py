"""从四臂通道的 frames.jsonl 辨识 DNA 质心的平面有效漂移，长度 μm，时间 s。"""

import json
from contextlib import contextmanager
from io import TextIOWrapper
from itertools import groupby
from math import ceil
from pathlib import Path
from zipfile import ZipFile

import numpy as np
from scipy.optimize import curve_fit

from module_env import integration, parameters as p


PORTS = ("meas_vt", "meas_vb", "meas_vl", "meas_vr")
BASIS = ("1", "x", "y", "xx", "xy", "yy", "xxx", "xxy", "xyy", "yyy")


# 1. 读取实验轨迹，用当帧实测电压和相邻帧位移做拟合。
def validate_terms(terms):
    """按左右差、上下差、两组均值差指定三个模式各自的空间基底。"""
    if not isinstance(terms, list) or len(terms) != 3:
        raise ValueError("terms 必须由三个非空列表组成。")
    for group in terms:
        if not isinstance(group, list) or not group:
            raise ValueError("每个电压模式都需要一个非空基底列表。")
        if any(not isinstance(term, str) or term not in BASIS for term in group):
            raise ValueError(f"基底只能选自 {BASIS}。")
        if len(set(group)) != len(group):
            raise ValueError("同一模式内的基底不能重复。")
    return terms


@contextmanager
def frame_stream(path, run):
    """直接打开外层 ZIP 的帧表，避免把内层副本统计两遍。"""
    path = Path(path)
    if path.suffix.lower() == ".zip":
        with ZipFile(path) as z:
            choices = [s for s in z.namelist() if s.endswith("/frames.jsonl")]
            selected = [s for s in choices if run is None or s.split("/")[-2] == run]
            if len(selected) != 1:
                raise ValueError(f"请用 --run 指定一个实验目录，可选 {choices}")
            with z.open(selected[0]) as data, TextIOWrapper(data, encoding="utf-8-sig") as stream:
                yield stream, selected[0].split("/")[-2]
    else:
        if run is not None:
            raise ValueError("--run 只用于选择 ZIP 内的实验。")
        with path.open(encoding="utf-8-sig") as stream:
            yield stream, path.resolve().parent.name


def read_tracks(path, *, run=None, frame_seconds=None):
    """按实验段筛选。列为时间(ms)、质心 xy、实测四电压和 xy 跨度(μm)。"""
    if frame_seconds is not None and (not np.isfinite(frame_seconds) or frame_seconds <= 0):
        raise ValueError("帧间隔必须为正的有限秒数。")
    tracks = []
    frame_count = missing_intensity = 0
    columns = ("cent_x_um", "cent_y_um", *PORTS, "proj_x_um", "proj_y_um")
    seen = set()
    with frame_stream(path, run) as (stream, source):
        rows = (json.loads(line) for line in stream if line.strip())
        for key, segment in groupby(rows, key=lambda row: (row["run_id"], row["segment_id"])):
            frames = list(segment)
            frame_count += len(frames)
            if "time_ms" not in frames[0] and frame_seconds is None:
                raise ValueError("缺少 time_ms，请先确认实验帧间隔再传 --frame-seconds。")
            missing_intensity += sum("intensity" not in row for row in frames)
            if len(frames) < 50:
                continue
            if key in seen:
                raise ValueError("同一实验段分散在文件多处，请先按实验段和帧号排序。")
            seen.add(key)
            if any(b["labview_frame"] != a["labview_frame"] + 1 for a, b in zip(frames, frames[1:])):
                continue
            if any("intensity" in row and not row["intensity"] >= 80000 for row in frames):
                continue
            if "time_ms" in frames[0]:
                times = np.array([row["time_ms"] for row in frames], dtype=float)
                if frame_seconds is not None and not np.allclose(np.diff(times), 1000 * frame_seconds):
                    raise ValueError("指定帧间隔与 time_ms 不一致。")
            else:
                times = np.arange(len(frames)) * (1000 * frame_seconds)
            data = np.column_stack((times, np.array([[row[k] for k in columns] for row in frames], dtype=float)))
            if (data[:, 7:9] <= 0).any():
                continue
            # 实验说明中的 800 × 500 视窗，0.217 μm/像素，原点位于中心。
            x, y = data[:, 1], data[:, 2]
            if not np.isfinite(data).all() or np.any(np.abs(x * y) > 400):
                continue
            if np.any(np.abs(x) > 400 * 0.217) or np.any(np.abs(y) > 250 * 0.217):
                continue
            if np.any(np.diff(data[:, 0]) <= 0):
                raise ValueError("同一实验段内的 time_ms 应严格递增。")
            tracks.append(data)
    if len(tracks) < 5:
        raise ValueError("筛选后不足 5 条连续轨迹，无法按整段划分训练、验证、测试集。")
    return tracks, {"source": source, "raw_frames": frame_count, "frames_without_intensity": missing_intensity,
                    "kept_frames": sum(map(len, tracks)), "kept_tracks": len(tracks)}


def voltage_modes(voltage):
    """共同电位平移不影响漂移。三个模式分别为左右差、上下差、两组均值差。"""
    vt, vb, vl, vr = np.moveaxis(np.asarray(voltage, dtype=float), -1, 0)
    return np.stack((vl - vr, vb - vt, (vt + vb - vl - vr) / 2), axis=-1)


def spatial_terms(xy, degree):
    """按 BASIS 的顺序生成从常数到指定次数的空间多项式。"""
    x, y = xy[..., 0], xy[..., 1]
    terms = [np.ones_like(x), x, y]
    if degree >= 2:
        terms.extend([x*x, x*y, y*y])
    if degree == 3:
        terms.extend([x**3, x*x*y, x*y*y, y**3])
    return np.stack(terms, axis=-1)


class VelocityField:
    """实验场用 μm、s。传给 beadrod_step 时使用 bd_velocity，单位为 Å、ps。"""

    def __init__(self, degree, coefficients, *, scales=None, frame_seconds=None):
        self.degree = degree
        self.coefficients = np.asarray(coefficients, dtype=float)
        self.length_ratio = 1.0 if scales is None else float(scales["length_ratio"])
        self.time_ratio = 1.0 if scales is None else float(scales["time_ratio"])
        self.frame_seconds = frame_seconds
        for scale in (self.length_ratio, self.time_ratio, 1 if frame_seconds is None else frame_seconds):
            if not np.isfinite(scale) or scale <= 0:
                raise ValueError("实验/模拟尺度比和帧间隔须为正的有限数。")
        if degree not in (1, 2, 3) or self.coefficients.shape != (3, (degree+1)*(degree+2)//2, 2):
            raise ValueError("速度场系数的维数和多项式阶数不符。")
        if not np.isfinite(self.coefficients).all():
            raise ValueError("速度场系数必须有限。")

    @classmethod
    def load(cls, path):
        """禁止将按跨帧电压训练的旧系数直接用于当帧回放。"""
        model = json.loads(Path(path).read_text(encoding="utf-8-sig"))
        if np.any(np.asarray(model.get("previous_weight", 0), dtype=float) != 0):
            raise ValueError("该旧模型使用跨帧电压，请重新用当帧 meas 拟合。")
        if tuple(model.get("ports", PORTS)) != PORTS or model.get("voltage_input", "meas[i]") != "meas[i]":
            raise ValueError("模型输入与当帧四端 meas 电压不符。")
        return cls(model["degree"], model["coefficients"],
                   scales=model.get("scales"), frame_seconds=model.get("frame_seconds"))

    def bd_velocity(self, r: np.ndarray, voltage: np.ndarray) -> np.ndarray:
        """从模拟坐标 Å 换到实验坐标 μm，求速度后从实验 μm/s 换回模拟 Å/ps。"""
        xyz_um = np.asarray(r) / 1e4 * self.length_ratio
        return self(xyz_um, voltage) * (self.time_ratio / self.length_ratio) * 1e-8

    def __call__(self, xyz_um, voltage):
        """用单帧的四端电压求速度。实验回放中输入第 i 帧的 meas。"""
        points = np.asarray(xyz_um, dtype=float)
        modes = voltage_modes(voltage)
        weights = np.einsum("i,ijk->jk", modes, self.coefficients)
        velocity = np.zeros_like(points)
        velocity[..., :2] = spatial_terms(points, self.degree) @ weights
        return velocity


class TrackSamples:
    """段内第 i 帧位置和 meas[i] 对应 r[i+1] - r[i]，每段 n 帧提供 n-1 对样本。"""

    def __init__(self, tracks):
        self.xy = np.concatenate([r[:-1, 1:3] for r in tracks])
        self.delta = np.concatenate([np.diff(r[:, 1:3], axis=0) for r in tracks])
        self.dt = np.concatenate([np.diff(r[:, 0]) for r in tracks]) / 1000
        self.current = voltage_modes(np.concatenate([r[:-1, 3:7] for r in tracks]))

    def fit_terms(self, terms, *, scales=None, frame_seconds=None):
        """在当帧电压约定下只拟合所选空间项的系数。"""
        validate_terms(terms)
        columns = [(i, BASIS.index(term)) for i, group in enumerate(terms) for term in group]
        degree = max(1, max(len(term) for group in terms for term in group))
        spatial = spatial_terms(self.xy, degree)
        # 每列 = 电压模式 × 空间基底。位移噪声的标准差正比于 √Δt。
        design = np.column_stack([self.current[:, i] * spatial[:, j] for i, j in columns])
        root_dt = np.sqrt(self.dt[:, None])
        design *= root_dt
        scale = np.linalg.norm(design, axis=0)
        if np.any(scale == 0) or len(design) < len(columns) or np.linalg.cond(design / scale) > 1e8:
            raise ValueError("位置或电压变化不足，无法可靠辨识。")
        fit = np.linalg.lstsq(design / scale, self.delta / root_dt, rcond=None)[0]
        coeff = np.zeros((3, spatial.shape[1], 2))
        for (i, j), weight in zip(columns, fit / scale[:, None]):
            coeff[i, j] = weight
        return VelocityField(degree, coeff, scales=scales, frame_seconds=frame_seconds)

    def residual(self, field):
        """每帧实测位移减预测位移，返回 (N, 2)，单位 μm。"""
        terms = spatial_terms(self.xy, field.degree)
        velocity = np.einsum("ni,nj,ijk->nk", self.current, terms, field.coefficients)
        return self.delta - self.dt[:, None] * velocity

    def displacement_rmse(self, field):
        return float(np.sqrt(np.mean(np.sum(self.residual(field)**2, axis=1))))


def split_tracks(tracks):
    first, second = 3 * len(tracks) // 5, 4 * len(tracks) // 5
    return tracks[:first], tracks[first:second], tracks[second:]


# 2. 训练段与模拟初态的长度比、时间比。两个比例均为实验值除以模拟值。
def _fit_axis(times, acf, axis):
    def decay(t, amplitude, tau):
        return amplitude * np.exp(-t / tau)

    error = f"{axis} 向跨度平方的相关时间无法辨识，请显式指定 tau_exp_s。"
    if np.max(acf) <= 0 or np.ptp(acf) == 0:
        raise ValueError(error)
    try:
        (amp, tau), cov = curve_fit(
            decay, times, acf, p0=(np.max(acf), 1.0),
            bounds=([0.0, np.finfo(float).eps], np.inf),
        )
    except RuntimeError as exc:
        raise ValueError(error) from exc
    residual = acf - decay(times, amp, tau)
    r2 = 1 - np.sum(residual**2) / np.sum((acf - acf.mean())**2)
    # 避免把近乎常数或噪声主导的相关曲线当作可分辨的指数衰减。
    if r2 <= 0 or not np.isfinite(cov).all() or cov[1, 1] >= tau**2:
        raise ValueError(error)
    return dict(tau_s=float(tau), amplitude=float(amp), r2=float(r2),
                rmse=float(np.sqrt(np.mean(residual**2))))


def _correlation_time(tracks):
    intervals = np.concatenate([np.diff(r[:, 0]) for r in tracks]) / 1000
    if (not intervals.size or not np.isfinite(intervals).all()
            or np.any(intervals <= 0) or not np.allclose(intervals, intervals[0])):
        raise ValueError("估算相关时间需要各训练段内等间隔采样、帧间隔相同。")
    dt = float(intervals[0])
    lags = np.arange(max(1, int(np.ceil(0.1 / dt - 1e-9))),
                     min(max(map(len, tracks)), int(np.floor(2.0 / dt + 1e-9)) + 1))
    if len(lags) < 3:
        raise ValueError("0.1–2 s 内有效滞后点不足 3 个，请显式指定 tau_exp_s。")

    # 每段独立去均值，按同一段内有效帧对数汇总，禁止跨段配对。
    segments = [r[:, 7:9] ** 2 for r in tracks]
    centered = np.concatenate([s - s.mean(axis=0) for s in segments])
    variance = np.mean(centered**2, axis=0)
    if np.any(variance <= np.finfo(float).eps * np.mean(np.concatenate(segments)**2, axis=0)):
        raise ValueError("段内跨度平方无可分辨的变化，请显式指定 tau_exp_s。")
    ids = np.repeat(np.arange(len(tracks)), list(map(len, tracks)))
    acf = []
    for lag in lags:
        same = ids[lag:] == ids[:-lag]
        acf.append((centered[lag:] * centered[:-lag])[same].mean(axis=0) / variance)
    times = dt * lags
    axes = {axis: _fit_axis(times, values, axis) for axis, values in zip("xy", np.asarray(acf).T)}
    return (axes["x"]["tau_s"] + axes["y"]["tau_s"]) / 2, dict(
        axes=axes, window_s=[float(times[0]), float(times[-1])], frame_s=dt, lag_count=len(lags)
    )


def estimate_scales(tracks, bank_A, *, tau_exp_s=None, length_ratio=None):
    """训练段依次含时间(ms)、质心xy、四端实测电压、投影xy(μm)。初态库为 (K,N,3) Å。"""
    result = {}
    if length_ratio is None:
        spans = np.concatenate([r[:, 7:9] for r in tracks])
        sim = np.ptp(bank_A[:, :, :2], axis=1) / 1e4
        exp_mean = np.sqrt(spans[:, 0] * spans[:, 1]).mean()
        sim_mean = np.sqrt(sim[:, 0] * sim[:, 1]).mean()
        if sim_mean <= 0:
            raise ValueError("初态库平均跨度须为正。")
        length_ratio = exp_mean / sim_mean
        result.update(exp_mean_span_um=exp_mean, sim_mean_span_um=sim_mean,
                      length_method="训练帧与初态库的 sqrt(Lx Ly) 均值之比")
    else:
        result["length_method"] = "手动指定"

    if tau_exp_s is None:
        tau_exp_s, result["time_fit"] = _correlation_time(tracks)
        result["time_method"] = "驱动下段内跨度平方的相关时间，取两轴平均"
    else:
        result["time_method"] = "手动指定实验时间"
    if not (0 < length_ratio < np.inf and 0 < tau_exp_s < np.inf):
        raise ValueError("实验时间和长度比须为有限正数。")
    tau_sim_s = p.TAU * 1e-12
    return dict(result, length_ratio=length_ratio, tau_exp_s=tau_exp_s,
                tau_sim_s=tau_sim_s, time_ratio=tau_exp_s / tau_sim_s)


# 3. 用初始帧选择构象，逐帧施加实测电压，回放整条链。
def frame_plan(field):
    """不放大 BD 步长。整帧等分，恰好覆盖缩放后的帧时长。"""
    if field.frame_seconds is None:
        raise ValueError("回放需要实验帧间隔 frame_seconds。")
    interval_ps = field.frame_seconds * 1e12 / field.time_ratio
    steps = ceil(interval_ps / p.DT)
    return steps, interval_ps / steps


def advance_frame(r_A, field, voltage, rng):
    """实验帧 i → i+1 的全部微步使用同一个 meas[i]。单链形状 (N,3)。"""
    v = np.asarray(voltage, dtype=float)
    steps, dt = frame_plan(field)
    positions = np.asarray(r_A, dtype=float)[None]
    if positions.shape != (1, p.N, 3) or v.shape != (4,):
        raise ValueError("回放一帧需要单链坐标和四端实测电压。")
    for _ in range(steps):
        positions = integration.beadrod_step(
            positions, field.bd_velocity, v, p.KBT, p.ZETA, p.B, dt, p.MU, rng,
        )
    return positions[0]


def observed_um(r_A, length_ratio):
    """将模拟构象投影回实验单位，列为质心 x,y 和跨度 Lx,Ly。"""
    xy = r_A[..., :2] * (length_ratio / 1e4)
    return np.concatenate((xy.mean(axis=-2), np.ptp(xy, axis=-2)), axis=-1)


def load_bank(path):
    with np.load(path, allow_pickle=False) as f:
        bank = np.asarray(f["positions_A"], dtype=float)
    if bank.ndim != 3 or bank.shape[1:] != (p.N, 3) or not len(bank):
        raise ValueError("初态库维度与当前珠数不匹配。")
    if not np.allclose(np.linalg.norm(np.diff(bank, axis=1), axis=-1), p.B, atol=0, rtol=1e-6):
        raise ValueError("初态库与当前杆长不匹配。")
    return bank - bank.mean(axis=1, keepdims=True)


def make_windows(tracks, bank, length_ratio, count, horizon, replicas, seed):
    """每段至多抽一个窗口。只用起始帧的双轴跨度选近邻，旋转不改变杆长。"""
    rng = np.random.default_rng(seed)
    eligible = [i for i, track in enumerate(tracks) if len(track) >= horizon + 1]
    if not eligible or not 1 <= replicas <= len(bank):
        raise ValueError("可回放的实验段不足，或每段副本数超出初态库。")
    spans = observed_um(bank, length_ratio)[:, 2:]
    windows = []
    for index in rng.choice(eligible, min(count, len(eligible)), replace=False):
        track = tracks[index]
        start = int(rng.integers(0, len(track) - horizon))
        rows = track[start:start+horizon+1]
        target = rows[0, 7:9]
        direct = np.linalg.norm(np.log(spans / target), axis=1)
        rotated = np.linalg.norm(np.log(spans[:, ::-1] / target), axis=1)
        chosen = np.argsort(np.minimum(direct, rotated))[:replicas]
        initial = bank[chosen].copy()
        swap = rotated[chosen] < direct[chosen]
        initial[swap, :, :2] = initial[swap, :, 1::-1] * [-1, 1]
        initial[:, :, :2] += rows[0, 1:3] * (1e4 / length_ratio)
        windows.append((int(index), start, rows, initial))
    return windows


def replay_window(field, rows, initial, seed):
    """首帧之后开环推进，只读电压，不将后续实验坐标写回链。"""
    rng = np.random.default_rng(seed)
    r = initial
    path = [observed_um(r, field.length_ratio)]
    for row in rows[:-1]:
        r = advance_frame(r, field, row[3:7], rng)
        path.append(observed_um(r, field.length_ratio))
    return np.array(path)
