"""流场、单链积分与保持判据。对外用 μm，只有积分器内部使用 Å、ps。"""

from collections import deque
from dataclasses import asdict
import json
from pathlib import Path

import numpy as np

from module_env import beadrod_chain, integration, parameters as p

BANK = Path(__file__).resolve().parents[1] / "initial_state.npz"
STEPS_PER_TAU = p.TAU / p.DT
ROD_UM = p.B / 1e4


def planar_velocity(r, flow):
    """驻点为 (sx, sy)，x 拉伸、y 压缩。返回每颗珠子的速度，单位 Å/ps。"""
    wi, sx, sy = flow
    # 按杆长折算到 Å，沿用原来的换算次序以便按随机种子复现。
    offset = r - [sx / ROD_UM * p.B, sy / ROD_UM * p.B, 0]
    return offset * (wi / p.TAU) * [1, -1, 0]


class Chain:
    def __init__(self, seed, initial_um):
        if np.shape(initial_um) != (2,) or not np.isfinite(initial_um).all():
            raise ValueError("需要二维质心坐标。")
        self.rng = np.random.default_rng(seed)
        self.r = beadrod_chain.initialize_chain(
            1, p.N, p.B, path=BANK, switch_read=1, rng=self.rng,
        )[0]
        # 只在起始时平移一次，此后质心随流场与布朗运动演化。
        if self.r.shape != (p.N, 3) or not np.allclose(np.linalg.norm(np.diff(self.r, axis=0), axis=1), p.B):
            raise ValueError("初态与 module_env 的链长或杆长不符。")
        self.r -= self.r.mean(axis=0)
        self.r[:, :2] += np.asarray(initial_um) / ROD_UM * p.B
        self.step = 0

    def observe(self):
        x, y = self.r[:, :2].mean(axis=0) / p.B * ROD_UM
        return x, y, np.ptp(self.r[:, 0]) / p.LC

    def advance(self, flow, steps):
        """一段内保持流场不变。逐步记录质心和跨度，以免漏掉两次观测间的越界。"""
        if (type(steps) != int or steps < 1 or len(flow) != 3
                or not np.isfinite(flow).all() or not 0 < flow[0] < STEPS_PER_TAU):
            raise ValueError("需要正整数步数、正 Wi 和二维驻点。")
        trace = np.empty((steps, 3))
        for i in range(steps):
            self.r = integration.beadrod_step(
                self.r[None], planar_velocity, flow, p.KBT, p.ZETA, p.B, p.DT, p.MU, self.rng,
            )[0]
            trace[i] = self.observe()
        self.step += steps
        return trace


class HoldWindow:
    """记录连续的控制段。一次轻微偏离按整段扣时，超出预算时移走最早的偏离。"""

    def __init__(self, task):
        self.task = task
        self.periods = deque()
        self.held = self.outside = 0

    def update(self, trace):
        task = self.task
        xy, span = trace[:, :2], trace[:, 2]
        in_view = (np.abs(xy - task.center_um) <= np.array(task.view_um) / 2).all()
        low, high = task.target - task.tolerance, task.target + task.tolerance
        if not in_view or span.min() < low - task.margin or span.max() > high + task.margin:
            self.periods.clear()
            self.held = self.outside = 0
            return

        steps = len(trace) - 1  # 第一行是段首观测
        missed = 0 if low <= span.min() and span.max() <= high else steps
        self.periods.append((steps, missed))
        self.held += steps
        self.outside += missed
        while self.periods and (self.outside > task.allowed_steps or self.periods[0][1]):
            length, lost = self.periods.popleft()
            self.held -= length
            self.outside -= lost


def longest_hold(rows):
    """汇总最长保持窗口的逐步极值，包含起点。"""
    end = max(range(len(rows)), key=lambda i: rows[i]["held_steps"])
    steps = rows[end]["held_steps"]
    if not steps:
        return None
    start = next(i for i, row in enumerate(rows) if row["step"] == rows[end]["step"] - steps)
    periods = rows[start + 1:end + 1]

    def bounds(key, low, high):
        return [min(rows[start][key], min(row[low] for row in periods)),
                max(rows[start][key], max(row[high] for row in periods))]

    outside = rows[end]["outside_steps_upper"]
    return dict(start_tau=rows[start]["time_tau"], end_tau=rows[end]["time_tau"],
                steps=steps, duration_ms=steps * p.DT * 1e-9,
                periods=len(periods), outside_steps_upper=outside, in_band_lower=1 - outside / steps,
                x_um=bounds("x_um", "x_min_um", "x_max_um"),
                y_um=bounds("y_um", "y_min_um", "y_max_um"),
                span_frac=bounds("span_frac", "span_min", "span_max"),
                mean_at_period_ends=float(np.mean([row["span_frac"] for row in periods])))


def save_results(out, rows, task, args, initial, final):
    """保存统计、首末构象和四条时间曲线。"""
    import matplotlib.pyplot as plt

    hold = longest_hold(rows)
    best = hold["steps"] if hold else 0
    success = best >= task.hold_steps
    summary = dict(task=asdict(task), seed=args.seed, initial_um=args.initial_um,
                   model=args.model or "offline", integrator="module_env.integration.beadrod_step",
                   N=p.N, B_um=p.B / 1e4, Lc_um=p.LC / 1e4, dt_ps=p.DT, tau_ps=p.TAU,
                   success=success, longest_tau=best / STEPS_PER_TAU, longest_hold=hold, final=rows[-1])
    (out / "summary.json").write_text(json.dumps(summary, indent=2, allow_nan=False), encoding="utf-8")
    np.savez_compressed(out / "chain.npz", initial_A=initial, final_A=final)

    t = [r["time_tau"] for r in rows]
    fig, (span, pos, rate, point) = plt.subplots(4, 1, sharex=True, figsize=(9, 8), layout="constrained")
    span.axhspan(task.target - task.tolerance, task.target + task.tolerance, alpha=.15, color="green")
    span.axhline(task.target, color="green", ls=":")
    span.fill_between(t, [r["span_min"] for r in rows], [r["span_max"] for r in rows], step="pre", alpha=.25)
    span.plot(t, [r["span_frac"] for r in rows], lw=1)
    rate.stairs([r["wi"] for r in rows[1:]], t, baseline=None)
    for i, axis in enumerate("xy"):
        pos.plot(t, [r[axis + "_um"] - task.center_um[i] for r in rows], label=axis)
        point.stairs([r["s" + axis + "_um"] for r in rows[1:]], t, label=axis, baseline=None)
    for ax, label in zip(fig.axes, ("Lx/Lc", "Center offset (μm)", "Wi", "Stagnation (μm)")):
        ax.set_ylabel(label)
        if hold:
            ax.axvline(hold["start_tau"], color="green", ls="--")
            ax.axvline(hold["end_tau"], color="green", ls="--")
    pos.legend(ncol=2)
    point.legend(ncol=2)
    point.set_xlabel("t / τ")
    fig.savefig(out / "control.png", dpi=160)
    plt.close(fig)
    return success
