""" 让 Agent 用平面拉伸流控制单链 位置和伸展量 """

import argparse
import csv
from dataclasses import asdict, dataclass, fields
from datetime import datetime
import json
import math
from pathlib import Path

import numpy as np

from module_env import parameters as p
from .environment import Chain, HoldWindow, STEPS_PER_TAU, save_results


@dataclass
class Task:
    view_um: tuple = (20., 20.)
    center_um: tuple = (0., 0.)
    target: float = 0.50        # x 跨度 / 轮廓长
    tolerance: float = 0.03
    margin: float = 0.005       # 短暂越界时的额外容差
    min_in_band: float = 0.99
    hold_tau: float = 1.
    max_tau: float = 2.
    period_steps: int = 4321
    wi_max: float = 20.

    def __post_init__(self):
        if not (0 < self.target < 1 and 0 < self.tolerance < 1 and min(self.view_um) > 0):
            raise ValueError("视野须为正，跨度目标和容差须在 (0, 1) 内。")
        if not (0 <= self.margin < 1 and 0 < self.min_in_band <= 1 and 0 < self.hold_tau <= self.max_tau):
            raise ValueError("请检查额外容差、时间占比与保持时长。")
        if self.period_steps < 1 or not 0.01 <= self.wi_max < STEPS_PER_TAU:
            raise ValueError("请检查每段步数和 Wi 上限。")
        self.hold_steps = math.ceil(self.hold_tau * STEPS_PER_TAU)
        self.allowed_steps = self.hold_steps - math.ceil(self.hold_steps * self.min_in_band)


def run(chain, task, query=None, log=None):
    """观测 → 调节流场 → 推进一段 → 检查保持时间。默认直接使用本地反馈。"""
    limit = math.ceil(task.max_tau * STEPS_PER_TAU)
    window = HoldWindow(task)
    start = chain.observe()
    rows = [record(chain.step, np.array([start]), window)]
    if log:
        log(rows[0])
    messages = [{"role": "system", "content": PROMPT + json.dumps(asdict(task))}] if query else []
    remaining = 0

    while chain.step < limit and window.held < task.hold_steps:
        steps = min(task.period_steps, limit - chain.step, task.hold_steps - window.held)
        flow = feedback(start, task, steps)
        if query and remaining == 0:
            flow, remaining = ask_model(query, messages, rows[-1], flow, task, steps)
        wi, sx, sy = flow
        trace = chain.advance(flow, steps)
        window.update(np.vstack([start, trace]))
        start = trace[-1]
        row = record(chain.step, trace, window, wi, sx, sy)
        rows.append(row)
        if log:
            log(row)
        if query:
            remaining -= 1
    return rows


def limits(x, task):
    # x 是发散轴。靠近边缘时，驻点须能越过质心，才能产生指向中心的速度。
    half = np.array(task.view_um) / 2
    half[0] = max(half[0], 2 * abs(x - task.center_um[0]))
    return task.center_um - half, task.center_um + half


def feedback(observation, task, steps):
    """跨度决定应变率，质心偏差决定驻点。返回 Wi、驻点 x 和 y（μm）。"""
    x, y, span = observation
    # 只能沿 x 拉伸，靠近目标时提前减弱流场，给热涨落留出余量。
    switch = task.target - min(task.tolerance / 3, task.target * 0.02)
    error = math.log(switch / max(span, 1e-12))
    wi = np.clip(0.60 * error * STEPS_PER_TAU / steps, 0.01, task.wi_max)

    # 反解离散质心方程，目标是在下一段消除 90% 的位置误差。
    xy = np.array([x, y])
    growth = np.expm1(steps * np.log1p(np.array([wi, -wi]) / STEPS_PER_TAU))
    sx, sy = np.clip(xy + 0.90 * (xy - task.center_um) / growth, *limits(x, task))
    return wi, sx, sy


PROMPT = """控制单链质心与 x 向跨度比例。坐标单位 μm，时间单位 τ。每次返回一个 JSON 动作。
{"tool":"set_flow","args":{"wi":2,"sx_um":0,"sy_um":0}} 指定一段正向拉伸流，Wi 下限为 0.01。
{"tool":"feedback","args":{"periods":50}} 使用本地反馈 1 到 100 段，每段重新观测。
recommended 为建议的 [Wi, sx_um, sy_um]，任务参数如下。"""


def ask_model(query, messages, observation, suggested, task, steps):
    lo, hi = limits(observation["x_um"], task)
    state = dict(observation=observation, recommended=suggested, steps=steps,
                 min_um=lo.tolist(), max_um=hi.tolist())
    del messages[1:-8]  # 只保留任务与最近四次交互
    messages.append({"role": "user", "content": json.dumps(state)})
    for _ in range(3):
        reply = query(messages)
        messages.append({"role": "assistant", "content": reply})
        try:
            action = json.loads(reply)
            args = action["args"]
            if action["tool"] == "feedback":
                n = args["periods"]
                if type(n) is int and 1 <= n <= 100:
                    return suggested, n
            if action["tool"] == "set_flow":
                wi, x, y = args["wi"], args["sx_um"], args["sy_um"]
                if (all(type(v) in (int, float) for v in (wi, x, y)) and 0.01 <= wi <= task.wi_max
                        and lo[0] <= x <= hi[0] and lo[1] <= y <= hi[1]):
                    return (wi, x, y), 1
        except (ValueError, KeyError, TypeError):
            pass
        messages.append({"role": "user", "content": '{"error":"请检查工具名、参数和取值范围。"}'})
    raise RuntimeError("连续三次无效动作，未推进本轮。")


def record(step, trace, window, wi=None, sx=None, sy=None):
    x, y, span = trace[-1]
    low, high = trace.min(axis=0), trace.max(axis=0)
    return dict(step=step, time_tau=step / STEPS_PER_TAU, time_ms=step * p.DT * 1e-9,
                x_um=x, y_um=y, span_frac=span, span_um=span * p.LC / 1e4,
                x_min_um=low[0], x_max_um=high[0], y_min_um=low[1], y_max_um=high[1],
                span_min=low[2], span_max=high[2], held_steps=window.held,
                outside_steps_upper=window.outside, wi=wi, sx_um=sx, sy_um=sy,
                rate_s_inv=wi * 1e12 / p.TAU if wi else None)


def main():
    cli = argparse.ArgumentParser(prog="python -m src_ControlAgent", description=__doc__)
    cli.add_argument("--view-um", nargs=2, type=float, default=Task.view_um)
    cli.add_argument("--center-um", nargs=2, type=float, default=Task.center_um)
    cli.add_argument("--initial-um", nargs=2, type=float, default=(3., -2.))
    for name in ("target", "tolerance", "margin", "min_in_band", "hold_tau", "wi_max"):
        cli.add_argument("--" + name.replace("_", "-"), type=float, default=getattr(Task, name))
    cli.add_argument("--period-steps", type=int, default=Task.period_steps)
    cli.add_argument("--max-tau", type=float, help="默认比保持时间多 1τ")
    cli.add_argument("--seed", type=int, default=p.RANDOM_SEED)
    cli.add_argument("--model", help="可选 DeepSeek 模型名，默认本地反馈")
    cli.add_argument("--out", type=Path)
    args = cli.parse_args()
    if args.max_tau is None:
        args.max_tau = args.hold_tau + 1
    task = Task(**{f.name: getattr(args, f.name) for f in fields(Task)})
    query = None
    if args.model:
        from API import deepseek_model
        query = deepseek_model(args.model)

    chain = Chain(args.seed, args.initial_um)
    initial = chain.r.copy()
    out = args.out or Path(__file__).parent / "results" / datetime.now().strftime("%Y%m%d_%H%M%S_%f")
    out.mkdir(parents=True, exist_ok=False)
    print(f"保存到 {out}", flush=True)
    with (out / "trajectory.csv").open("w", newline="", encoding="utf-8") as file:
        writer = csv.writer(file)

        def log(row):
            if row["step"] == 0:
                writer.writerow(row.keys())
            writer.writerow(row.values())
            file.flush()
            if row["step"] % (10 * task.period_steps) == 0:
                print(f't={row["time_tau"]:.5f} τ  Lx/Lc={row["span_frac"]:.3%}', flush=True)

        rows = run(chain, task, query, log)
    success = save_results(out, rows, task, args, initial, chain.r)
    print("达标" if success else "用完仿真时间，未达标")
    return 0 if success else 2


if __name__ == "__main__":
    raise SystemExit(main())
