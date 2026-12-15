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
from .environment import ANGSTROM_PER_UM, STEPS_PER_TAU, Chain, evaluate, save_results


@dataclass
class Task:
    """定义任务目标和仿真参数。"""
    center_um: tuple = (0., 0.)    # 目标质心位置（μm）
    target: float = 0.50           # 目标 x 跨度 / 轮廓长度
    duration_tau: float = 2.       # 固定仿真时长（τ）
    period_steps: int = 4321       # 每个控制段的积分步数
    wi_max: float = 20.            # 允许施加的最大 Wi

    def __post_init__(self):
        if np.shape(self.center_um) != (2,) or not np.isfinite(self.center_um).all():
            raise ValueError("需要二维目标质心坐标。")
        if not 0 < self.target < 1:
            raise ValueError("目标跨度比例须在 (0, 1) 内。")
        if not math.isfinite(self.duration_tau) or self.duration_tau <= 0:
            raise ValueError("仿真时长须为正的有限数。")
        if type(self.period_steps) is not int or self.period_steps < 1 or not 0.01 <= self.wi_max < STEPS_PER_TAU:
            raise ValueError("请检查每段步数和 Wi 上限。")


def run(chain, task, query=None, log=None):
    """ 观测 → 调节流场 → 推进一段仿真，直到达到duration_tau """
    stop_step = chain.step + math.ceil(task.duration_tau * STEPS_PER_TAU)
    observation = chain.observe()
    rows = [record(chain.step, np.array([observation]), task)]
    if log:
        log(rows[0])
    messages = [{"role": "system", "content": PROMPT + json.dumps(asdict(task))}] if query else []
    remaining = 0

    while chain.step < stop_step:
        steps = min(task.period_steps, stop_step - chain.step)
        flow = feedback(observation, task, steps)
        if query and remaining == 0:
            flow, remaining = ask_model(query, messages, rows[-1], flow, task, steps)
        trace = chain.advance(flow, steps)
        observation = trace[-1]
        row = record(chain.step, trace, task, *flow)
        rows.append(row)
        if log:
            log(row)
        if query:
            remaining -= 1
    return rows


def limits(x, task):
    # 驻点默认可偏离目标 10 μm。x 是发散轴，必要时允许驻点越过质心。
    half = np.array([max(10., 2 * abs(x - task.center_um[0])), 10.])
    return task.center_um - half, task.center_um + half


def feedback(observation, task, steps):
    """跨度决定应变率，质心偏差决定驻点。返回 Wi、驻点 x 和 y（μm）。"""
    x, y, span = observation
    # 直接跟踪目标跨度。达到或超过目标时用最小 Wi，让链自行松弛。
    error = math.log(task.target / max(span, 1e-12))
    wi = np.clip(0.60 * error * STEPS_PER_TAU / steps, 0.01, task.wi_max)

    # 反解离散质心方程，目标是在下一段消除 90% 的位置误差。
    xy = np.array([x, y])
    growth = np.expm1(steps * np.log1p(np.array([wi, -wi]) / STEPS_PER_TAU))
    sx, sy = np.clip(xy + 0.90 * (xy - task.center_um) / growth, *limits(x, task))
    return wi, sx, sy


PROMPT = """在固定时长内跟踪目标质心 center_um 和 x 向跨度比例 target，尽量降低两者的全程均方根误差。
坐标单位 μm，时间单位 τ。每次返回一个 JSON 动作。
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


def record(step, trace, task, wi=None, sx=None, sy=None):
    """保留段末观测和段内统计量。初态只作记录，不计入误差。"""
    x, y, span = trace[-1]
    low, high = trace.min(axis=0), trace.max(axis=0)
    position_sse = np.sum((trace[:, :2] - task.center_um) ** 2) if wi is not None else 0.
    span_sse = np.sum((trace[:, 2] - task.target) ** 2) if wi is not None else 0.
    return dict(step=step, time_tau=step / STEPS_PER_TAU, time_ms=step * p.DT * 1e-9,
                x_um=x, y_um=y, span_frac=span, span_um=span * p.LC / ANGSTROM_PER_UM,
                x_min_um=low[0], x_max_um=high[0], y_min_um=low[1], y_max_um=high[1],
                span_min=low[2], span_max=high[2],
                position_sse_um2=position_sse, span_sse=span_sse,
                wi=wi, sx_um=sx, sy_um=sy, rate_s_inv=wi * 1e12 / p.TAU if wi else None)


def main():
    cli = argparse.ArgumentParser(prog="python -m src_ControlAgent", description=__doc__)
    cli.add_argument("--center-um", nargs=2, type=float, default=Task.center_um, help="目标质心 x y（μm）")
    cli.add_argument("--initial-um", nargs=2, type=float, default=(3., -2.), help="初始质心 x y（μm）")
    cli.add_argument("--target", type=float, default=Task.target, help="目标 x 跨度占轮廓长度的比例")
    cli.add_argument("--duration-tau", type=float, default=Task.duration_tau, help="仿真时长，默认 2τ")
    cli.add_argument("--period-steps", type=int, default=Task.period_steps, help="每段积分步数")
    cli.add_argument("--wi-max", type=float, default=Task.wi_max, help="允许施加的最大 Wi")
    cli.add_argument("--seed", type=int, default=p.RANDOM_SEED)
    cli.add_argument("--model", help="可选 DeepSeek 模型名，默认本地反馈")
    cli.add_argument("--out", type=Path)
    args = cli.parse_args()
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
    metrics = evaluate(rows)
    save_results(out, rows, task, args, initial, chain.r, metrics)
    print(f"质心位置 RMSE = {metrics['position_rmse_um']:.6g} μm，"
          f"跨度比例 RMSE = {metrics['span_rmse'] * 100:.6g} 个百分点")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
