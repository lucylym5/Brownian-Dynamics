from dataclasses import asdict
import json
from pathlib import Path

import numpy as np

from module_env import beadrod_chain, integration, parameters as p

INITIAL_STATES = Path(__file__).resolve().parents[1] / "initial_state.npz"
STEPS_PER_TAU = p.TAU / p.DT
ANGSTROM_PER_UM = 1e4

def extensional_flow(r, flow):
    wi, sx, sy = flow
    offset = r - [sx, sy, 0]
    return offset * (wi / p.TAU) * [1, -1, 0]     # unit:Å/ps

class Chain:
    def __init__(self, seed, initial_um):
        if np.shape(initial_um) != (2,) or not np.isfinite(initial_um).all():
            raise ValueError("需要二维质心坐标。")
        self.rng = np.random.default_rng(seed)
        # 链初始化，r.shape = (300, 3)
        self.r = beadrod_chain.initialize_chain(
            1, p.N, p.B,
            path = INITIAL_STATES, 
            switch_read = 1, 
            rng = self.rng,
        )[0]
        self.r -= self.r.mean(axis=0)
        self.r[:, :2] += np.asarray(initial_um) * ANGSTROM_PER_UM
        self.step = 0

    def observe(self):
        """ 返回质心 x, y（μm）和伸展比例 """
        x, y = self.r[:, :2].mean(axis=0) / ANGSTROM_PER_UM
        x_extension = np.ptp(self.r[:, 0]) / p.LC
        return x, y, x_extension

    def advance(self, flow, steps):
        """ 对高分子链进行指定步数的布朗动力学模拟，并记录每一步的观测结果 """
        wi, sx_um, sy_um = flow
        flow_A = (wi, sx_um * ANGSTROM_PER_UM, sy_um * ANGSTROM_PER_UM)
        
        trace = np.empty((steps, 3))    # 记录质心 (x, y) 和伸展比例
        for i in range(steps):
            self.r = integration.beadrod_step(
                self.r[None], 
                extensional_flow, 
                flow_A, 
                p.KBT, p.ZETA, p.B, 
                p.DT, p.MU, self.rng,
            )[0]
            trace[i] = self.observe()
            self.step += 1
        return trace


def evaluate(rows: list):
    """ 计算整次模拟的RMSE """
    steps = rows[-1]["step"] - rows[0]["step"]    # 总步数
    return dict(
        position_rmse_um = np.sqrt(sum(r["position_sse_um2"] for r in rows) / steps),
        span_rmse = np.sqrt(sum(r["span_sse"] for r in rows) / steps),
    )


def save_results(
        out: Path | str, 
        rows: list, 
        task,
        args, 
        initial, final: np.ndarray, 
        metrics: dict    # evaluate 的输出
    ):
    """保存全程误差、初末构象和控制曲线。"""
    import matplotlib.pyplot as plt

    # 整理并保存模拟摘要
    summary = dict(
            task=asdict(task),
            seed=args.seed, 
            initial_um=args.initial_um,
            model=args.model or "offline",
            integrator="module_env.integration.beadrod_step",
            N=p.N, 
            B_um=p.B / ANGSTROM_PER_UM, 
            Lc_um=p.LC / ANGSTROM_PER_UM,
            dt_ps=p.DT,
            tau_ps=p.TAU, 
            final=rows[-1],
            **metrics
        )
    (out / "summary.json").write_text(json.dumps(summary, indent=2, allow_nan=False), encoding="utf-8")
    np.savez_compressed(out / "chain.npz", initial_A=initial, final_A=final)

    # 绘制四张图：span-t, 质心位置偏差-t，Wi-t, 拉伸流驻点-t
    t = [r["time_tau"] for r in rows]
    fig, (span, pos, rate, point) = plt.subplots(
        4, 1, sharex=True, figsize=(9, 8), layout="constrained"
    )
    span.axhline(task.target, color="green", ls="--", label="Target")
    pos.axhline(0., color="green", ls="--")
    span.fill_between(t, [r["span_min"] for r in rows], [r["span_max"] for r in rows], step="pre", alpha=.25)
    span.plot(t, [r["span_frac"] for r in rows], lw=1)
    rate.stairs([r["wi"] for r in rows[1:]], t, baseline=None)
    for i, axis in enumerate("xy"):
        pos.plot(t, [r[axis + "_um"] - task.center_um[i] for r in rows], label=axis)
        point.stairs([r["s" + axis + "_um"] for r in rows[1:]], t, label=axis, baseline=None)
    for ax, label in zip(fig.axes, ("Lx/Lc", "Center offset (μm)", "Wi", "Stagnation (μm)")):
        ax.set_ylabel(label)
    span.legend()
    pos.legend(ncol=2)
    point.legend(ncol=2)
    point.set_xlabel("t / τ")
    fig.savefig(out / "control.png", dpi=160)
    plt.close(fig)
