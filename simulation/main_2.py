import argparse
from concurrent.futures import ProcessPoolExecutor
from datetime import datetime
import json
from math import ceil, isfinite
from pathlib import Path
import sys

import numpy as np

PROJECT_DIR = Path(__file__).resolve().parents[1]
if str(PROJECT_DIR) not in sys.path:
    sys.path.insert(0, str(PROJECT_DIR))

from module_align import beadrod_chain as bc, integration, parameters as p, tool


INITIAL_STATE = PROJECT_DIR / "initial_state.npz"
REFERENCE_FILE = "config_fast_mean_test.pkl"
REFERENCE_WI = 5.0
DEFAULT_CHAINS = 100
DEFAULT_FLOW_TIME_TAU_D = 5000
DEFAULT_WORKERS = 4
TARGET_BATCH_SIZE = 25


def reference_initial_state():
    """读入作者 fast 组共用的预平衡末态。"""
    with np.load(INITIAL_STATE, allow_pickle=False) as data:
        matched = data["source_file"] == REFERENCE_FILE
        reference_ids = np.unique(data["source_chain_id"][matched])
    if reference_ids.size != 1:
        raise ValueError(f"{INITIAL_STATE} 中的 {REFERENCE_FILE} 应对应一个共同初态。")

    chain_id = int(reference_ids[0])
    initial = bc.read_frame(INITIAL_STATE, chain_id)
    if initial.shape != (p.N, 3) or not np.isfinite(initial).all():
        raise ValueError(f"初态 {chain_id} 的坐标应为有限值，形状应为 ({p.N}, 3)。")
    lengths = np.linalg.norm(np.diff(initial, axis=0), axis=1)
    if not np.allclose(lengths, p.B, rtol=1e-6, atol=0):
        raise ValueError(f"初态 {chain_id} 的相邻珠间距与杆长 {p.B:g} Å 不一致。")
    return initial, chain_id, int(matched.sum())


def run_batch_chain(batch_id, batch_size, run_dir, initial, strain_rate, flow_steps):
    """从同一公开初态开始，独立采样一批开流拉伸轨迹。"""
    r = np.repeat(initial[None, :, :], batch_size, axis=0)
    rng = np.random.default_rng([batch_id, p.RANDOM_SEED])
    flow_gradient = p.velocity_gradient(strain_rate)

    batch_dir = run_dir / f"batch_{batch_id + 1:04d}"
    batch_dir.mkdir(exist_ok=False)
    config_log = batch_dir / "configuration.log"
    extension_log = batch_dir / "extension.tsv"
    tool.output_configuration_log(0, 0.0, r, config_log, extension_log)

    for step in range(1, flow_steps + 1):
        try:
            r = integration.beadrod_step(
                r=r,
                velocity_gradient=flow_gradient,
                kBT=p.KBT,
                gamma=p.ZETA,
                b=p.B,
                dt=p.DT,
                mu=p.MU,
                rng=rng,
            )
        except (RuntimeError, ValueError) as exc:
            raise RuntimeError(f"批次 {batch_id + 1} 在积分步 {step} 失败。") from exc

        if step % p.LOG_STEP == 0 or step == flow_steps:
            tool.output_configuration_log(step, step * p.DT, r, config_log, extension_log)
            print(f"[批次 {batch_id + 1}] 开流进度 {step}/{flow_steps}", flush=True)


def main(argv=None):
    full_flow_steps = round(p.TOTAL_TIME / p.DT)
    default_flow_steps = round(DEFAULT_FLOW_TIME_TAU_D * p.TAU_d / p.DT)
    parser = argparse.ArgumentParser(description="复现作者 fast 组初态的珠杆链拉伸模拟。")
    parser.add_argument("--chains", type=int, default=DEFAULT_CHAINS, help="轨迹总数，默认 %(default)s。")
    parser.add_argument(
        "--steps", type=int, default=default_flow_steps,
        help=f"开流积分步数，默认 {DEFAULT_FLOW_TIME_TAU_D} τ_d（%(default)s 步）。",
    )
    parser.add_argument(
        "--workers", type=int, default=DEFAULT_WORKERS, help="单节点并行进程数，默认 %(default)s。"
    )
    parser.add_argument(
        "--strain-rate-tau-d",
        type=float,
        help="无量纲应变率。默认用 2026 文献参考松弛时间换算 Wi=5。",
    )
    parser.add_argument(
        "--output-root", type=Path, default=PROJECT_DIR / "results", help="运行结果的父目录。"
    )
    args = parser.parse_args(argv)

    initial, initial_chain_id, reference_repeats = reference_initial_state()
    if not 1 <= args.chains <= reference_repeats:
        parser.error(f"--chains 必须在 1 至 {reference_repeats} 之间。")
    if not 1 <= args.steps <= full_flow_steps:
        parser.error(f"--steps 必须在 1 至 {full_flow_steps} 之间。")
    if args.workers < 1:
        parser.error("--workers 必须是正整数。")

    if args.strain_rate_tau_d is None:
        strain_rate = REFERENCE_WI / p.TAU
        rate_source = "Wi=5 with module_align.TAU, the 2026 reference relaxation time"
    else:
        if not isfinite(args.strain_rate_tau_d) or args.strain_rate_tau_d <= 0:
            parser.error("--strain-rate-tau-d 必须为有限正数。")
        strain_rate = args.strain_rate_tau_d / p.TAU_d
        rate_source = "command-line --strain-rate-tau-d"

    # 按可用进程数均分，单批链数最多为 TARGET_BATCH_SIZE。
    batch_count = max(min(args.workers, args.chains), ceil(args.chains / TARGET_BATCH_SIZE))
    batch_size, remainder = divmod(args.chains, batch_count)
    batch_sizes = [batch_size + (index < remainder) for index in range(batch_count)]
    workers = min(args.workers, batch_count)

    run_dir = args.output_root / datetime.now().strftime("beadrod_fast_%Y%m%d_%H%M%S_%f")
    run_dir.mkdir(parents=True, exist_ok=False)
    metadata = {
        "reference_file": REFERENCE_FILE,
        "reference_trajectory_count": reference_repeats,
        "reference_Wi": REFERENCE_WI,
        "initial_state_file": str(INITIAL_STATE),
        "initial_chain_id": initial_chain_id,
        "chains": args.chains,
        "beads_per_chain": p.N,
        "batch_sizes": batch_sizes,
        "workers": workers,
        "random_seed": p.RANDOM_SEED,
        "bond_length_A": p.B,
        "kBT_eV": p.KBT,
        "single_bead_drag_eV_ps_per_A2": p.ZETA,
        "contact_strength_eV_per_A": p.MU,
        "tau_d_ps": p.TAU_d,
        "dt_ps": p.DT,
        "flow_steps": args.steps,
        "flow_time_tau_d": args.steps * p.DT / p.TAU_d,
        "log_step": p.LOG_STEP,
        "strain_rate_per_ps": strain_rate,
        "strain_rate_tau_d": strain_rate * p.TAU_d,
        "strain_rate_source": rate_source,
    }
    (run_dir / "run_parameters.json").write_text(
        json.dumps(metadata, indent=2) + "\n", encoding="utf-8"
    )
    print(f"作者 fast 组初态编号 {initial_chain_id}，共模拟 {args.chains} 条链。", flush=True)
    print(f"进程数 {workers}，各批链数 {batch_sizes}，开流积分 {args.steps} 步。", flush=True)
    print(f"应变率 × τ_d = {strain_rate * p.TAU_d:.8g}（{rate_source}）", flush=True)
    print(f"结果目录 {run_dir}", flush=True)

    with ProcessPoolExecutor(max_workers=workers) as pool:
        jobs = [
            pool.submit(run_batch_chain, index, size, run_dir, initial, strain_rate, args.steps)
            for index, size in enumerate(batch_sizes)
        ]
        for job in jobs:
            job.result()

    print(f"计算完成，结果目录 {run_dir}")


if __name__ == "__main__":
    main()
