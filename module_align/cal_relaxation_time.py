""" 从关流轨迹拟合松弛时间并保存拟合记录 """

import argparse
from datetime import datetime
from tempfile import TemporaryDirectory
from pathlib import Path
from uuid import uuid4

import numpy as np

from . import parameters as param
from .observables import fit_relaxation_time


def fit_relaxation_time(time, r, contour_length):
    """ 拟合关流后的均方轴向跨度 """
    time = np.asarray(time, dtype=float)
    r = np.asarray(r)
    span_x = np.ptp(r[:, :, 0], axis=1) 
    if span_x.ndim == 1:
        span_x = span_x[:, None]

    beads = r.shape[-2]
    chains = 1 if r.ndim == 3 else r.shape[1]
    tau = fit_relaxation_time(time_ps, r, (beads - 1) * param.B)

    rows = (
        ("quantity", "value"),
        ("N", beads),
        ("M", chains),
        ("B", param.B),
        ("KBT", param.KBT),
        ("ETA", param.ETA),
        ("tau", tau),
    )
    output_dir = param.RELAXATION_TIME_DIR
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
    parser.add_argument("trajectory", type=Path, help="含 time_ps 和 positions_A 的关流轨迹 .npz")
    args = parser.parse_args()
    with np.load(args.trajectory, allow_pickle=False) as trajectory:
        tau = fit_relaxation_time(trajectory["time_ps"], trajectory["positions"])
    print(f"tau = {tau:.17g} ps")


if __name__ == "__main__":
    main()
