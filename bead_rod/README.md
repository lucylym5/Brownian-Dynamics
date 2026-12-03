# LAMMPS 珠杆链复现

目标是在 LAMMPS 中复现 Beatrice W. Soh 合著工作中的单链微观布朗动力学。当前已搭好论文工况、链拓扑、接触排斥和验证目录。可运行入口是三珠静态检查，300 珠的约束布朗积分与生产运行入口待实现。

| 路径 | 用途 |
| --- | --- |
| [`config/`](config) | 共用约化参数、SI 换算标尺与各篇论文的工况配置 |
| [`data/`](data) | LAMMPS 珠子、分子 ID、杆连接和初始坐标的数据文件 |
| [`lammps/`](lammps) | 接触排斥与静态检查输入，约束积分接口见 [`integrator/`](lammps/integrator/README.md) |
| [`validation/`](validation/README.md) | 从杆长、无流统计到恒流拉伸的验收口径 |
| `results/` | 后续保存每次运行的配置、日志和全珠轨迹，生成物由 Git 忽略 |

## 论文工况

- [`config/chen_soh_2024.in`](config/chen_soh_2024.in) 对应 Chen 等的 *Constructing Custom Thermodynamics Using Deep Learning*。恒流时长为 `10000 τd`，每 `10 τd` 保存一次全珠坐标。作者使用 610 条训练轨迹，并从三个指定初态各生成 500 条测试轨迹。原文将流场写为 `u = κr`。[期刊](https://doi.org/10.1038/s43588-023-00581-5) · [预印本 v3，Data preparation](https://arxiv.org/abs/2308.04119v3)
- [`config/zhu_soh_2026_uidd.in`](config/zhu_soh_2026_uidd.in) 对应 Zhu 等的 *Identifiable learning of dissipative dynamics*。恒流时长和全珠采样间隔与上项相同，工况应按期刊 Fig. 3 所用的 `10⁴ × ε̇τd` 标签反算。作者在所选流强下，从三个代表性初态各生成 500 条测试轨迹。[期刊及 Methods](https://doi.org/10.1038/s41467-026-76255-3)
- [`config/zhu_wang_soh_2026_transition.in`](config/zhu_wang_soh_2026_transition.in) 对应 Zhu、Wang 等的 *Hidden Phase Transition in Single-Polymer Stretching under Elongational Flow* v1。停滞点随瞬时质心，约化流强为 `ε̇τd = Wi / 4321`。Fig. 2 的示例 `Wi = 0.01, 0.66, 2.64` 与 S2.C 数据集的扫参范围分别记录，原始轨迹的输出间隔与时长按具体数据集核对。[预印本 S1.A](https://arxiv.org/html/2610.39575v1#S1.SS1) · [S2.C](https://arxiv.org/html/2610.39575v1#S2.SS3)

## 共用模型与单位

每条链由 300 个珠子和 299 根定长杆组成，珠径和杆长均为 `b = 10 nm`。链在三维空间运动，平面伸长流沿 `x` 拉伸、沿 `y` 压缩，`z` 仍有热运动。每珠采用 Stokes 阻力 `ζ = 3πηb`，忽略珠间流体动力学相互作用。对距离 `r < b` 的珠对施加大小为 `μ = 35 pN` 的径向排斥。[2024 模拟方法](https://arxiv.org/abs/2308.04119v3) · [2026 微观方程](https://arxiv.org/html/2610.39575v1#S1.SS1)

LAMMPS 采用 `units lj`。本模型以 `b` 为长度单位、`kBT` 为能量单位、`τd = b²ζ/(kBT)` 为时间单位。约化杆长、热能和单珠阻力系数均为 `1`，接触力为 `85 kBT/b`。积分步长为 `5e-4 τd`，无流预平衡为 `10000 τd`，共 2000 万步。[LAMMPS 参数](config/common.in) · [LAMMPS 单位文档](https://docs.lammps.org/stable/units.html) · [2026 S1.A](https://arxiv.org/html/2610.39575v1#S1.SS1)

`common.in` 中的 `bead_diameter_nm = 10` 和 `contact_force_pn = 35` 给出珠径和接触力的有量纲参考值。换算到 SI 时，热能标尺由 `35 pN × 10 nm / 85` 反推，对应温度约 `298 K`。时间标尺 `τd` 还取决于溶剂黏度，相邻 Python 模型采用水黏度近似 `1.0e-3 Pa·s`。[共用参数](config/common.in) · [Python 参数](../module_align/parameters.py) · [2026 S1.A](https://arxiv.org/html/2610.39575v1#S1.SS1)

## 启动静态检查

在 `bead_rod` 目录运行以下命令。本机版本为 LAMMPS `4 Jul 2026`，静态入口使用 `MOLECULE` 和 `LEPTON` 包。

```powershell
lmp -in lammps/in.smoke -log none
```

输入读取 3 个珠子、2 根单位长度的杆。两端珠距离为 `0.5b`。脚本执行 `run 0`，终端输出的最短和最长杆长均应为 `1`，势能 `PotEng` 应为 `42.5`，最大力分量 `Fmax` 应为 `85`。LAMMPS 提示没有时间积分 fix 属于该检查的预期行为。[LAMMPS Lepton](https://docs.lammps.org/pair_lepton.html)
