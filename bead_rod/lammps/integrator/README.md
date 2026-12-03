# 约束布朗积分

生产积分入口预留在此目录。每一步使用过阻尼预测–校正，施加平面流、接触力及热位移，并用 Newton 法求各杆的约束张力。流梯度为 `diag(ε̇, −ε̇, 0)`，2026 隐藏转变工况以瞬时质心为停滞点。对单珠，约束前的热位移每个分量方差为 `2(kBT/ζ)Δt`。每根杆的长度约束为 `|r[i+1]−r[i]| = b`，杆间夹角是自由度。[微观平衡方程与积分方法，S1.A](https://arxiv.org/html/2610.39575v1#S1.SS1)

本机提供的 `fix ilves` 能对长链求定长约束，当前实现沿用 SHAKE 的积分接口。`fix brownian` 在位置更新内加入噪声。若复用 ILVES 的约束求解部分，需要将它接入布朗预测及校正，并验证无流平衡采样和有流统计。现有 Python [`module_align/integration.py`](../../../module_align/integration.py) 的 `rod_tensions` 可用于给定预测位置时的确定性张力对照。[LAMMPS ILVES](https://docs.lammps.org/fix_ilves.html) · [LAMMPS Brownian](https://docs.lammps.org/fix_brownian.html)

接上积分后，运行协议对应无流预平衡、预拉伸后关流的松弛标定、恒定流强生产三阶段。分别记录迭代容限、随机种子、采样间隔、实际运行时间和 `Wi` 的换算依据。
