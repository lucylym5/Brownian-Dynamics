# 用平面拉伸流保持单链质心和 x 向跨度

先读 [__main__.py 中的 run 和 feedback](__main__.py)，看如何根据质心和跨度决定流场。再读 [environment.py 中的 Chain.advance](environment.py)，看每颗珠子如何运动。控制和观测都用 μm，进入积分器时才换成 Å。

在 `布朗动力学` 目录打开 PowerShell，沿用项目的 Windows 虚拟环境和 `initial_state.npz`。默认本地运行，不需要 API 密钥。

```powershell
.\.venv-win\Scripts\python.exe -m src_ControlAgent
```

默认从 (3, −2) μm 出发。视野宽、高各为 20 μm，以原点为中心。质心的 x、y 坐标都须在 [−10, 10] μm 内，链的 x 向跨度须保持在轮廓长的 50% 附近。视野约束只检查质心。

| 可调参数 | 默认值 | 含义 |
|---|---|---|
| `--view-um`、`--center-um` | `20 20`、`0 0` | 视野宽高、中心坐标，单位 μm |
| `--initial-um`、`--seed` | `3 -2`、`2026` | 初始质心、控制初始构象及热噪声的种子 |
| `--target`、`--tolerance` | `0.50`、`0.03` | 目标比例、绝对容差，目标范围 47% 至 53% |
| `--margin`、`--min-in-band` | `0.005`、`0.99` | 短时间可再偏离 0.5 个百分点，窗口内至少 99% 的时间须在目标范围 |
| `--hold-tau` | `1` | 暂定考察 1 个参考松弛时间 |
| `--max-tau` | 保持时间加 1 | 包括初始拉伸和失控后重新计时的总时限，单位 τ |
| `--period-steps`、`--wi-max` | `4321`、`20` | 每次流场保持的积分步数、允许的最大 Wi |

要把连续保持时间延长到 3τ，或先做一次短程检查，可分别运行以下命令。第二条使用强流缩短准备阶段，参数只用于检查程序。

```powershell
.\.venv-win\Scripts\python.exe -m src_ControlAgent --hold-tau 3
.\.venv-win\Scripts\python.exe -m src_ControlAgent --wi-max 500 --period-steps 1000 --hold-tau 0.005 --max-tau 0.012
```

## 两个控制量各管什么

假设质心在原点右侧。把驻点放到质心更右边，质心处的 x 速度就会指向左边。改变驻点给每颗珠子加上相同的速度，能平移整条链。改变应变率会改变珠子间的相对速度，因而可以调整伸展量。

$$
u_x=\dot\epsilon(x-x_s),\qquad
u_y=-\dot\epsilon(y-y_s),\qquad
u_z=0,\qquad \mathrm{Wi}=\dot\epsilon\tau>0 .
$$

1. **质心反馈**。固定流场推进 $n$ 步，设某一轴质心为 $R$、目标为 $C$、驻点为 $s$。链内力相互抵消，Euler 离散下的条件均值为 $R+\left[(1+a\Delta t)^n-1\right]\,(R-s)$，其中 $a_x=\dot\epsilon$、$a_y=-\dot\epsilon$。令下一段期望误差为当前的 10%，反解出 $s=R+0.9(R-C)/[(1+a\Delta t)^n-1]$。对驻点限幅后再施加。默认以视野边界限幅，若质心接近或越过 x 边界，x 驻点允许偏离中心至当前偏差的两倍，使质心处的流速能指向视野内部。
2. **跨度反馈**。取 $f=(\max_i x_i-\min_i x_i)/[(N-1)b]$，沿用 [module_env 的跨度定义](../module_env/observables.py)。默认 $N=300$，$b=0.01$ μm，故目标为 $0.5\times2.99=1.495$ μm。使用 $\mathrm{Wi}=\mathrm{clip}[0.60\,\tau\ln(f_s/f)/(n\Delta t),0.01,\mathrm{Wi}_{\max}]$。沿 x 只能拉伸，超调时要等链自行松弛，因此把开始使用最小应变率的阈值 $f_s$ 暂设为 49%，留出向上波动的空间。50% 仍为评估目标。增益和限幅可在 [feedback](__main__.py) 里调整。
3. **保持判据**。从首个完整合格段开始计时。质心须始终留在视野内。跨度允许短暂偏离 47% 至 53%，但须在 46.5% 至 53.5% 内。每段检查起点及所有积分步的极值。某一段只要有一步偏离目标范围，就保守地把整段时长计入偏离时间。若累计超过窗口时长的 1%，窗口起点前移，保留后面仍合格的部分。质心出界或跨度超出外层范围，重新计时。设 `--min-in-band 1` 可复现严格判据。

[参数文件](../module_env/parameters.py) 给出的参考时间为 $\tau=4321\,\tau_d\approx9.89035$ ms，$\Delta t\approx1.14445$ ns。默认每 4.945 μs 调整一次，1τ 有 2,000 个控制段，最多可有 20 段轻微偏离。时间均为模型时间，实验设备的更新速率、实测响应和测量误差没有纳入本仿真。

## 最小智能体

[主循环 run](__main__.py) 按 [Minimal AI agent 的首个原型](https://minimal-agent.com/#our-first-prototype-in-50-lines) 组织观测、决策、动作和反馈，按 [s02 Tool Use](https://learn.shareai.run/zh/s02/) 区分两种工具动作。默认离线运行直接调用数值反馈。启用语言模型后，每次只接受一个 JSON 动作，连续三次无效则停止。

- `{"tool":"set_flow","args":{"wi":2,"sx_um":0.2,"sy_um":-0.4}}` 指定一段流场。
- `{"tool":"feedback","args":{"periods":50}}` 委托本地控制器运行至多 50 段，每段重新观测和计算动作。到达保持时间或总时限即停止。

若显式传入 `--model 模型ID`，程序通过[共用的 DeepSeek 接口](../deepseek.py)读取环境变量 `DEEPSEEK_API_KEY`，把任务参数、近期的数值观测和动作发给模型。不会发送完整珠子坐标。也可以在 Python 中给 `run(chain, task, query)` 传入自己的 `query(messages) -> str`。

[环境](environment.py) 只在初始化时移动一次质心。当前版本统一逐步调用 [module_env.integration.beadrod_step](../module_env/integration.py)。每次把 `(Wi, sx_um, sy_um)` 传到积分器预留的 `voltage` 形参，由平面流回调计算每颗珠子的速度，无须标定电压。维持 1τ 至少需要 864.2 万次原积分器调用，计算时间较长。

## 结果与测试

默认每次新建 `results/时间戳/`，也可以用 `--out` 指定一个新目录。正常结束时退出码 0 表示达标，2 表示用尽仿真时间仍未达标。程序每段写入一次 CSV，最后汇总并作图。

- `control.png` 显示跨度、质心、Wi 和驻点。绿色虚线标出保持区间，浅色带显示段内的跨度范围。早期结果图还标出了越界点。
- `trajectory.csv` 第一行是初态。此后每行记录本段实加流场、段末观测、段内各轴与跨度的逐步极值、当前窗口步数及偏离步数上界。应变率单位为 s⁻¹。
- `summary.json` 含任务参数、结果和最长连续达标区间。`mean_at_period_ends` 是该区间控制段末跨度占比的算术平均。
- `chain.npz` 保存初态和末态坐标 `initial_A`、`final_A`，形状均为 (300, 3)，单位 Å。

```powershell
.\.venv-win\Scripts\python.exe -B -m unittest tests.test_control -v
```

### 本次验证

**[按当前判据复核的长程结果](results/seed2026/assessment.json) · [保持窗口图](results/seed2026/assessment.png)**。0.054τ 至 1.054τ 的 2,000 个控制段中有 1,999 段完全在目标范围内，时间占比至少 99.95%，通过 1τ 保持判据。段末跨度占比均值 49.63%，质心两轴距视野中心均小于 0.018 μm。此处用现有轨迹的逐步极值复核，原始记录和旧判定保留。

以下各次均使用离线反馈、随机种子 2026 和同一条初始链，初始跨度为轮廓长的 19.03%。表中列出放宽判据前的运行结果。不同积分实现会积累数值差异，不宜把不同试验拼成一条轨迹。

| 运行记录 | 积分器及设置 | 结果 |
|---|---|---|
| [原环境验证](results/module_env_2026/summary.json) · [曲线](results/module_env_2026/control.png) | 当前 `module_env`，默认控制参数，`--hold-tau 0.01 --max-tau 0.085` | 第 0.054τ 开始保持，至 0.064τ 共 86,420 步，跨度 47.06% 至 49.71%，质心每一轴距中心均小于 0.004 μm |
| [强流短测](results/reference_short/summary.json) · [曲线](results/reference_short/control.png) | 当前 `module_env`，Wi 上限 500，1,000 步一段 | 连续 0.005τ 达标，跨度 47.80% 至 49.57% |
| [长程试验](results/seed2026/summary.json) · [曲线](results/seed2026/control.png) | 切换到统一积分入口前启动，采用项目原有 `fast_beadrod` 接触力及杆约束内核，控制参数与默认值相同 | 总计 2τ，最长连续 0.9995τ，未通过 1τ 判据。该段跨度 47.07% 至 52.89%，各控制段末平均为 49.63% |

长程试验的[轨迹第 2,108 个控制段](results/seed2026/trajectory.csv#L2110)覆盖 1.0535τ 至 1.054τ。此时 Wi 已降至 0.01，段内跨度峰值达到 53.014%，段末回到 52.015%。从 0.054τ 开始的 3,892 个控制段里，仅此段出现越界。整条轨迹的质心均在视野内。该试验记录保留原积分实现的标识，当前入口直接运行 `module_env` 的 1τ 保持能力尚未验证。

项目背景见[单分子高分子操控学习路线第一节](../../01-项目介绍/学习路线_单分子高分子智能体.md)。本例只控制二维质心与一个投影跨度，未约束链的折叠方式。
