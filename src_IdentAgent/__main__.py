"""流场辨识。先读 run_agents 看两个角色怎样合作，再读 Experiment 看如何评分。"""

import argparse
import json
from pathlib import Path
import time

import numpy as np

from module_env import parameters as p
from .field_identification import (
    BASIS, PORTS, TrackSamples, estimate_scales, frame_plan, load_bank, make_windows,
    read_tracks, replay_window, spatial_terms, split_tracks, validate_terms,
)


PHYSICS = """你是物理建模 Agent，只提出可检验的物理模型。仅返回一次 JSON 工具调用，不写代码。
交叉微通道中四端实测电压模式依次为 H=Vl-Vr、V=Vb-Vt、Q=(Vt+Vb-Vl-Vr)/2。
各模式与各自的空间多项式相乘，再叠加成二维有效漂移。vx 和 vy 系数分别拟合，vz=0。
调用 {"tool":"evaluate","args":{"terms":[["1"],["1"],["x","y"]],"hypothesis":"物理假设","prediction":"可证伪预期"}}。
terms 给出 H,V,Q 三个非空基底列表，每项从 1 x y xx xy yy xxx xxy xyy yyy 中选字符串。
第 i 到 i+1 帧固定只使用第 i 帧的 meas 四端电压，不允许改变电压来源或时序。
从简单假设开始，随后结合误差诊断调整空间基底，每轮尽量只改一个因素。避免重复模型。
程序会在训练段拟合数字参数，在验证段计算指标。不得编造数值。中文简答。"""

DIAGNOSTICS = """你是误差诊断 Agent，只依据给定验证结果量化误差、检验预期并建议下一步检验。
仅返回 {"tool":"diagnose","args":{"finding":"量化误差并区分质心与构象","next_test":"值得检验的线索或结论边界"}}。
固定只用起始帧 meas 电压，不提出改动电压来源或时序。不选择模型或参数，不写代码。仅凭二维质心和两轴跨度不能断言误差原因。
all_center 是所有验证段的一步质心 RMSE，bd 和 hold 是小样本整链回放与保持实测初值的 RMSE，
三个数依次为质心、Lx、Ly，单位 μm。initial_span 是初态两轴误差，change 单独比较变化量。
score 越小越好。omitted 按未用项与残差的相关绝对值排序，列为模式、空间项、残差方向、有符号 Pearson r。
tracked 跟踪上轮的主要相关项。相关性仅作线索。用中文简答。"""


def encode(value):
    return json.dumps(value, ensure_ascii=False, allow_nan=False)


def agent_loop(messages, query, tools):
    """每轮只执行本角色可用的工具，并把结果写回对话。"""
    for _ in range(5):
        raw = query(messages)
        messages.append({"role": "assistant", "content": raw})
        try:
            action = json.loads(raw)
            name, args = action["tool"], action["args"]
            result = tools[name](**args)
        except (KeyError, ValueError, TypeError) as exc:
            messages.append({"role": "user", "content": encode({"error": str(exc), "tools": list(tools)})})
            continue
        messages.append({"role": "user", "content": encode({"tool_result": result})})
        return result
    raise RuntimeError("本轮未获得有效的工具调用，请检查对话记录。")


def run_agents(experiment, ask, rounds):
    """先提假设，再做误差诊断。最后只对验证分数最低的模型打开测试集。"""
    physics = [{"role": "system", "content": PHYSICS}]
    diagnostics = [{"role": "system", "content": DIAGNOSTICS}]
    trials = []

    def evaluate(terms, hypothesis, prediction):
        validate_terms(terms)
        if any(all(set(a) == set(b) for a, b in zip(t["terms"], terms)) for t in trials):
            raise ValueError("此模型已测试，请结合诊断修改假设。")
        return dict(terms=terms, hypothesis=hypothesis, prediction=prediction,
                    validation=experiment.fit(terms))

    def diagnose(finding, next_test):
        return dict(finding=finding, next_test=next_test)

    for i in range(rounds):
        info = {"round": i+1, "rounds": rounds}
        feedback = {"diagnosis": trials[-1]["diagnosis"]} if trials else {"training": experiment.summary}
        physics.append({"role": "user", "content": encode({**info, **feedback})})
        trial = agent_loop(physics, lambda m: ask("physics", m), {"evaluate": evaluate})
        diagnostics.append({"role": "user", "content": encode({**info, **trial})})
        trial["diagnosis"] = agent_loop(diagnostics, lambda m: ask("diagnostics", m), {"diagnose": diagnose})
        trials.append(trial)
    winner = min(range(rounds), key=lambda i: trials[i]["validation"]["score"])
    return experiment.finish(winner, trials)


class Experiment:
    def __init__(self, args):
        self.args = args
        tracks, self.report = read_tracks(args.frames, run=args.run, frame_seconds=args.frame_seconds)
        self.parts = split_tracks(tracks)
        train = self.parts[0]
        self.train = TrackSamples(train)
        self.valid = TrackSamples(self.parts[1])
        self.dt = float(self.train.dt[0])
        if any(not np.allclose(np.diff(t[:, 0]) / 1000, self.dt) for t in tracks):
            raise ValueError("整链回放需要相同的帧间隔，不能将不同帧率的数据合并。")
        self.bank = load_bank(args.bank)
        self.scales = estimate_scales(train, self.bank, tau_exp_s=args.tau_exp_s, length_ratio=args.length_ratio)
        delta = np.concatenate([np.diff(t[:, [1, 2, 7, 8]], axis=0) for t in train])
        self.norm = np.sqrt(np.mean(delta**2, axis=0))
        if not np.isfinite(self.norm).all() or np.any(self.norm <= 0):
            raise ValueError("训练段存在无变化的观测量，无法归一化回放误差。")
        self.summary = dict(train_tracks=len(train), train_steps=len(delta), frame_s=self.dt,
                            voltage_input="meas[i]", ports=PORTS,
                            voltage_modes=["Vl-Vr", "Vb-Vt", "(Vt+Vb-Vl-Vr)/2"],
                            voltage_mode_std_V=self.train.current.std(axis=0).tolist(),
                            xy_min_um=self.train.xy.min(axis=0).tolist(),
                            xy_max_um=self.train.xy.max(axis=0).tolist(),
                            rms_increments_xy_LxLy_um=self.norm.tolist(),
                            length_ratio=self.scales["length_ratio"], time_ratio=self.scales["time_ratio"],
                            time_method=self.scales["time_method"], horizon=args.horizon,
                            replicas=args.replicas, max_windows=args.windows)
        self.previous = set()
        self.fields = []
        print(f"训练/验证/测试段数 {list(map(len, self.parts))}，每帧 {self.dt:g} s。", flush=True)

    def evaluate(self, field, *, test=False):
        args = self.args
        index = 2 if test else 1  # 按训练、验证、测试的顺序划分
        samples = TrackSamples(self.parts[index]) if test else self.valid
        windows = make_windows(self.parts[index], self.bank, field.length_ratio, args.windows,
                               args.horizon, args.replicas, [args.seed, index])
        actual = np.stack([w[2][:, [1, 2, 7, 8]] for w in windows])
        # 在同一条轨迹上依次回放不同初态，先对副本取平均，再与实测值比较。
        predictions = []
        for i, (_, _, rows, states) in enumerate(windows):
            paths = [replay_window(field, rows, r, [args.seed + index, i, j])
                     for j, r in enumerate(states)]
            predictions.append(np.mean(paths, axis=0))
        predicted = np.stack(predictions)
        stats = compare_paths(actual, predicted, self.norm)
        center = samples.displacement_rmse(field)
        score = 0.5 * (center**2 / float(self.norm[:2] @ self.norm[:2]) + stats["normalized_mse"])
        stats.update(all_center=center, score=score, steps=len(samples.dt),
                     zero_center=float(np.sqrt(np.mean(np.sum(samples.delta**2, axis=1)))))
        if not np.isfinite(score):
            raise ValueError("候选场误差不是有限数。")
        print(f"组 {index}，质心单步 {center:.5f} μm，整链 {stats['bd']}，得分 {score:.6f}", flush=True)
        if not test:
            return stats, []
        examples = [dict(track_in_split=i, start_in_track=j, actual=obs.tolist(), predicted=sim.tolist(),
                         meas_V=rows[:-1, 3:7].tolist())
                    for (i, j, rows, _), obs, sim in zip(windows, actual, predicted)]
        return stats, examples

    def fit(self, terms):
        field = self.train.fit_terms(terms, scales=self.scales, frame_seconds=self.dt)
        stats, _ = self.evaluate(field)
        self.fields.append(field)
        stats["omitted"], stats["tracked"] = residual_correlations(self.valid, field, terms, self.previous)
        self.previous = {row[:3] for row in stats["omitted"]}
        return stats

    def finish(self, winner, trials):
        """完成全部 LLM 交互后才打开测试段，结果不返回任何 Agent。"""
        field = self.fields[winner]
        stats, examples = self.evaluate(field, test=True)
        steps, dt = frame_plan(field)
        self.report.update(
            training=self.summary, split_tracks=list(map(len, self.parts)), scales=self.scales,
            selected_round=winner+1, trials=trials, test=stats, test_windows_um=examples,
            frame_seconds=self.dt, degree=field.degree, coefficients=field.coefficients.tolist(),
            voltage_input="meas[i]", ports=PORTS,
            modes=self.summary["voltage_modes"], terms=BASIS[:field.coefficients.shape[1]],
            components=["vx", "vy"], units="position um, voltage V, effective velocity um/s",
            simulation=dict(integrator="module_env.integration.beadrod_step",
                            beads=p.N, rod_A=p.B, steps_per_frame=steps, dt_ps=dt, seed=self.args.seed,
                            bank=self.args.bank.name, columns=["cent_x", "cent_y", "Lx", "Ly"]),
        )
        return self.report


def residual_correlations(samples, field, terms, previous):
    """按电压模式、空间项和残差方向给出验证集上的边际 Pearson 相关。"""
    error = samples.residual(field)
    error -= error.mean(axis=0)
    norms = np.linalg.norm(error, axis=0)
    modes = samples.current
    spatial = spatial_terms(samples.xy, 3)
    result, tracked = [], []
    for k, mode in enumerate("HVQ"):
        for j, term in enumerate(BASIS):
            feature = modes[:, k] * spatial[:, j]
            feature -= feature.mean()
            scale = np.linalg.norm(feature) * norms
            corr = np.divide(feature @ error, scale, out=np.zeros(2), where=scale > 0)
            for axis, value in zip("xy", corr):
                row = (mode, term, axis, float(value))
                if term not in terms[k]:
                    result.append(row)
                if row[:3] in previous:
                    tracked.append(row)
    return sorted(result, key=lambda row: -abs(row[-1]))[:6], tracked


def rmse(error):
    """各窗口与未来时刻等权，质心为欧氏距离，跨度分别计算。"""
    mse = np.mean(error**2, axis=(0, 1))
    return np.sqrt([mse[0]+mse[1], mse[2], mse[3]]).tolist()


def compare_paths(actual, predicted, norm):
    error = predicted[:, 1:] - actual[:, 1:]
    hold = actual[:, :1] - actual[:, 1:]
    initial = predicted[:, :1] - actual[:, :1]
    return {
        "bd": rmse(error), "hold": rmse(hold),
        "initial_span": rmse(initial)[1:],
        "change": rmse(error - initial),
        "last_bd": rmse(error[:, -1:]), "last_hold": rmse(hold[:, -1:]),
        "normalized_mse": float(np.mean((error / norm)**2)),
        "windows": len(actual),
    }


def messenger(args):
    """同一套消息可送入在线模型、由外部 LLM 通过文件应答，或按已有记录重算。"""
    if args.provider == "deepseek":
        from API import deepseek_model
        query = deepseek_model(args.model)
    if args.replay and (args.replay / "field.json").is_file():
        saved = json.loads((args.replay / "field.json").read_text(encoding="utf-8-sig"))
        if saved.get("voltage_input") != "meas[i]":
            raise ValueError("这份记录并非当帧 meas 版本。请指定 flow_0811_meas 或开始新一轮建模。")
    args.out.mkdir(parents=True, exist_ok=False)
    step = 0

    def ask(role, messages):
        nonlocal step
        step += 1
        stem = f"{step:02}_{role}"
        request = args.out / f"{stem}.request.json"
        reply = args.out / f"{stem}.reply.json"
        request.write_text(json.dumps(messages, ensure_ascii=False, indent=2), encoding="utf-8")
        if args.replay:
            raw = (args.replay / reply.name).read_text(encoding="utf-8-sig")
        elif args.provider == "deepseek":
            raw = query(messages)
        else:
            print(f"请由 {role} 读取 {request}，将 JSON 动作写到 {reply}", flush=True)
            for _ in range(1800):
                if reply.is_file() and reply.stat().st_size:
                    time.sleep(0.25)
                    return reply.read_text(encoding="utf-8-sig")
                time.sleep(1)
            raise RuntimeError(f"等待 {reply} 超时。")
        reply.write_text(raw, encoding="utf-8")
        return raw

    return ask


def main():
    cli = argparse.ArgumentParser(prog="python -m src_IdentAgent", description=__doc__)
    cli.add_argument("frames", type=Path, help="实验 frames.jsonl 或包含它的 ZIP")
    cli.add_argument("--run", help="ZIP 中的实验组目录名")
    cli.add_argument("--bank", type=Path, default=Path(__file__).resolve().parents[1] / "initial_state.npz")
    cli.add_argument("--out", type=Path, required=True, help="新目录，保存交互记录和 field.json")
    mode = cli.add_mutually_exclusive_group(required=True)
    mode.add_argument("--provider", choices=["deepseek", "mailbox"], help="在线 API 或文件对话")
    mode.add_argument("--replay", type=Path, help="从指定目录重放 LLM 动作，重新计算全部指标")
    cli.add_argument("--model", help="DeepSeek 模型 ID")
    cli.add_argument("--rounds", type=int, default=2)
    cli.add_argument("--windows", type=int, default=8)
    cli.add_argument("--horizon", type=int, default=2)
    cli.add_argument("--replicas", type=int, default=2)
    cli.add_argument("--seed", type=int, default=241214)
    cli.add_argument("--frame-seconds", type=float)
    cli.add_argument("--tau-exp-s", type=float)
    cli.add_argument("--length-ratio", type=float)
    args = cli.parse_args()
    if (args.provider == "deepseek") != bool(args.model):
        cli.error("--provider deepseek 和 --model 必须同时指定。")
    if min(args.rounds, args.windows, args.horizon, args.replicas) < 1 or args.seed < 0:
        cli.error("轮数、窗口数、帧数、副本数须为正整数，种子须非负。")
    try:
        ask = messenger(args)
        result = run_agents(Experiment(args), ask, args.rounds)
        result.update(provider=args.provider or "replay", model=args.model,
                      replay_source=args.replay.name if args.replay else None)
        path = args.out / "field.json"
        path.write_text(json.dumps(result, ensure_ascii=False, indent=2, allow_nan=False), encoding="utf-8")
        print(f"保存 {path}，验证集选中第 {result['selected_round']} 轮。")
    except (OSError, KeyError, RuntimeError, ValueError) as exc:
        cli.exit(1, f"中止运行，{exc}\n")


if __name__ == "__main__":
    main()
