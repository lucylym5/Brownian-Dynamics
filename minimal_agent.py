"""Run a one-dimensional feedback-control experiment with the existing BD model."""

import argparse
import json
import math
import os
from urllib.error import URLError
from urllib.request import Request, urlopen

import numpy as np

from feedback_environment import FeedbackEnvironment


SEGMENT_STEPS = 20
PLAN_COUNT = 3
PLAN_LENGTH = 3
ROLLOUTS = 5
FORMAT_ATTEMPTS = 3

SYSTEM_PROMPT = f"""你控制 BD 仿真中的一条高分子链，使质心 x 进入目标区间。
x 以 WCA 的长度参数 σ 为单位。电压是归一化差压命令，正值使质心向 +x 漂移。
每次回复恰好一个 JSON 对象。连续动作由程序根据下面两类消息执行。
phase=observe: 返回 {{"tool":"preview_pulses","plans":[[-1,-1,-1],[-0.75,-0.5,0],[-0.5,-0.5,-0.5]]}}。
给出 {PLAN_COUNT} 套不同的候选，每套 {PLAN_LENGTH} 段，每段为 [-1,1] 内的数字，持续 {SEGMENT_STEPS} 个积分步。
根据当前位置、目标和上一轮观测提出候选。示例中的负电压适用于从目标右侧向左移动。
phase=previewed: 根据预演结果，返回 {{"tool":"set_voltage","plan":1}}，plan 为最低 score 对应的编号。
程序会施加该方案的第一段，然后返回真实仿真观测。到达目标或用完轮数时程序结束。"""


def post_json(url, body, headers, provider, *, timeout=30):
    request = Request(
        url,
        data=json.dumps(body).encode("utf-8"),
        headers={"Content-Type": "application/json", **headers},
        method="POST",
    )
    try:
        with urlopen(request, timeout=timeout) as response:
            return json.load(response)
    except (URLError, TimeoutError) as exc:
        raise RuntimeError(f"{provider} 请求失败：{exc}") from exc
    except ValueError as exc:
        raise RuntimeError(f"{provider} 返回了无法识别的 API 响应。") from exc


def deepseek_model(model_name):
    api_key = os.environ.get("DEEPSEEK_API_KEY", "").strip()
    if not api_key:
        raise ValueError("请先在终端设置 DEEPSEEK_API_KEY，或省略 --model 运行离线演示。")

    def query(messages):
        body = {
            "model": model_name,
            "messages": messages,
            "thinking": {"type": "disabled"},
            "response_format": {"type": "json_object"},
            "max_tokens": 512,
        }
        payload = post_json(
            "https://api.deepseek.com/chat/completions",
            body, {"Authorization": f"Bearer {api_key}"}, "DeepSeek",
        )
        try:
            content = payload["choices"][0]["message"]["content"]
        except (KeyError, IndexError, TypeError) as exc:
            raise RuntimeError("DeepSeek 返回了无法识别的 API 响应。") from exc
        return content if isinstance(content, str) else ""

    return query


def claude_model(model_name):
    api_key = os.environ.get("ANTHROPIC_API_KEY", "").strip()
    if not api_key:
        raise ValueError("请先在终端设置 ANTHROPIC_API_KEY，或省略 --provider 和 --model 运行离线演示。")

    def query(messages):
        body = {
            "model": model_name,
            "system": messages[0]["content"],
            "messages": messages[1:],
            "max_tokens": 1024,
        }
        payload = post_json(
            "https://api.anthropic.com/v1/messages", body,
            {"Authorization": f"Bearer {api_key}", "anthropic-version": "2026-10-21"}, "Claude",
        )
        try:
            return "".join(
                block["text"] for block in payload["content"] if block["type"] == "text"
            )
        except (KeyError, TypeError) as exc:
            raise RuntimeError("Claude 返回了无法识别的 API 响应。") from exc

    return query


def openai_model(model_name):
    api_key = os.environ.get("OPENAI_API_KEY", "").strip()
    if not api_key:
        raise ValueError("请先在终端设置 OPENAI_API_KEY，或省略 --provider 和 --model 运行离线演示。")

    action_schema = {
        "type": "object",
        "properties": {
            "tool": {"type": "string", "enum": ["preview_pulses", "set_voltage"]},
            "plans": {"type": ["array", "null"], "items": {
                "type": "array", "items": {"type": "number"},
            }},
            "plan": {"type": ["integer", "null"]},
        },
        "required": ["tool", "plans", "plan"],
        "additionalProperties": False,
    }

    def query(messages):
        body = {
            "model": model_name,
            "input": messages,
            "instructions": "预演时将 plan 设为 null，选择方案时将 plans 设为 null。",
            "store": False,
            "max_output_tokens": 2048,
            "text": {"format": {
                "type": "json_schema", "name": "voltage_action",
                "strict": True, "schema": action_schema,
            }},
        }
        payload = post_json(
            "https://api.openai.com/v1/responses",
            body, {"Authorization": f"Bearer {api_key}"}, "OpenAI", timeout=60,
        )
        try:
            if payload["status"] != "completed":
                details = payload.get("incomplete_details") or payload.get("error") or {}
                reason = details.get("reason") or details.get("code") or payload["status"]
                raise RuntimeError(f"OpenAI 没有完成回复（{reason}）。")
            return "".join(
                block["text"]
                for item in payload["output"] if item["type"] == "message"
                for block in item["content"] if block["type"] == "output_text"
            )
        except (KeyError, TypeError, AttributeError) as exc:
            raise RuntimeError("OpenAI 返回了无法识别的 API 响应。") from exc

    return query


def offline_model(messages):
    """Send the same tool JSON as a language model, using a rule for the demo."""
    feedback = json.loads(messages[-1]["content"])
    if feedback["phase"] == "observe":
        error = feedback["target_x"] - feedback["observation"]["x"]
        strong = max(-1.0, min(1.0, 0.8 * error))
        mild = strong / 2
        # Let preview change the first applied voltage as well as the later stages.
        return json.dumps({
            "tool": "preview_pulses",
            "plans": [[strong, strong, strong], [0.75 * strong, mild, 0.0], [mild, mild, mild]],
        })
    best = min(feedback["results"], key=lambda row: row["score"])
    return json.dumps({"tool": "set_voltage", "plan": best["plan"]})


def request_action(query, messages, tool, best_plan=None):
    # Feed format and validation errors back to the model, then retry the same phase.
    for _ in range(FORMAT_ATTEMPTS):
        reply = query(messages).strip() or "（空回复）"
        messages.append({"role": "assistant", "content": reply})
        try:
            action = json.loads(reply)
            if not isinstance(action, dict) or action.get("tool") != tool:
                raise ValueError(f'只返回一个带 "tool":"{tool}" 的 JSON 对象。')
            if tool == "preview_pulses":
                plans = action.get("plans")
                if not isinstance(plans, list) or len(plans) != PLAN_COUNT:
                    raise ValueError(f"plans 必须包含 {PLAN_COUNT} 套方案。")
                for plan in plans:
                    if not isinstance(plan, list) or len(plan) != PLAN_LENGTH:
                        raise ValueError(f"每套方案须有 {PLAN_LENGTH} 段。")
                    if any(type(v) not in (int, float) or not -1 <= v <= 1 for v in plan):
                        raise ValueError("每段电压必须是 [-1,1] 内的数字。")
                if len({tuple(plan) for plan in plans}) != PLAN_COUNT:
                    raise ValueError("请提供互不相同的电压方案。")
                return plans
            if type(action.get("plan")) is not int or action["plan"] != best_plan:
                raise ValueError(f"请选择 score 最低的方案 {best_plan}。")
            return action["plan"]
        except json.JSONDecodeError:
            error = "JSON 解析失败。请去掉 Markdown 和解释文字，只输出一个 JSON 对象。"
        except ValueError as exc:
            error = str(exc)
        messages.append({"role": "user", "content": error})
    raise RuntimeError(f"{tool} 连续 {FORMAT_ATTEMPTS} 次收到无效指令，本轮没有施加电压。")


def preview_pulses(environment, plans, target_x, trial_seeds):
    results = []
    for plan_id, plan in enumerate(plans, start=1):
        end_positions = []
        costs = []
        for seed in trial_seeds:
            trial = environment.fork(seed)
            positions = [trial.advance(voltage, SEGMENT_STEPS)["x"] for voltage in plan]
            errors = [abs(x - target_x) for x in positions]
            # Favor plans that finish near the target and get there early.
            costs.append(errors[-1] + sum(errors) / len(errors))
            end_positions.append(positions[-1])
        results.append({
            "plan": plan_id,
            "voltages": plan,
            "mean_final_x": sum(end_positions) / len(end_positions),
            "score": sum(costs) / len(costs),
        })
    return results


def run(environment, query, target_x, tolerance, rounds, seed):
    messages = [{"role": "system", "content": SYSTEM_PROMPT}]
    # Reuse each seed across candidate plans, independently of the live trajectory.
    trial_rng = np.random.default_rng([seed, 1])
    observation = environment.observe()
    print(f"初始 x={observation['x']:+.3f} σ，目标 {target_x:+.3f} ± {tolerance:.3f} σ")

    for round_index in range(1, rounds + 1):
        if abs(observation["x"] - target_x) <= tolerance:
            break
        messages.append({"role": "user", "content": json.dumps({
            "phase": "observe", "observation": observation,
            "target_x": target_x, "tolerance": tolerance,
        })})
        plans = request_action(query, messages, "preview_pulses")
        seeds = [int(value) for value in trial_rng.integers(2**32, size=ROLLOUTS)]
        results = preview_pulses(environment, plans, target_x, seeds)
        best_plan = min(results, key=lambda row: row["score"])["plan"]
        print(f"\n第 {round_index} 轮（实际仿真步 {observation['step']}）")
        for result in results:
            voltages = ", ".join(f"{v:+.3f}" for v in result["voltages"])
            print(f"  方案 {result['plan']} [{voltages}]"
                  f"  预测末端 x={result['mean_final_x']:+.3f} σ  score={result['score']:.3f}")
        messages.append({"role": "user", "content": json.dumps({
            "phase": "previewed", "results": results,
        })})
        selected = request_action(query, messages, "set_voltage", best_plan)
        voltage = plans[selected - 1][0]
        observation = environment.advance(voltage, SEGMENT_STEPS)
        print(f"  执行方案 {selected} 第一段 {voltage:+.3f}"
              f"  实际步 {observation['step']}  新观测 x={observation['x']:+.3f} σ")

    reached = abs(observation["x"] - target_x) <= tolerance
    outcome = "已进入目标区间" if reached else "轮数用尽，质心仍在目标区间外"
    print(f"\n{outcome}。最终 x={observation['x']:+.3f} σ，实际推进 {observation['step']} 步。")
    return reached


def main():
    parser = argparse.ArgumentParser(description="用三段电压预演控制单链质心。")
    parser.add_argument("--initial-x", type=float, default=3.0, help="初始 x，单位 σ")
    parser.add_argument("--target-x", type=float, default=0.0, help="目标中心，单位 σ")
    parser.add_argument("--tolerance", type=float, default=0.35, help="目标区间半宽，单位 σ")
    parser.add_argument("--rounds", type=int, default=12, help="最多反馈轮数")
    parser.add_argument("--seed", type=int, default=2026)
    parser.add_argument("--provider", choices=("claude", "deepseek", "openai"), help="省略 --provider 和 --model 时运行离线演示")
    parser.add_argument("--model", metavar="MODEL_ID", help="覆盖服务默认模型；仅传此参数时使用 DeepSeek")
    args = parser.parse_args()
    if not all(math.isfinite(v) for v in (args.initial_x, args.target_x, args.tolerance)):
        parser.error("位置和容差必须为有限值。")
    if args.tolerance <= 0 or args.rounds < 1 or args.seed < 0:
        parser.error("容差和轮数须为正，种子须为非负整数。")

    try:
        if args.provider == "openai":
            mode = args.model or "gpt-6.2-sol"
            query = openai_model(mode)
        elif args.provider == "claude":
            mode = args.model or "claude-sonnet-5-5"
            query = claude_model(mode)
        elif args.provider == "deepseek" or args.model:
            mode = args.model or "deepseek-flash"
            query = deepseek_model(mode)
        else:
            mode = "离线规则模型"
            query = offline_model
        print(f"候选方案生成方式：{mode}")
        environment = FeedbackEnvironment(seed=args.seed, initial_x=args.initial_x)
        reached = run(environment, query, args.target_x, args.tolerance, args.rounds, args.seed)
    except (ValueError, RuntimeError) as exc:
        parser.exit(1, f"运行中止：{exc}\n")
    return 0 if reached else 2


if __name__ == "__main__":
    raise SystemExit(main())
