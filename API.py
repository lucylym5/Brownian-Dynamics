import json
import os
from urllib.error import URLError
from urllib.request import Request, urlopen


def deepseek_model(model_name) -> function:
    key = os.environ.get("DEEPSEEK_API_KEY", "").strip()

    def query(messages):
        # 向模型发送 messages 并返回回答
        body = {
            "model": model_name,
            "messages": messages,
            "thinking": {"type": "disabled"},
            "response_format": {"type": "json_object"},
            "max_tokens": 1024,
        }
        request = Request(
            "https://api.deepseek.com/chat/completions",
            data=json.dumps(body).encode(),
            headers={"Content-Type": "application/json", "Authorization": f"Bearer {key}"},
        )
        
        try:
            with urlopen(request, timeout=30) as response:
                content = json.load(response)["choices"][0]["message"]["content"]
        except (URLError, TimeoutError) as exc:
            raise RuntimeError(f"DeepSeek 请求失败，{exc}") from exc
        except (ValueError, KeyError, IndexError, TypeError) as exc:
            raise RuntimeError("无法解析 DeepSeek 的回复。") from exc
        return content if isinstance(content, str) else ""

    return query
