"""EvalForge 环境变量读取工具。"""

from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List


@dataclass(frozen=True)
class JudgeModelConfig:
    model: str
    base_url: str
    api_key: str
    api_type: str = "chat_completions"

    # 功能：输出不含密钥明文的模型配置摘要。
    def to_report(self) -> Dict[str, object]:
        return {
            "model": self.model,
            "base_url": self.base_url,
            "api_type": self.api_type,
            "has_api_key": bool(self.api_key),
        }


# 读取简单 KEY=VALUE 格式的环境变量文件。
def load_env_file(path: Path) -> Dict[str, str]:
    values: Dict[str, str] = {}
    if not path.exists():
        return values
    for raw in path.read_text(encoding="utf-8").splitlines():
        line = raw.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        key, value = line.split("=", 1)
        values[key.strip()] = value.strip().strip('"').strip("'")
    return values


# 按 .env 优先、.env.example 兜底的顺序读取变量。
def load_project_env(root: Path) -> Dict[str, str]:
    values = load_env_file(root / ".env.example")
    values.update(load_env_file(root / ".env"))
    for key, value in os.environ.items():
        if value:
            values[key] = value
    return values


# 读取多模型交叉标注使用的模型名。
def resolve_check_models(root: Path) -> List[str]:
    return [item.model for item in resolve_check_model_configs(root)]


# 功能：读取 LLM_CHECK_MODEL_1/2/3 及其独立网关配置。
def resolve_check_model_configs(root: Path) -> List[JudgeModelConfig]:
    env = load_project_env(root)

    # 功能：按模型编号解析 base url、api key 和 api type。
    def build_config(index: int, model: str) -> JudgeModelConfig:
        return JudgeModelConfig(
            model=model,
            base_url=(
                env.get(f"LLM_CHECK_BASE_URL_{index}", "").strip()
                or env.get("LLM_CHECK_BASE_URL", "").strip()
                or env.get("LLM_BASE_URL", "").strip()
            ),
            api_key=(
                env.get(f"LLM_CHECK_API_KEY_{index}", "").strip()
                or env.get("LLM_CHECK_API_KEY", "").strip()
                or env.get("LLM_API_KEY", "").strip()
            ),
            api_type=(
                env.get(f"LLM_CHECK_API_TYPE_{index}", "").strip()
                or env.get("LLM_CHECK_API_TYPE", "").strip()
                or "chat_completions"
            ),
        )

    indexed_models = [
        (1, env.get("LLM_CHECK_MODEL_1", "").strip()),
        (2, env.get("LLM_CHECK_MODEL_2", "").strip()),
        (3, env.get("LLM_CHECK_MODEL_3", "").strip()),
    ]
    configs = [build_config(index, model) for index, model in indexed_models if model]
    if configs:
        return configs

    single_model = env.get("LLM_CHECK_MODEL", "").strip()
    if single_model:
        return [build_config(index, single_model) for index in range(1, 4)]

    chat_model = env.get("LLM_CHAT_MODEL", "").strip()
    return [build_config(index, chat_model) for index in range(1, 4)] if chat_model else []
