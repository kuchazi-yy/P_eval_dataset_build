"""RAG 配置集中管理。"""

from __future__ import annotations

from dataclasses import dataclass
import os
from pathlib import Path


_DOTENV_LOADED = False


def _load_repo_dotenv() -> None:
    """读取仓库根目录下的 .env，并补充到当前进程环境变量。"""
    global _DOTENV_LOADED
    if _DOTENV_LOADED:
        return
    _DOTENV_LOADED = True

    env_path = Path(__file__).resolve().parents[1] / ".env"
    if not env_path.exists():
        return

    for raw in env_path.read_text(encoding="utf-8").splitlines():
        line = raw.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        key, value = line.split("=", 1)
        os.environ.setdefault(key.strip(), value.strip().strip('"').strip("'"))


@dataclass(frozen=True)
class LLMSettings:
    base_url: str
    api_key: str
    chat_model: str
    embedding_model: str
    rerank_model: str
    chunk_model: str


def load_llm_settings() -> LLMSettings:
    """从环境变量读取 LLM 配置。"""
    _load_repo_dotenv()
    return LLMSettings(
        base_url=os.getenv("LLM_BASE_URL", "").strip(),
        api_key=os.getenv("LLM_API_KEY", "").strip(),
        chat_model=os.getenv("LLM_CHAT_MODEL", "").strip(),
        embedding_model=os.getenv("LLM_EMBEDDING_MODEL", "").strip(),
        rerank_model=os.getenv("LLM_RERANK_MODEL", "").strip(),
        chunk_model=os.getenv("LLM_CHUNK_MODEL", "").strip(),
    )


def ensure_openai_compatible(settings: LLMSettings) -> None:
    """校验 OpenAI-compatible 接口是否配置完整。"""
    missing = []
    if not settings.base_url:
        missing.append("LLM_BASE_URL")
    if not settings.api_key:
        missing.append("LLM_API_KEY")
    if not settings.chat_model:
        missing.append("LLM_CHAT_MODEL")
    if not settings.embedding_model:
        missing.append("LLM_EMBEDDING_MODEL")
    if missing:
        raise RuntimeError("缺少环境变量: " + ", ".join(missing))
