"""OpenAI-compatible LLM 客户端统一入口。"""

from __future__ import annotations

import json
import os
import re
import socket
import time
from typing import Any, List
from urllib import error, request

from config import LLMSettings, load_llm_settings


class LLMConfigError(RuntimeError):
    """LLM 环境变量缺失、请求失败或返回格式不合法。"""


# 功能：校验并返回基础 LLM 配置。
def _require_settings() -> LLMSettings:
    settings = load_llm_settings()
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
        raise LLMConfigError("缺少环境变量: " + ", ".join(missing))
    return settings


# 功能：向指定 LLM API 路径发送 JSON 请求并处理重试。
def _post_json(
    path: str,
    payload: dict,
    base_url: str | None = None,
    api_key: str | None = None,
) -> dict:
    settings = _require_settings()
    resolved_base_url = (base_url or settings.base_url).rstrip("/")
    resolved_api_key = api_key or settings.api_key
    data = json.dumps(payload, ensure_ascii=False).encode("utf-8")
    timeout = int(os.getenv("LLM_TIMEOUT_SECONDS", "180"))
    retries = int(os.getenv("LLM_MAX_RETRIES", "2"))
    last_error: Exception | None = None
    for attempt in range(retries + 1):
        req = request.Request(
            url=f"{resolved_base_url}{path}",
            data=data,
            method="POST",
            headers={
                "Content-Type": "application/json",
                "Authorization": f"Bearer {resolved_api_key}",
            },
        )
        try:
            with request.urlopen(req, timeout=timeout) as resp:
                return json.loads(resp.read().decode("utf-8"))
        except error.HTTPError as exc:
            detail = exc.read().decode("utf-8", errors="ignore")
            raise LLMConfigError(f"LLM 请求失败: HTTP {exc.code} {detail[:1000]}") from exc
        except (TimeoutError, socket.timeout, error.URLError) as exc:
            last_error = exc
            if attempt >= retries:
                break
            time.sleep(1.5 * (attempt + 1))
    raise LLMConfigError(f"LLM 请求失败或超时: {last_error}") from last_error


# 功能：从混杂文本中提取括号平衡的 JSON 前缀。
def _extract_balanced_json_prefix(text: str) -> Any | None:
    start = None
    for idx, ch in enumerate(text):
        if ch in "[{":
            start = idx
            break
    if start is None:
        return None
    stack: list[str] = []
    in_string = False
    escape = False
    pairs = {"{": "}", "[": "]"}
    for idx in range(start, len(text)):
        ch = text[idx]
        if in_string:
            if escape:
                escape = False
            elif ch == "\\":
                escape = True
            elif ch == '"':
                in_string = False
            continue
        if ch == '"':
            in_string = True
        elif ch in pairs:
            stack.append(pairs[ch])
        elif ch in "}]":
            if not stack or ch != stack[-1]:
                return None
            stack.pop()
            if not stack:
                return json.loads(text[start:idx + 1])
    return None


# 功能：从模型输出文本中提取 JSON 对象或数组。
def _extract_json_object(text: str) -> Any:
    text = text.strip()
    if text.startswith("```"):
        text = re.sub(r"^```(?:json)?\s*", "", text)
        text = re.sub(r"\s*```$", "", text)
    try:
        return json.loads(text)
    except json.JSONDecodeError:
        balanced = _extract_balanced_json_prefix(text)
        if balanced is not None:
            return balanced
        match = re.search(r"(\{.*\}|\[.*\])", text, flags=re.S)
        if not match:
            raise
        return json.loads(match.group(1))


# 从 OpenAI-compatible 响应中提取文本内容。
def _choice_message_text(response: dict) -> str:
    choices = response.get("choices", [])
    if not choices:
        return ""
    choice = choices[0]
    message = choice.get("message", {}) if isinstance(choice, dict) else {}
    candidates = [
        message.get("content", ""),
        message.get("reasoning_content", ""),
        message.get("reasoning", ""),
        message.get("text", ""),
        choice.get("text", "") if isinstance(choice, dict) else "",
    ]
    for value in candidates:
        if isinstance(value, str) and value.strip():
            return value.strip()
        if isinstance(value, list):
            parts: list[str] = []
            for item in value:
                if isinstance(item, dict):
                    parts.append(str(item.get("text", item.get("content", ""))))
                else:
                    parts.append(str(item))
            text = "".join(parts).strip()
            if text:
                return text
    return ""


# 功能：从 Responses API 响应中提取文本内容。
def _responses_text(response: dict) -> str:
    candidates = [
        response.get("output_text", ""),
        response.get("text", ""),
    ]
    output = response.get("output", [])
    if isinstance(output, list):
        parts: list[str] = []
        for item in output:
            if not isinstance(item, dict):
                continue
            content = item.get("content", [])
            if isinstance(content, list):
                for block in content:
                    if isinstance(block, dict):
                        parts.append(str(block.get("text", block.get("content", ""))))
            elif isinstance(content, str):
                parts.append(content)
        candidates.append("".join(parts))
    for value in candidates:
        if isinstance(value, str) and value.strip():
            return value.strip()
    return ""


# 功能：把 chat messages 转换成 Responses API input 格式。
def _responses_input(messages: List[dict]) -> list[dict]:
    converted: list[dict] = []
    for message in messages:
        role = str(message.get("role", "user"))
        content = message.get("content", "")
        if isinstance(content, list):
            converted.append({"role": role, "content": content})
        else:
            converted.append(
                {
                    "role": role,
                    "content": [{"type": "input_text", "text": str(content)}],
                }
            )
    return converted


# 功能：调用 chat completions 或 responses 接口并解析 JSON。
def chat_json(
    messages: List[dict],
    model: str | None = None,
    temperature: float = 0.0,
    max_tokens: int | None = None,
    base_url: str | None = None,
    api_key: str | None = None,
    api_type: str = "chat_completions",
) -> Any:
    settings = _require_settings()
    model_name = model or settings.chat_model
    if api_type == "responses":
        payload: dict[str, Any] = {
            "model": model_name,
            "input": _responses_input(messages),
            "temperature": temperature,
        }
        if max_tokens is not None:
            payload["max_output_tokens"] = max_tokens
        response = _post_json("/responses", payload, base_url=base_url, api_key=api_key)
        content = _responses_text(response)
        try:
            return _extract_json_object(content)
        except Exception as exc:
            detail = content or json.dumps(response, ensure_ascii=False)[:500]
            raise LLMConfigError(f"Model did not return valid JSON: {detail[:500]}") from exc
    payload: dict[str, Any] = {
        "model": model_name,
        "messages": messages,
        "temperature": temperature,
        "response_format": {"type": "json_object"},
    }
    if max_tokens is not None:
        payload["max_tokens"] = max_tokens
    response = _post_json("/chat/completions", payload, base_url=base_url, api_key=api_key)
    content = _choice_message_text(response)
    try:
        return _extract_json_object(content)
    except Exception:
        # Some OpenAI-compatible providers/models return an empty message when
        # response_format=json_object is requested. Retry once without this flag;
        # the caller's prompt still enforces JSON-only output.
        fallback_payload = dict(payload)
        fallback_payload.pop("response_format", None)
        fallback_response = _post_json("/chat/completions", fallback_payload, base_url=base_url, api_key=api_key)
        fallback_content = _choice_message_text(fallback_response)
        try:
            return _extract_json_object(fallback_content)
        except Exception as retry_exc:
            detail = fallback_content or content or json.dumps(fallback_response, ensure_ascii=False)[:500]
            raise LLMConfigError(f"模型未返回合法 JSON：{detail[:500]}") from retry_exc


# 功能：调用 chat completions 接口并返回纯文本。
def chat_text(messages: List[dict], model: str | None = None, temperature: float = 0.0) -> str:
    settings = _require_settings()
    model_name = model or settings.chat_model
    response = _post_json(
        "/chat/completions",
        {
            "model": model_name,
            "messages": messages,
            "temperature": temperature,
        },
    )
    return _choice_message_text(response)


# 功能：调用 embedding 接口并返回向量列表。
def embedding(texts: str | List[str], model: str | None = None) -> List[List[float]]:
    settings = _require_settings()
    model_name = model or settings.embedding_model
    input_texts = [texts] if isinstance(texts, str) else texts
    if not input_texts:
        return []
    response = _post_json(
        "/embeddings",
        {
            "model": model_name,
            "input": input_texts,
        },
    )
    return [item["embedding"] for item in response.get("data", [])]


# 使用 rerank 专用接口对候选片段重排。
def _rerank_with_endpoint(query: str, candidates: List[dict], top_k: int, model: str) -> List[dict]:
    documents = [str(item.get("chunk_text", "")) for item in candidates]
    response = _post_json(
        "/rerank",
        {
            "model": model,
            "query": query,
            "documents": documents,
            "top_n": top_k,
            "return_documents": False,
        },
    )
    reranked: List[dict] = []
    for row in response.get("results", []):
        idx = int(row.get("index", -1))
        if idx < 0 or idx >= len(candidates):
            continue
        updated = dict(candidates[idx])
        updated["rerank_score"] = float(row.get("relevance_score", 0.0))
        updated["rerank_reason"] = "rerank endpoint"
        reranked.append(updated)
    reranked.sort(key=lambda x: (-float(x.get("rerank_score", 0.0)), x.get("doc_id", 0)))
    return reranked[:top_k]


# 使用通用 chat 模型兜底完成 JSON 重排。
def _rerank_with_chat(query: str, candidates: List[dict], top_k: int, model: str) -> List[dict]:
    compact_candidates = [
        {
            "rank_id": idx,
            "doc_id": item.get("doc_id"),
            "chunk_id": item.get("chunk_id"),
            "title": item.get("title", ""),
            "text": item.get("chunk_text", "")[:1200],
        }
        for idx, item in enumerate(candidates)
    ]
    data = chat_json(
        [
            {"role": "system", "content": "你是严谨的检索重排器。只输出 JSON，不要输出额外解释。"},
            {
                "role": "user",
                "content": (
                    "请根据问题相关性重排候选片段，输出 JSON："
                    "{\"results\":[{\"rank_id\":整数,\"score\":0到1,\"reason\":\"简短理由\"}]}。\n"
                    f"问题：{query}\n候选：{json.dumps(compact_candidates, ensure_ascii=False)}"
                ),
            },
        ],
        model=model,
        temperature=0.0,
    )
    rows = data.get("results", []) if isinstance(data, dict) else []
    by_rank = {int(row.get("rank_id")): row for row in rows if "rank_id" in row}
    reranked: List[dict] = []
    for idx, item in enumerate(candidates):
        if idx not in by_rank:
            continue
        row = by_rank[idx]
        updated = dict(item)
        updated["rerank_score"] = float(row.get("score", 0.0))
        updated["rerank_reason"] = str(row.get("reason", ""))
        reranked.append(updated)
    reranked.sort(key=lambda x: (-float(x.get("rerank_score", 0.0)), x.get("doc_id", 0)))
    return reranked[:top_k]


# 优先使用专用 rerank 模型；失败时退回 chat 模型，避免评测流程中断。
def rerank(query: str, candidates: List[dict], top_k: int = 3, model: str | None = None) -> List[dict]:
    if not candidates:
        return []
    settings = _require_settings()
    rerank_model = model or settings.rerank_model
    if rerank_model:
        try:
            return _rerank_with_endpoint(query, candidates, top_k, rerank_model)
        except LLMConfigError:
            pass
    return _rerank_with_chat(query, candidates, top_k, settings.chat_model)
