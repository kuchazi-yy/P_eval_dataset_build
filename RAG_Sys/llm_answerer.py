"""LLM 回答生成模块，统一使用 llm_client。"""

from __future__ import annotations

from typing import List

from llm_client import LLMConfigError, chat_text


# 将检索结果整理成适合提示词的上下文块。
def build_context_block(retrieved_docs: List[dict]) -> str:
    blocks: List[str] = []
    for idx, item in enumerate(retrieved_docs, start=1):
        title = item.get("title", "").strip()
        chunk_text = item.get("chunk_text", "").strip()
        blocks.append(f"[证据{idx}] doc_id={item['doc_id']} chunk_id={item['chunk_id']} 标题={title}\n{chunk_text}")
    return "\n\n".join(blocks)


# 构造 RAG 提示词，要求模型只基于检索结果回答。
def build_prompt(question: str, retrieved_docs: List[dict]) -> str:
    context_block = build_context_block(retrieved_docs)
    return (
        "你是一个知识检索问答助手。请只根据给定证据回答问题。"
        "如果证据不足以支持答案，请直接回答“无法从证据中确定”。\n\n"
        f"问题：{question}\n\n"
        f"证据：\n{context_block}\n\n"
        "要求：\n"
        "1. 回答尽量简短。\n"
        "2. 说明你主要依据了哪些证据编号。\n"
        "3. 不要编造证据里没有的信息。\n"
    )


# 调用统一 OpenAI-compatible 客户端生成最终回答。缺配置会明确抛错。
def answer_question(question: str, retrieved_docs: List[dict], model: str | None = None, temperature: float = 0.0) -> str:
    prompt = build_prompt(question, retrieved_docs)
    return chat_text(
        [
            {"role": "system", "content": "你是严谨的知识检索问答助手。"},
            {"role": "user", "content": prompt},
        ],
        model=model,
        temperature=temperature,
    )


# 使用检索片段直接构造抽取式答案，避免 benchmark 因 LLM 回答超时中断。
def extractive_answer(question: str, retrieved_docs: List[dict]) -> str:
    if not retrieved_docs:
        return "无法从证据中确定。"
    first = retrieved_docs[0]
    chunk_text = str(first.get("chunk_text", "")).strip()
    doc_id = first.get("doc_id", "")
    chunk_id = first.get("chunk_id", "")
    if not chunk_text:
        return "无法从证据中确定。"
    return f"{chunk_text[:300]}（依据 doc_id={doc_id}, chunk_id={chunk_id}）"


# 根据模式生成回答；LLM 超时时自动退回抽取式答案。
def answer_question_safe(
    question: str,
    retrieved_docs: List[dict],
    answer_mode: str = "llm",
    model: str | None = None,
    temperature: float = 0.0,
) -> tuple[str, str]:
    if answer_mode == "extractive":
        return extractive_answer(question, retrieved_docs), "extractive"
    try:
        return answer_question(question, retrieved_docs, model=model, temperature=temperature), "llm"
    except (LLMConfigError, TimeoutError) as exc:
        print(f"LLM回答失败，使用抽取式答案兜底: {exc}")
        return extractive_answer(question, retrieved_docs), "extractive-fallback"
