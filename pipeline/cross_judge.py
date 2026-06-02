"""多模型 Judge Agent 交叉标注。"""

from __future__ import annotations

import json
import sys
from collections import Counter
from pathlib import Path
from statistics import mean
from typing import Any, Dict, List

from pipeline.env_config import JudgeModelConfig, resolve_check_model_configs

ROOT_DIR = Path(__file__).resolve().parents[1]
RAG_SYS_DIR = ROOT_DIR / "RAG_Sys"
if str(RAG_SYS_DIR) not in sys.path:
    sys.path.insert(0, str(RAG_SYS_DIR))

try:  # pragma: no cover - depends on local LLM env
    from llm_client import chat_json
except Exception:  # pragma: no cover
    chat_json = None


JUDGE_FIELDS = ["answer_correct", "ambiguous", "category", "difficulty", "quality_score"]


# 生成离线规则 Judge 结果，保证未配置 LLM 时流程也能跑通。
def fallback_judge(record: Dict[str, Any], agent_name: str, reason: str = "rule fallback") -> Dict[str, Any]:
    question = str(record.get("question", "")).strip()
    answer = str(record.get("answer", "")).strip()
    evidence = record.get("evidence", [])
    evidence_ok = isinstance(evidence, list) and any(str(item).strip() for item in evidence)
    answer_correct = bool(question and answer and evidence_ok)
    ambiguous = any(word in question for word in ["随便", "都可以", "看情况", "你觉得"])
    quality_score = 4 if answer_correct and not ambiguous else 2
    return {
        "agent": agent_name,
        "source": "rule-fallback",
        "answer_correct": answer_correct,
        "ambiguous": ambiguous,
        "category": str(record.get("category", "知识检索")),
        "difficulty": str(record.get("difficulty", "medium")),
        "quality_score": quality_score,
        "reason": reason,
    }


# 调用单个 LLM Judge Agent 输出统一结构。
def call_llm_judge(record: Dict[str, Any], config: JudgeModelConfig, agent_name: str) -> Dict[str, Any]:
    if chat_json is None:
        raise RuntimeError("llm_client unavailable")
    data = chat_json(
        [
            {
                "role": "system",
                "content": (
                    "你是评测数据质量 Judge Agent。只输出一个 JSON 对象，不输出 Markdown、解释、代码块或多余文本。"
                    "必须判断同一组字段：answer_correct, ambiguous, category, difficulty, quality_score, reason。"
                    "category 固定从 知识检索/非知识检索 中选择；difficulty 从 easy/medium/hard/adversarial 中选择；"
                    "quality_score 为 1 到 5 的整数。"
                ),
            },
            {
                "role": "user",
                "content": (
                    "请按下面 JSON schema 返回，不要添加任何其他内容：\n"
                    "{\"answer_correct\":true,\"ambiguous\":false,\"category\":\"知识检索\","
                    "\"difficulty\":\"easy\",\"quality_score\":4,\"reason\":\"简短理由\"}\n"
                    f"待评估样本：{json.dumps(record, ensure_ascii=False)}"
                ),
            },
        ],
        model=config.model,
        temperature=0.0,
        max_tokens=2000,
        base_url=config.base_url,
        api_key=config.api_key,
        api_type=config.api_type,
    )
    if not isinstance(data, dict):
        raise ValueError("LLM judge result is not object")
    return normalize_judge(data, agent_name, "llm-judge", config.model)


# 规范化 Judge 输出，避免字段缺失影响后续投票。
def normalize_judge(data: Dict[str, Any], agent_name: str, source: str, model: str = "") -> Dict[str, Any]:
    score_raw = data.get("quality_score", 0)
    try:
        quality_score = int(round(float(score_raw)))
    except (TypeError, ValueError):
        quality_score = 0
    quality_score = min(5, max(1, quality_score))
    difficulty = str(data.get("difficulty", "medium")).strip().lower()
    if difficulty not in {"easy", "medium", "hard", "adversarial"}:
        difficulty = "medium"
    return {
        "agent": agent_name,
        "model": model,
        "source": source,
        "answer_correct": bool(data.get("answer_correct", False)),
        "ambiguous": bool(data.get("ambiguous", False)),
        "category": str(data.get("category", "知识检索")).strip() or "知识检索",
        "difficulty": difficulty,
        "quality_score": quality_score,
        "reason": str(data.get("reason", ""))[:500],
    }


# 对同一条样本运行多个 Judge Agent。
def judge_record_with_agents(record: Dict[str, Any], configs: List[JudgeModelConfig], prefer_llm: bool = True) -> List[Dict[str, Any]]:
    if not configs:
        configs = [
            JudgeModelConfig("rule-agent-a", "", ""),
            JudgeModelConfig("rule-agent-b", "", ""),
            JudgeModelConfig("rule-agent-c", "", ""),
        ]
    results: List[Dict[str, Any]] = []
    for idx, config in enumerate(configs, start=1):
        agent_name = f"judge-agent-{idx}"
        if prefer_llm and config.model and not config.model.startswith("rule-agent"):
            try:
                results.append(call_llm_judge(record, config, agent_name))
                continue
            except Exception as exc:
                results.append(fallback_judge(record, agent_name, reason=f"llm failed: {str(exc)[:200]}"))
                continue
        results.append(fallback_judge(record, agent_name))
    return results


# 返回列表中的多数值和是否存在分歧。
def majority_vote(values: List[Any]) -> tuple[Any, bool]:
    counter = Counter(values)
    if not counter:
        return None, False
    value, count = counter.most_common(1)[0]
    return value, count < len(values)


# 汇总单条样本的多模型一致性结果。
def summarize_votes(record: Dict[str, Any], agent_results: List[Dict[str, Any]], score_gap_threshold: int = 2) -> Dict[str, Any]:
    bool_answer, answer_dispute = majority_vote([item["answer_correct"] for item in agent_results])
    bool_ambiguous, ambiguous_dispute = majority_vote([item["ambiguous"] for item in agent_results])
    category, category_dispute = majority_vote([item["category"] for item in agent_results])
    difficulty, difficulty_dispute = majority_vote([item["difficulty"] for item in agent_results])
    scores = [int(item["quality_score"]) for item in agent_results]
    score_gap = max(scores) - min(scores) if scores else 0
    score_dispute = score_gap >= score_gap_threshold
    has_dispute = any([answer_dispute, ambiguous_dispute, category_dispute, difficulty_dispute, score_dispute])
    final_score = round(mean(scores), 4) if scores else 0.0
    status = "pass"
    if not bool_answer or bool_ambiguous or final_score < 3:
        status = "reject"
    elif has_dispute:
        status = "review"
    mbe_score = round(final_score / 5, 4)
    risk_level = "low"
    if status == "reject" or mbe_score < 0.6:
        risk_level = "high"
    elif status == "review" or has_dispute or mbe_score < 0.8:
        risk_level = "medium"
    return {
        "case_id": record.get("case_id", ""),
        "parent_case_id": record.get("parent_case_id", ""),
        "question": record.get("question", ""),
        "answer": record.get("answer", ""),
        "agent_results": agent_results,
        "vote_result": {
            "answer_correct": bool_answer,
            "ambiguous": bool_ambiguous,
            "category": category,
            "difficulty": difficulty,
            "quality_score_avg": final_score,
            "quality_score_gap": score_gap,
            "mbe_score": mbe_score,
            "risk_level": risk_level,
        },
        "disputes": {
            "answer_correct": answer_dispute,
            "ambiguous": ambiguous_dispute,
            "category": category_dispute,
            "difficulty": difficulty_dispute,
            "quality_score": score_dispute,
        },
        "status": status,
    }


# 对一批样本执行多模型交叉标注。
def cross_judge_records(records: List[Dict[str, Any]], root: Path, prefer_llm: bool = True, limit: int = 0) -> Dict[str, Any]:
    configs = resolve_check_model_configs(root)
    selected = records[:limit] if limit and limit > 0 else records
    results = []
    for record in selected:
        agent_results = judge_record_with_agents(record, configs=configs, prefer_llm=prefer_llm)
        results.append(summarize_votes(record, agent_results))
    status_counts = Counter(item["status"] for item in results)
    source_counts = Counter(agent["source"] for item in results for agent in item["agent_results"])
    dispute_cases = sum(1 for item in results if item["status"] == "review")
    return {
        "stage": "P1-cross-model-judge",
        "models": [config.model for config in configs],
        "model_configs": [config.to_report() for config in configs],
        "summary": {
            "input_cases": len(records),
            "judged_cases": len(selected),
            "status_counts": dict(status_counts),
            "source_counts": dict(source_counts),
            "dispute_cases": dispute_cases,
            "dispute_rate": round(dispute_cases / len(results), 4) if results else 0.0,
        },
        "results": results,
    }


# 保存多模型交叉标注报告。
def save_cross_judge_report(report: Dict[str, Any], path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
