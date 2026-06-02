"""Evaluate selected LLM_CHECK_MODEL agents on EvalForge cases."""

from __future__ import annotations

import html
import json
import sys
from pathlib import Path
from typing import Any, Dict, List

from pipeline.env_config import JudgeModelConfig, resolve_check_model_configs
from pipeline.schema import load_jsonl

ROOT_DIR = Path(__file__).resolve().parents[1]
RAG_SYS_DIR = ROOT_DIR / "RAG_Sys"
if str(RAG_SYS_DIR) not in sys.path:
    sys.path.insert(0, str(RAG_SYS_DIR))

try:  # pragma: no cover - depends on local LLM env
    from llm_client import chat_json
except Exception:  # pragma: no cover
    chat_json = None


# 功能：根据 1-based 编号选择 LLM_CHECK_MODEL 配置。
def select_model_configs(root: Path, indexes: List[int]) -> List[JudgeModelConfig]:
    configs = resolve_check_model_configs(root)
    selected = []
    for index in indexes:
        if 1 <= index <= len(configs):
            selected.append(configs[index - 1])
    return selected


# 功能：读取最终评测集，优先使用最新 release。
def load_eval_cases(root: Path, source: str = "release") -> List[Dict[str, Any]]:
    if source == "filtered":
        return load_jsonl(root / "data" / "filtered_cases.jsonl")
    release_root = root / "data" / "releases"
    versions = sorted([path for path in release_root.iterdir() if path.is_dir()]) if release_root.exists() else []
    if versions:
        return load_jsonl(versions[-1] / "release_cases.jsonl")
    return load_jsonl(root / "data" / "filtered_cases.jsonl")


# 功能：构造被测模型回答问题的提示。
def build_answer_prompt(record: Dict[str, Any]) -> List[Dict[str, str]]:
    evidence = record.get("evidence", [])
    evidence_text = "\n".join(str(item) for item in evidence[:3]) if isinstance(evidence, list) else str(evidence)
    return [
        {"role": "system", "content": "你是被测问答 Agent。请只输出 JSON，不要输出 Markdown 或多余解释。"},
        {
            "role": "user",
            "content": (
                "请基于问题和给定证据回答，输出格式：{\"answer\":\"简短答案\"}。\n"
                f"问题：{record.get('question', '')}\n"
                f"证据：{evidence_text}"
            ),
        },
    ]


# 功能：规范化文本用于粗粒度匹配。
def normalize_text(value: Any) -> str:
    return "".join(str(value or "").lower().split())


# 功能：用包含关系和字符覆盖率给模型答案打分。
def score_answer(predicted: str, expected: str) -> float:
    pred = normalize_text(predicted)
    gold = normalize_text(expected)
    if not pred or not gold:
        return 0.0
    if gold in pred or pred in gold:
        return 1.0
    overlap = len(set(pred) & set(gold))
    return round(overlap / max(len(set(gold)), 1), 4)


# 功能：调用单个模型生成答案，no_llm 时使用金标 dry-run。
def answer_with_model(record: Dict[str, Any], config: JudgeModelConfig, no_llm: bool = False) -> Dict[str, Any]:
    if no_llm:
        return {"answer": record.get("answer", ""), "source": "dry-run-gold-answer", "error": ""}
    if chat_json is None:
        return {"answer": "", "source": "error", "error": "llm_client unavailable"}
    try:
        data = chat_json(
            build_answer_prompt(record),
            model=config.model,
            temperature=0.0,
            max_tokens=1000,
            base_url=config.base_url,
            api_key=config.api_key,
            api_type=config.api_type,
        )
        return {"answer": str(data.get("answer", "")) if isinstance(data, dict) else "", "source": "llm", "error": ""}
    except Exception as exc:
        return {"answer": "", "source": "error", "error": str(exc)[:300]}


# 功能：对选定模型执行评测并汇总指标。
def build_model_agent_eval(root: Path, model_indexes: List[int], limit: int = 0, source: str = "release", no_llm: bool = False) -> Dict[str, Any]:
    configs = select_model_configs(root, model_indexes)
    records = load_eval_cases(root, source=source)
    selected_records = records[:limit] if limit and limit > 0 else records
    model_rows = []
    for config in configs:
        case_rows = []
        for record in selected_records:
            answer = answer_with_model(record, config, no_llm=no_llm)
            score = score_answer(answer.get("answer", ""), str(record.get("answer", "")))
            case_rows.append(
                {
                    "case_id": record.get("case_id", ""),
                    "question": record.get("question", ""),
                    "expected_answer": record.get("answer", ""),
                    "predicted_answer": answer.get("answer", ""),
                    "score": score,
                    "passed": score >= 0.8,
                    "source": answer.get("source", ""),
                    "error": answer.get("error", ""),
                }
            )
        passed = sum(1 for item in case_rows if item["passed"])
        model_rows.append(
            {
                "model": config.model,
                "api_type": config.api_type,
                "dry_run": no_llm,
                "cases": len(case_rows),
                "passed": passed,
                "accuracy": round(passed / len(case_rows), 4) if case_rows else 0.0,
                "avg_score": round(sum(float(item["score"]) for item in case_rows) / len(case_rows), 4) if case_rows else 0.0,
                "errors": sum(1 for item in case_rows if item["source"] == "error"),
                "case_results": case_rows,
            }
        )
    return {
        "stage": "P1-two-model-agent-eval",
        "summary": {
            "models": len(model_rows),
            "model_indexes": model_indexes,
            "cases": len(selected_records),
            "dry_run": no_llm,
        },
        "models": model_rows,
    }


# 功能：渲染模型横评 HTML。
def render_model_agent_eval_html(report: Dict[str, Any]) -> str:
    rows = "\n".join(
        f"<tr><td>{html.escape(item['model'])}</td><td>{item['cases']}</td><td>{item['passed']}</td><td>{item['accuracy']}</td><td>{item['avg_score']}</td><td>{item['errors']}</td><td>{item['dry_run']}</td></tr>"
        for item in report.get("models", [])
    )
    return f"""<!doctype html>
<html lang="zh-CN">
<head>
  <meta charset="utf-8" />
  <title>EvalForge 模型 Agent 横评</title>
  <style>body {{ font-family: Arial, "Microsoft YaHei", sans-serif; margin: 28px; }} table {{ border-collapse: collapse; width: 100%; }} th, td {{ border: 1px solid #d8e0ea; padding: 8px; text-align: left; }}</style>
</head>
<body>
  <h1>EvalForge 模型 Agent 横评</h1>
  <p>默认选择 LLM_CHECK_MODEL_2 和 LLM_CHECK_MODEL_3。dry_run=true 表示本地流程验证，不代表真实模型效果。</p>
  <table><thead><tr><th>model</th><th>cases</th><th>passed</th><th>accuracy</th><th>avg_score</th><th>errors</th><th>dry_run</th></tr></thead><tbody>{rows}</tbody></table>
</body>
</html>
"""


# 功能：保存模型横评 JSON 和 HTML。
def save_model_agent_eval(report: Dict[str, Any], json_path: Path, html_path: Path) -> None:
    json_path.parent.mkdir(parents=True, exist_ok=True)
    json_path.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    html_path.write_text(render_model_agent_eval_html(report), encoding="utf-8")
