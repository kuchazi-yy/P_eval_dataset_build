"""Compare Judge models configured by LLM_CHECK_MODEL_1/2/3."""

from __future__ import annotations

import html
import json
from pathlib import Path
from statistics import mean
from typing import Any, Dict, List


# 功能：安全读取 JSON 文件。
def load_json(path: Path) -> Dict[str, Any]:
    if not path.exists():
        return {}
    return json.loads(path.read_text(encoding="utf-8"))


# 功能：按 judge-agent 汇总单个模型的评审表现。
def summarize_agent(agent_name: str, model: str, api_type: str, agent_rows: List[Dict[str, Any]]) -> Dict[str, Any]:
    scores = [int(row.get("quality_score", 0) or 0) for row in agent_rows]
    answer_correct = sum(1 for row in agent_rows if row.get("answer_correct"))
    ambiguous = sum(1 for row in agent_rows if row.get("ambiguous"))
    llm_count = sum(1 for row in agent_rows if row.get("source") == "llm-judge")
    fallback_count = sum(1 for row in agent_rows if row.get("source") == "rule-fallback")
    total = len(agent_rows)
    return {
        "agent": agent_name,
        "model": model,
        "api_type": api_type,
        "judged_cases": total,
        "average_quality_score": round(mean(scores), 4) if scores else 0.0,
        "answer_correct_rate": round(answer_correct / total, 4) if total else 0.0,
        "ambiguous_rate": round(ambiguous / total, 4) if total else 0.0,
        "llm_count": llm_count,
        "fallback_count": fallback_count,
    }


# 功能：从 cross_judge_report 中构建三模型横评数据。
def build_agent_model_compare(cross_report: Dict[str, Any]) -> Dict[str, Any]:
    configs = cross_report.get("model_configs", [])
    models = cross_report.get("models", [])
    agent_rows: Dict[str, List[Dict[str, Any]]] = {}

    for item in cross_report.get("results", []):
        for agent_result in item.get("agent_results", []):
            agent = str(agent_result.get("agent", ""))
            agent_rows.setdefault(agent, []).append(agent_result)

    rows: List[Dict[str, Any]] = []
    for idx, agent in enumerate(sorted(agent_rows), start=1):
        config = configs[idx - 1] if idx - 1 < len(configs) else {}
        model = str(config.get("model") or (models[idx - 1] if idx - 1 < len(models) else agent))
        api_type = str(config.get("api_type", "chat_completions"))
        rows.append(summarize_agent(agent, model, api_type, agent_rows[agent]))

    return {
        "stage": "P1-agent-model-compare",
        "summary": {"agents": len(rows), "judged_cases": cross_report.get("summary", {}).get("judged_cases", 0)},
        "models": models,
        "rows": rows,
    }


# 功能：将三模型横评数据渲染为 HTML 表格。
def build_agent_model_compare_html(report: Dict[str, Any]) -> str:
    body = []
    for row in report.get("rows", []):
        body.append(
            "<tr>"
            f"<td>{html.escape(str(row.get('agent', '')))}</td>"
            f"<td>{html.escape(str(row.get('model', '')))}</td>"
            f"<td>{html.escape(str(row.get('api_type', '')))}</td>"
            f"<td>{row.get('judged_cases', 0)}</td>"
            f"<td>{row.get('average_quality_score', 0.0)}</td>"
            f"<td>{row.get('answer_correct_rate', 0.0)}</td>"
            f"<td>{row.get('ambiguous_rate', 0.0)}</td>"
            f"<td>{row.get('llm_count', 0)} / {row.get('fallback_count', 0)}</td>"
            "</tr>"
        )
    return """<!doctype html>
<html lang="zh-CN"><head><meta charset="utf-8" />
<title>EvalForge Agent Model Compare</title>
<style>body{font-family:Arial,'Microsoft YaHei',sans-serif;max-width:1080px;margin:32px auto;line-height:1.7;color:#172033}table{border-collapse:collapse;width:100%;margin-top:12px}td,th{border:1px solid #d8e0ea;padding:8px;text-align:left}th{background:#eef4f8}.note{border-left:4px solid #2563eb;background:#eff6ff;padding:10px 12px}</style>
</head><body>
<h1>EvalForge 三模型 Judge 横评报告</h1>
<p class="note">本报告直接复用 LLM_CHECK_MODEL_1/2/3 的 cross-judge 结果，比较三个 Judge Agent 的平均质量分、正确判断比例、歧义判断比例以及 LLM/fallback 调用情况。</p>
<table><tr><th>Agent</th><th>模型</th><th>接口类型</th><th>样本数</th><th>平均质量分</th><th>正确率</th><th>歧义率</th><th>LLM / fallback</th></tr>
""" + "\n".join(body) + "\n</table></body></html>"


# 功能：读取 cross_judge_report 并保存三模型横评 JSON 与 HTML。
def save_agent_model_compare(cross_report_path: Path, json_path: Path, html_path: Path) -> Dict[str, Any]:
    cross_report = load_json(cross_report_path)
    report = build_agent_model_compare(cross_report)
    json_path.parent.mkdir(parents=True, exist_ok=True)
    html_path.parent.mkdir(parents=True, exist_ok=True)
    json_path.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    html_path.write_text(build_agent_model_compare_html(report), encoding="utf-8")
    return report
