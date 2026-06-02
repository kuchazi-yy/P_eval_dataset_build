"""Multi-agent/model comparison report builder for EvalForge."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Dict, List


def _repo_root() -> Path:
    """返回仓库根目录。"""
    return Path(__file__).resolve().parents[1]


def _resolve_root(root: Path) -> Path:
    """优先使用传入根目录，找不到真实产物时回退到仓库根目录。"""
    candidates = [root, _repo_root()]
    for candidate in candidates:
        if (
            (candidate / "MyData" / "webfaq_50_test_llmrag_results.jsonl").exists()
            or (candidate / "MyData" / "webfaq_50_test_results.jsonl").exists()
            or (candidate / "reports" / "judge_report.json").exists()
        ):
            return candidate
    return _repo_root()


def build_agent_eval_report(rows: List[Dict[str, Any]]) -> str:
    """生成简单 HTML 对比表。"""
    body_rows = []
    for row in rows:
        body_rows.append(
            "<tr>"
            f"<td>{row.get('agent', '')}</td>"
            f"<td>{row.get('dataset', '')}</td>"
            f"<td>{row.get('total_cases', '')}</td>"
            f"<td>{row.get('accuracy', '')}</td>"
            f"<td>{row.get('notes', '')}</td>"
            "</tr>"
        )
    return """<!doctype html>
<html lang="zh-CN"><head><meta charset="utf-8" />
<title>Agent Eval Report</title>
<style>body{font-family:Arial,'Microsoft YaHei',sans-serif;max-width:960px;margin:36px auto;line-height:1.7}table{border-collapse:collapse;width:100%}td,th{border:1px solid #ddd;padding:8px}th{background:#f7f7f7}</style>
</head><body><h1>Agent / 模型对比评测报告</h1>
<table><tr><th>Agent/模型</th><th>数据集</th><th>样本数</th><th>准确率</th><th>备注</th></tr>
""" + "\n".join(body_rows) + "\n</table></body></html>"


def _safe_load_json(path: Path) -> Dict[str, Any]:
    """安全读取 JSON 文件。"""
    if not path.exists():
        return {}
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except Exception:
        return {}


def _safe_load_jsonl(path: Path) -> List[Dict[str, Any]]:
    """安全读取 JSONL 文件。"""
    if not path.exists():
        return []
    rows: List[Dict[str, Any]] = []
    try:
        for raw in path.read_text(encoding="utf-8").splitlines():
            line = raw.strip()
            if not line:
                continue
            rows.append(json.loads(line))
    except Exception:
        return []
    return rows


def build_rows_from_reports(root: Path) -> List[Dict[str, Any]]:
    """从现有 benchmark / judge 结果拼出报告行。"""
    base_root = _resolve_root(root)
    rows: List[Dict[str, Any]] = []

    llmrag_path = base_root / "MyData" / "webfaq_50_test_llmrag_results.jsonl"
    llmrag_rows = _safe_load_jsonl(llmrag_path)
    if llmrag_rows:
        total = len(llmrag_rows)
        hit_count = sum(1 for item in llmrag_rows if item.get("hit"))
        hit_rate = round(hit_count / total, 4) if total else 0.0
        mrr_sum = sum(float(item.get("mrr_contribution", 0.0)) for item in llmrag_rows)
        mrr = round(mrr_sum / total, 4) if total else 0.0
        rows.append(
            {
                "agent": "llm-rag",
                "dataset": str(llmrag_path),
                "total_cases": total,
                "accuracy": f"Hit@3={hit_rate:.4f} / MRR@3={mrr:.4f}",
                "notes": "LLM 切块 + embedding 入库 + LLM rerank 的 RAG benchmark。",
            }
        )

    baseline_path = base_root / "MyData" / "webfaq_50_test_results.jsonl"
    baseline_rows = _safe_load_jsonl(baseline_path)
    if baseline_rows:
        total = len(baseline_rows)
        hit_count = sum(1 for item in baseline_rows if item.get("hit"))
        hit_rate = round(hit_count / total, 4) if total else 0.0
        mrr_sum = sum(float(item.get("mrr_contribution", 0.0)) for item in baseline_rows)
        mrr = round(mrr_sum / total, 4) if total else 0.0
        rows.append(
            {
                "agent": "baseline-rag",
                "dataset": str(baseline_path),
                "total_cases": total,
                "accuracy": f"Hit@3={hit_rate:.4f} / MRR@3={mrr:.4f}",
                "notes": "历史 RAG benchmark 文件，保留用于对比。",
            }
        )

    judge_report = _safe_load_json(base_root / "reports" / "judge_report.json")
    judge_summary = judge_report.get("summary", {}) if isinstance(judge_report, dict) else {}
    if judge_summary:
        rows.append(
            {
                "agent": "llm-as-judge",
                "dataset": str(judge_summary.get("source_path", "data/filtered_cases.jsonl")),
                "total_cases": judge_summary.get("total_cases", 0),
                "accuracy": f"avg_score={judge_summary.get('average_score', 'pending')}",
                "notes": "Judge 评分结果，来自 pipeline/judge.py。",
            }
        )

    if not rows:
        rows.append(
            {
                "agent": "baseline-rag",
                "dataset": "data/releases/v1.0/release_cases.jsonl",
                "total_cases": 0,
                "accuracy": "pending",
                "notes": "等待接入真实 benchmark 结果",
            }
        )

    return rows


def save_agent_eval_report(rows: List[Dict[str, Any]], path: Path) -> None:
    """把 HTML 报告写到磁盘。"""
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(build_agent_eval_report(rows), encoding="utf-8")
