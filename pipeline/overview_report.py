"""Unified EvalForge overview report."""

from __future__ import annotations

import html
import json
from pathlib import Path
from typing import Any, Dict


# 功能：安全读取 JSON 文件。
def load_json(path: Path) -> Dict[str, Any]:
    if not path.exists():
        return {}
    return json.loads(path.read_text(encoding="utf-8"))


# 功能：统计 JSONL 文件行数。
def count_jsonl(path: Path) -> int:
    if not path.exists():
        return 0
    return sum(1 for line in path.read_text(encoding="utf-8").splitlines() if line.strip())


# 功能：提取报告中的 summary 字段。
def summary_of(root: Path, relative_path: str) -> Dict[str, Any]:
    return load_json(root / relative_path).get("summary", {})


# 功能：构建总览报告数据。
def build_overview_report(root: Path) -> Dict[str, Any]:
    reports = {
        "full_build": summary_of(root, "reports/full_build_report.json"),
        "completion": summary_of(root, "reports/p0_p1_completion_report.json"),
        "cross_judge": summary_of(root, "reports/cross_judge_report.json"),
        "mbe": summary_of(root, "reports/mbe_report.json"),
        "stale": summary_of(root, "reports/stale_report.json"),
        "feedback": summary_of(root, "reports/feedback_report.json"),
        "model_agent_eval": summary_of(root, "reports/model_agent_eval.json"),
        "db_verify": summary_of(root, "reports/db_verify_report.json"),
        "ci": summary_of(root, "reports/ci_report.json"),
        "release_diff": summary_of(root, "reports/release_diff_report.json"),
    }
    full_build = load_json(root / "reports" / "full_build_report.json")
    return {
        "stage": "P2-unified-overview-report",
        "summary": {
            "seed_cases": count_jsonl(root / "data" / "seed_cases.jsonl"),
            "filtered_cases": count_jsonl(root / "data" / "filtered_cases.jsonl"),
            "feedback_candidates": count_jsonl(root / "data" / "feedback_candidates.jsonl"),
            "feedback_seed_cases": count_jsonl(root / "data" / "feedback_seed_cases.jsonl"),
            "full_build_success": bool(full_build.get("success")),
            "full_build_steps": len(full_build.get("steps", [])),
        },
        "reports": reports,
        "artifacts": {
            "full_build": "reports/full_build_report.json",
            "completion": "reports/p0_p1_completion_report.json",
            "cross_judge": "reports/cross_judge_report.json",
            "mbe": "reports/mbe_report.json",
            "stale": "reports/stale_report.json",
            "feedback": "reports/feedback_report.json",
            "model_agent_eval": "reports/model_agent_eval.json",
            "review_dashboard": "reports/review_dashboard.html",
            "release_diff": "reports/release_diff_report.html",
        },
    }


# 功能：把字典渲染为 HTML 单元格文本。
def render_value(value: Any) -> str:
    if isinstance(value, (dict, list)):
        return html.escape(json.dumps(value, ensure_ascii=False))
    return html.escape(str(value))


# 功能：渲染总览报告 HTML。
def render_overview_html(report: Dict[str, Any]) -> str:
    metric_rows = "\n".join(
        f"<tr><td>{html.escape(key)}</td><td>{render_value(value)}</td></tr>"
        for key, value in report.get("summary", {}).items()
    )
    report_rows = "\n".join(
        f"<tr><td>{html.escape(key)}</td><td>{render_value(value)}</td></tr>"
        for key, value in report.get("reports", {}).items()
    )
    artifact_rows = "\n".join(
        f"<tr><td>{html.escape(key)}</td><td><code>{html.escape(value)}</code></td></tr>"
        for key, value in report.get("artifacts", {}).items()
    )
    return f"""<!doctype html>
<html lang="zh-CN">
<head>
  <meta charset="utf-8" />
  <title>EvalForge 总览报告</title>
  <style>
    body {{ font-family: Arial, "Microsoft YaHei", sans-serif; margin: 32px; color: #172033; }}
    h1 {{ margin-bottom: 6px; }}
    table {{ border-collapse: collapse; width: 100%; margin: 18px 0 28px; }}
    th, td {{ border: 1px solid #d8e0ea; padding: 9px 10px; text-align: left; vertical-align: top; }}
    th {{ background: #eef5ff; }}
    code {{ background: #f1f5f9; padding: 2px 5px; border-radius: 4px; }}
  </style>
</head>
<body>
  <h1>EvalForge 半自动化评测集生产线总览</h1>
  <p>汇总 full-build、RAG benchmark、Judge 横评、MBE、stale、Badcase、CI 和数据库复检结果。</p>
  <h2>核心指标</h2>
  <table><thead><tr><th>指标</th><th>值</th></tr></thead><tbody>{metric_rows}</tbody></table>
  <h2>子报告摘要</h2>
  <table><thead><tr><th>报告</th><th>summary</th></tr></thead><tbody>{report_rows}</tbody></table>
  <h2>关键产物</h2>
  <table><thead><tr><th>产物</th><th>路径</th></tr></thead><tbody>{artifact_rows}</tbody></table>
</body>
</html>
"""


# 功能：保存总览报告 JSON 和 HTML。
def save_overview_report(root: Path, json_path: Path, html_path: Path) -> Dict[str, Any]:
    report = build_overview_report(root)
    json_path.parent.mkdir(parents=True, exist_ok=True)
    json_path.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    html_path.write_text(render_overview_html(report), encoding="utf-8")
    return report
