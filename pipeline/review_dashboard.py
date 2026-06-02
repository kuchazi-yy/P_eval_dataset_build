"""Static human review dashboard for EvalForge."""

from __future__ import annotations

import html
import json
from pathlib import Path
from typing import Any, Dict, List

from pipeline.schema import load_jsonl


# 功能：安全读取 JSON 文件。
def load_json(path: Path) -> Dict[str, Any]:
    if not path.exists():
        return {}
    return json.loads(path.read_text(encoding="utf-8"))


# 功能：按 case_id 建立报告结果索引。
def index_by_case_id(rows: List[Dict[str, Any]]) -> Dict[str, Dict[str, Any]]:
    return {str(item.get("case_id", "")): item for item in rows}


# 功能：把列表或字典转成可读文本。
def short_text(value: Any, limit: int = 180) -> str:
    if isinstance(value, (dict, list)):
        value = json.dumps(value, ensure_ascii=False)
    text = str(value or "")
    return text[:limit] + ("..." if len(text) > limit else "")


# 功能：构建人工审核看板数据。
def build_review_dashboard(root: Path) -> Dict[str, Any]:
    reviewed = load_jsonl(root / "data" / "reviewed_cases.jsonl")
    cross_report = load_json(root / "reports" / "cross_judge_report.json")
    mbe_report = load_json(root / "reports" / "mbe_report.json")
    stale_report = load_json(root / "reports" / "stale_report.json")
    cross_by_id = index_by_case_id(cross_report.get("results", []))
    mbe_by_id = index_by_case_id(mbe_report.get("results", []))
    stale_by_id = index_by_case_id(stale_report.get("stale_cases", []))
    rows = []
    for item in reviewed:
        case_id = str(item.get("case_id", ""))
        cross = cross_by_id.get(case_id, {})
        mbe = mbe_by_id.get(case_id, {})
        stale = stale_by_id.get(case_id, {})
        rows.append(
            {
                "case_id": case_id,
                "review_status": item.get("review_status", ""),
                "difficulty": item.get("difficulty", ""),
                "question": item.get("question", ""),
                "answer": item.get("answer", ""),
                "judge_status": cross.get("status", ""),
                "mbe_bias": mbe.get("bias_type", ""),
                "mbe_score": mbe.get("mbe_score", ""),
                "stale_status": stale.get("stale_status", "active"),
                "stale_reasons": stale.get("stale_reasons", []),
            }
        )
    return {
        "stage": "P2-human-review-dashboard",
        "summary": {"reviewed_cases": len(rows), "stale_cases": sum(1 for item in rows if item["stale_status"] != "active")},
        "rows": rows,
    }


# 功能：渲染人工审核静态 HTML。
def render_review_dashboard_html(report: Dict[str, Any]) -> str:
    body_rows = []
    for item in report.get("rows", []):
        body_rows.append(
            "<tr>"
            f"<td>{html.escape(str(item.get('case_id', '')))}</td>"
            f"<td>{html.escape(str(item.get('review_status', '')))}</td>"
            f"<td>{html.escape(str(item.get('judge_status', '')))}</td>"
            f"<td>{html.escape(str(item.get('mbe_bias', '')))}</td>"
            f"<td>{html.escape(str(item.get('stale_status', '')))}</td>"
            f"<td>{html.escape(short_text(item.get('question', '')))}</td>"
            f"<td>{html.escape(short_text(item.get('answer', '')))}</td>"
            f"<td>{html.escape(short_text(item.get('stale_reasons', [])))}</td>"
            "</tr>"
        )
    rows_html = "\n".join(body_rows)
    summary = html.escape(json.dumps(report.get("summary", {}), ensure_ascii=False))
    return f"""<!doctype html>
<html lang="zh-CN">
<head>
  <meta charset="utf-8" />
  <title>EvalForge 人工审核看板</title>
  <style>
    body {{ font-family: Arial, "Microsoft YaHei", sans-serif; margin: 28px; color: #172033; }}
    table {{ border-collapse: collapse; width: 100%; }}
    th, td {{ border: 1px solid #d8e0ea; padding: 8px; text-align: left; vertical-align: top; }}
    th {{ background: #f1f5f9; }}
  </style>
</head>
<body>
  <h1>EvalForge 人工审核看板</h1>
  <p>summary: <code>{summary}</code></p>
  <table>
    <thead><tr><th>case_id</th><th>review</th><th>judge</th><th>MBE</th><th>stale</th><th>question</th><th>answer</th><th>reason</th></tr></thead>
    <tbody>{rows_html}</tbody>
  </table>
</body>
</html>
"""


# 功能：保存人工审核看板 JSON 和 HTML。
def save_review_dashboard(root: Path, json_path: Path, html_path: Path) -> Dict[str, Any]:
    report = build_review_dashboard(root)
    json_path.parent.mkdir(parents=True, exist_ok=True)
    json_path.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    html_path.write_text(render_review_dashboard_html(report), encoding="utf-8")
    return report
