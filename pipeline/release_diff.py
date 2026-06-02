"""Release diff report for EvalForge dataset versions."""

from __future__ import annotations

import html
import json
from pathlib import Path
from typing import Any, Dict, List

from pipeline.schema import load_jsonl


# 功能：读取 release 目录下的版本列表。
def list_release_versions(release_root: Path) -> List[Path]:
    if not release_root.exists():
        return []
    return sorted([path for path in release_root.iterdir() if path.is_dir()], key=lambda path: path.name)


# 功能：按 case_id 建立样本索引。
def index_cases(rows: List[Dict[str, Any]]) -> Dict[str, Dict[str, Any]]:
    return {str(item.get("case_id", "")): item for item in rows}


# 功能：安全读取 JSON 文件。
def load_json(path: Path) -> Dict[str, Any]:
    if not path.exists():
        return {}
    return json.loads(path.read_text(encoding="utf-8"))


# 功能：构建最新两个 release 版本的差异报告。
def build_release_diff(root: Path) -> Dict[str, Any]:
    versions = list_release_versions(root / "data" / "releases")
    if len(versions) < 2:
        return {
            "stage": "P1-release-diff",
            "summary": {"versions": len(versions), "added": 0, "removed": 0, "changed": 0},
            "versions": [path.name for path in versions],
            "added": [],
            "removed": [],
            "changed": [],
            "stale_replacements": [],
        }
    old_dir, new_dir = versions[-2], versions[-1]
    old_cases = index_cases(load_jsonl(old_dir / "release_cases.jsonl"))
    new_cases = index_cases(load_jsonl(new_dir / "release_cases.jsonl"))
    added = [new_cases[key] for key in sorted(set(new_cases) - set(old_cases))]
    removed = [old_cases[key] for key in sorted(set(old_cases) - set(new_cases))]
    changed = []
    for key in sorted(set(old_cases) & set(new_cases)):
        if old_cases[key] != new_cases[key]:
            changed.append({"case_id": key, "old": old_cases[key], "new": new_cases[key]})
    stale_report = load_json(root / "reports" / "stale_report.json")
    return {
        "stage": "P1-release-diff",
        "summary": {
            "old_version": old_dir.name,
            "new_version": new_dir.name,
            "added": len(added),
            "removed": len(removed),
            "changed": len(changed),
            "stale_replacements": len(stale_report.get("replacement_candidates", [])),
        },
        "versions": [old_dir.name, new_dir.name],
        "added": added,
        "removed": removed,
        "changed": changed,
        "stale_replacements": stale_report.get("replacement_candidates", []),
    }


# 功能：渲染 release diff HTML。
def render_release_diff_html(report: Dict[str, Any]) -> str:
    summary = html.escape(json.dumps(report.get("summary", {}), ensure_ascii=False))
    changed_rows = "\n".join(
        f"<tr><td>{html.escape(str(item.get('case_id', '')))}</td><td>{html.escape(json.dumps(item.get('new', {}), ensure_ascii=False)[:500])}</td></tr>"
        for item in report.get("changed", [])
    )
    stale_rows = "\n".join(
        f"<tr><td>{html.escape(str(item.get('case_id', '')))}</td><td>{html.escape(json.dumps(item.get('stale_reasons', []), ensure_ascii=False))}</td></tr>"
        for item in report.get("stale_replacements", [])
    )
    return f"""<!doctype html>
<html lang="zh-CN">
<head>
  <meta charset="utf-8" />
  <title>EvalForge Release Diff</title>
  <style>body {{ font-family: Arial, "Microsoft YaHei", sans-serif; margin: 28px; }} table {{ border-collapse: collapse; width: 100%; }} th, td {{ border: 1px solid #d8e0ea; padding: 8px; text-align: left; }}</style>
</head>
<body>
  <h1>EvalForge Release Diff</h1>
  <p><code>{summary}</code></p>
  <h2>Changed Cases</h2>
  <table><thead><tr><th>case_id</th><th>new</th></tr></thead><tbody>{changed_rows}</tbody></table>
  <h2>Stale Replacement Candidates</h2>
  <table><thead><tr><th>case_id</th><th>reasons</th></tr></thead><tbody>{stale_rows}</tbody></table>
</body>
</html>
"""


# 功能：保存 release diff JSON 和 HTML。
def save_release_diff(root: Path, json_path: Path, html_path: Path) -> Dict[str, Any]:
    report = build_release_diff(root)
    json_path.parent.mkdir(parents=True, exist_ok=True)
    json_path.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    html_path.write_text(render_release_diff_html(report), encoding="utf-8")
    return report
