"""Release builder for EvalForge pipeline.

将 reviewed cases 发布为可追溯的 release 版本，输出 release_cases.jsonl、
release manifest 和 release notes。MVP 阶段只发布 review_status 为 approved/revised
的样本，跳过 needs_manual_review/rejected。
"""

from __future__ import annotations

import json
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List

from pipeline.manifest import build_manifest, save_manifest
from pipeline.schema import save_jsonl


RELEASABLE_STATUSES = {"approved", "revised"}


def select_release_cases(reviewed_records: List[Dict[str, Any]]) -> tuple[List[Dict[str, Any]], Dict[str, Any]]:
    """筛选可发布样本，并生成状态统计。"""
    status_counter = Counter(str(item.get("review_status", "")) for item in reviewed_records)
    release_cases: List[Dict[str, Any]] = []
    skipped_cases: List[Dict[str, Any]] = []

    for item in reviewed_records:
        status = str(item.get("review_status", ""))
        if status in RELEASABLE_STATUSES:
            release_item = dict(item)
            release_item["release_status"] = "released"
            release_cases.append(release_item)
        else:
            skipped_cases.append(
                {
                    "case_id": item.get("case_id", ""),
                    "review_status": status,
                    "reason": "review_status_not_releasable",
                }
            )

    summary = {
        "reviewed_cases": len(reviewed_records),
        "release_cases": len(release_cases),
        "skipped_cases": len(skipped_cases),
        "status_counter": dict(status_counter),
        "skipped_case_ids": skipped_cases,
    }
    return release_cases, summary


def save_release_notes(
    version: str,
    release_dir: Path,
    source_reviewed_path: Path,
    release_cases_path: Path,
    release_manifest_path: Path,
    summary: Dict[str, Any],
    notes_path: Path,
) -> None:
    """保存 release notes markdown。"""
    notes_path.parent.mkdir(parents=True, exist_ok=True)
    status_lines = [f"- {status}: {count}" for status, count in summary.get("status_counter", {}).items()]
    skipped = summary.get("skipped_case_ids", [])
    skipped_lines = [f"- {item['case_id']}: {item['review_status']} / {item['reason']}" for item in skipped] or ["- 无"]

    lines = [
        f"# Release Notes {version}",
        "",
        f"生成时间 UTC：{datetime.now(timezone.utc).isoformat()}",
        "",
        "## 发布策略",
        "- 只发布 review_status 为 approved / revised 的样本。",
        "- needs_manual_review 与 rejected 不进入正式 release。",
        "- release 输出作为后续 benchmark、失效检测和增量更新的基线。",
        "",
        "## 输入输出",
        f"- 输入 reviewed：`{source_reviewed_path}`",
        f"- 发布目录：`{release_dir}`",
        f"- release cases：`{release_cases_path}`",
        f"- release manifest：`{release_manifest_path}`",
        "",
        "## 数量统计",
        f"- reviewed_cases：{summary['reviewed_cases']}",
        f"- release_cases：{summary['release_cases']}",
        f"- skipped_cases：{summary['skipped_cases']}",
        "",
        "## review_status 分布",
        *status_lines,
        "",
        "## 跳过样本",
        *skipped_lines,
        "",
        "## 后续建议",
        "- 人工复核 needs_manual_review 样本后，可重新运行 review/release。",
        "- 扩充 seed 数量后，重新执行 expand → validate → review → release。",
        "- release 样本数量达到规模后，可接入 benchmark 和 stale detection。",
    ]
    notes_path.write_text("\n".join(lines), encoding="utf-8")


def release_reviewed_cases(
    reviewed_records: List[Dict[str, Any]],
    version: str,
    reviewed_path: Path,
    release_root: Path,
    docs_dir: Path,
) -> Dict[str, Any]:
    """发布 reviewed cases 到 data/releases/<version>/。"""
    release_dir = release_root / version
    release_cases_path = release_dir / "release_cases.jsonl"
    release_manifest_path = release_dir / "manifest.json"
    release_notes_path = docs_dir / f"release_notes_{version}.md"

    release_cases, summary = select_release_cases(reviewed_records)
    save_jsonl(release_cases, release_cases_path)

    manifest = build_manifest(
        version=version,
        stage="P1-release-baseline",
        source_paths=[str(reviewed_path)],
        output_paths=[str(release_cases_path), str(release_manifest_path), str(release_notes_path)],
        counts={
            "reviewed_cases": int(summary["reviewed_cases"]),
            "release_cases": int(summary["release_cases"]),
            "skipped_cases": int(summary["skipped_cases"]),
        },
        notes="Release baseline from reviewed cases. Only approved/revised cases are published.",
    )
    save_manifest(manifest, release_manifest_path)
    save_release_notes(
        version=version,
        release_dir=release_dir,
        source_reviewed_path=reviewed_path,
        release_cases_path=release_cases_path,
        release_manifest_path=release_manifest_path,
        summary=summary,
        notes_path=release_notes_path,
    )

    return {
        **summary,
        "release_dir": str(release_dir),
        "release_cases_path": str(release_cases_path),
        "release_manifest_path": str(release_manifest_path),
        "release_notes_path": str(release_notes_path),
    }
