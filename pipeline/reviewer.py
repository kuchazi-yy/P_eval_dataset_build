"""Human review bootstrap for EvalForge pipeline.

MVP 阶段先生成“人工复核占位结果”：
- 默认自动批准已通过规则质检的样本；
- 按比例抽样标记为 needs_manual_review，提醒人工重点查看；
- 输出 reviewed_cases.jsonl 与 review_log.md。
"""

from __future__ import annotations

from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Tuple

from pipeline.schema import ReviewedCase, save_reviewed_cases


DEFAULT_REVIEWER = "manual-review-pending"


def _sample_review_indices(total: int, sample_ratio: float) -> set[int]:
    if total <= 0:
        return set()
    sample_size = max(1, int(round(total * sample_ratio)))
    sample_size = min(sample_size, total)
    if sample_size == total:
        return set(range(total))
    if sample_size == 1:
        return {0}
    # 均匀抽样，避免随机性影响可复现。
    step = (total - 1) / (sample_size - 1)
    return {round(i * step) for i in range(sample_size)}


def build_reviewed_cases(
    filtered_records: List[Dict[str, Any]],
    sample_ratio: float = 0.2,
    reviewer: str = DEFAULT_REVIEWER,
) -> Tuple[List[ReviewedCase], Dict[str, Any]]:
    """从 filtered records 生成 reviewed records 与复核统计。"""
    review_indices = _sample_review_indices(len(filtered_records), sample_ratio)
    reviewed: List[ReviewedCase] = []
    for idx, item in enumerate(filtered_records):
        needs_review = idx in review_indices
        status = "needs_manual_review" if needs_review else "approved"
        note = "规则质检通过；该样本被抽中，建议人工复核。" if needs_review else "规则质检通过；MVP 阶段自动批准。"
        reviewed.append(
            ReviewedCase(
                case_id=str(item.get("case_id", "")),
                parent_case_id=str(item.get("parent_case_id", item.get("case_id", ""))),
                question=str(item.get("question", "")),
                answer=str(item.get("answer", "")),
                evidence=list(item.get("evidence", [])),
                difficulty=str(item.get("difficulty", "medium")),
                scenario=str(item.get("scenario", "general")),
                tags=list(item.get("tags", [])),
                review_status=status,
                reviewer=reviewer,
                notes=note,
            )
        )
    summary = {
        "total_filtered_cases": len(filtered_records),
        "reviewed_cases": len(reviewed),
        "auto_approved_cases": sum(1 for item in reviewed if item.review_status == "approved"),
        "needs_manual_review_cases": sum(1 for item in reviewed if item.review_status == "needs_manual_review"),
        "sample_ratio": sample_ratio,
        "reviewer": reviewer,
    }
    return reviewed, summary


def save_review_log(summary: Dict[str, Any], reviewed_cases: List[ReviewedCase], path: Path, version: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    lines = [
        "# 人工复核日志",
        "",
        f"版本：{version}",
        f"生成时间 UTC：{datetime.now(timezone.utc).isoformat()}",
        "",
        "## 复核策略",
        "- MVP 阶段先对规则质检通过的样本生成 reviewed 文件。",
        "- 未抽中的样本默认标记为 approved。",
        "- 抽中的样本标记为 needs_manual_review，等待人工检查问题、答案、证据和标签。",
        "- 人工确认后，可将 review_status 改为 approved / rejected / revised，并补充 notes。",
        "",
        "## 统计",
        f"- filtered 输入数：{summary['total_filtered_cases']}",
        f"- reviewed 输出数：{summary['reviewed_cases']}",
        f"- 自动批准数：{summary['auto_approved_cases']}",
        f"- 待人工复核数：{summary['needs_manual_review_cases']}",
        f"- 抽样比例：{summary['sample_ratio']}",
        f"- reviewer：{summary['reviewer']}",
        "",
        "## 待人工复核样本",
    ]
    pending = [item for item in reviewed_cases if item.review_status == "needs_manual_review"]
    if not pending:
        lines.append("- 无")
    else:
        for item in pending:
            lines.extend(
                [
                    f"### {item.case_id}",
                    f"- parent_case_id：{item.parent_case_id}",
                    f"- difficulty：{item.difficulty}",
                    f"- scenario：{item.scenario}",
                    f"- question：{item.question}",
                    f"- answer：{item.answer}",
                    f"- evidence：{'；'.join(item.evidence)}",
                    f"- notes：{item.notes}",
                    "",
                ]
            )
    path.write_text("\n".join(lines), encoding="utf-8")


def review_filtered_cases(
    filtered_records: List[Dict[str, Any]],
    reviewed_path: Path,
    review_log_path: Path,
    version: str,
    sample_ratio: float = 0.2,
    reviewer: str = DEFAULT_REVIEWER,
) -> Dict[str, Any]:
    reviewed_cases, summary = build_reviewed_cases(filtered_records, sample_ratio=sample_ratio, reviewer=reviewer)
    save_reviewed_cases(reviewed_cases, reviewed_path)
    save_review_log(summary, reviewed_cases, review_log_path, version=version)
    return summary
