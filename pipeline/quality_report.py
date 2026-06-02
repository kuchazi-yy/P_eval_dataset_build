"""Quality report builder for EvalForge validation results."""

from __future__ import annotations

import json
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, Iterable, List


def build_quality_report(
    validation_results: Iterable[Dict[str, Any]],
    input_path: Path,
    output_path: Path,
    filtered_path: Path,
    version: str,
) -> Dict[str, Any]:
    results = list(validation_results)
    total = len(results)
    accepted = [item for item in results if item.get("status") == "accepted"]
    rejected = [item for item in results if item.get("status") == "rejected"]

    error_counter: Counter[str] = Counter()
    warning_counter: Counter[str] = Counter()
    for item in results:
        error_counter.update(item.get("errors", []))
        warning_counter.update(item.get("warnings", []))

    scores: List[float] = [float(item.get("score", 0.0)) for item in results]
    avg_score = sum(scores) / total if total else 0.0

    return {
        "version": version,
        "generated_at": datetime.now(timezone.utc).isoformat(),
        "stage": "P1-rule-quality-validation",
        "input_path": str(input_path),
        "filtered_path": str(filtered_path),
        "report_path": str(output_path),
        "summary": {
            "total_cases": total,
            "accepted_cases": len(accepted),
            "rejected_cases": len(rejected),
            "acceptance_rate": round(len(accepted) / total, 4) if total else 0.0,
            "average_quality_score": round(avg_score, 4),
        },
        "top_errors": error_counter.most_common(),
        "top_warnings": warning_counter.most_common(),
        "rejected_cases": [
            {
                "case_id": item.get("case_id"),
                "score": item.get("score"),
                "errors": item.get("errors", []),
                "warnings": item.get("warnings", []),
            }
            for item in rejected
        ],
        "all_results": results,
    }


def save_quality_report(report: Dict[str, Any], path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
